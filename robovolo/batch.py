"""Run a list of RoboVoLo cells with robovolo.lab, several at once on given GPUs, skipping cells already done.

    python -m robovolo.batch --root R --label L (--tasks T1 T2 ... | --cells-file FILE) [--trials 0,1,2]
        --gpus 0,1 [--per-gpu 3] [--stagger-s 30] [--mode dev|evaluation] [--role practice|evaluation]
        (--codex-home H | --codex-script FILE) [--video] [--env KEY=VALUE ...]

A cell is (task, trial). ``--cells-file`` has one cell a line, ``Task trial`` (a line with the task alone means
every trial of ``--trials``; ``#`` starts a comment). Slots are ``per-gpu`` simulators on each GPU; a cell takes the
first free slot, starts ``stagger-s`` after the previous one (simulator start-up is heavy on CPU and the file system),
and runs ``python -m robovolo.lab`` from this tree with the machine-wide cap set to the number of slots. A cell whose
booked folder already has a valid ``record/outcome.json`` is skipped (a rerun of the batch continues it). Touching
``R/STOP.<label>`` stops new launches; running cells finish. When ``--codex-home`` is used, ``quota_guard.sh`` is
checked before launches so an account at or above ``--usage-limit`` (default 97 %, i.e. real 92 % on account a) gets
no new launches (or waits cleanly when ``--wait-for-reset`` is set). Logs: ``R/logs/<label>/<task>_k<trial>.log``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from robovolo.lab import VoloCell
from worldrua.lab import access, book
from worldrua.lab.episode import is_done, read_outcome

TREE = Path(__file__).resolve().parents[1]
DEFAULT_QUOTA_PROBE = "/root/ext/worldrua_runs/tools/quota_guard.sh"
DEFAULT_USAGE_LIMIT = 97
HOST_PROXY_ENV = {
    "https_proxy": "http://127.0.0.1:7890",
    "http_proxy": "http://127.0.0.1:7890",
    "HTTPS_PROXY": "http://127.0.0.1:7890",
    "HTTP_PROXY": "http://127.0.0.1:7890",
    "NO_PROXY": "127.0.0.1,localhost",
    "no_proxy": "127.0.0.1,localhost",
}


def read_cells(tasks: list[str] | None, cells_file: str | None, trials: list[int]) -> list[tuple[str, int]]:
    """The cells in order, without repeats."""
    cells: list[tuple[str, int]] = []
    if cells_file:
        for raw in Path(cells_file).read_text().splitlines():
            line = raw.split("#", 1)[0].split()
            if not line:
                continue
            if len(line) == 1:
                cells += [(line[0], k) for k in trials]
            elif len(line) == 2:
                cells.append((line[0], int(line[1])))
            else:
                raise ValueError(f"bad cell line {raw!r}: 'Task' or 'Task trial'")
    for task in tasks or []:
        cells += [(task, k) for k in trials]
    seen, out = set(), []
    for cell in cells:
        if cell not in seen:
            seen.add(cell)
            out.append(cell)
    return out


def cell_in_flight(cell_dir: Path, proc_root: Path = Path("/proc")) -> bool:
    """Whether any live process currently names ``cell_dir`` in its command line."""
    needle = str(cell_dir).encode()
    for entry in proc_root.iterdir() if proc_root.is_dir() else []:
        if not entry.name.isdigit():
            continue
        try:
            if needle in (entry / "cmdline").read_bytes():
                return True
        except OSError:
            continue
    return False


def done(root: Path, label: str, task: str, trial: int) -> bool:
    """Whether the cell's booked folder holds a finished outcome (or is currently in flight in another worker)."""
    for suite in ("robovolo", "benchmark"):
        folder = book.find(root, label, VoloCell(task, trial, suite))
        if not folder:
            continue
        cell_dir = book.runs_dir(root, label) / folder
        if cell_in_flight(cell_dir):
            return True
        outcome_file = cell_dir / "record" / "outcome.json"
        if not outcome_file.is_file():
            continue
        raw = book.read_json(outcome_file)
        if raw == {} or is_done(read_outcome(cell_dir)):
            return True
    return False


def slots(gpus: list[str], per_gpu: int) -> list[str]:
    """One entry per simulator slot, GPUs interleaved so that consecutive cells land on different GPUs."""
    return [gpu for _, gpu in itertools.product(range(max(1, per_gpu)), gpus)]


def child_environment(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    if not env.get("https_proxy") and not env.get("HTTPS_PROXY"):
        env.update(HOST_PROXY_ENV)
    else:
        env.setdefault("NO_PROXY", "127.0.0.1,localhost")
        env.setdefault("no_proxy", "127.0.0.1,localhost")
    return env


def probe_model(codex_home: str | None, model: str = "gpt-6.2-astra",
                codex_bin: str = "/root/ext/worldrua_runs/runtime/codex-0.170.0/bin/codex") -> tuple[bool | None, str]:
    """Check via ``worldrua.lab.models`` (0 tokens) whether ``codex_home`` offers ``model``."""
    if not codex_home:
        return True, "scripted"
    cmd = [sys.executable, "-m", "worldrua.lab.models", "--home", codex_home, "--model", model]
    if Path(codex_bin).is_file():
        cmd += ["--codex-bin", codex_bin]
    try:
        done_proc = subprocess.run(cmd, cwd=str(TREE), env={**child_environment(), "PYTHONPATH": str(TREE)},
                                   capture_output=True, text=True, timeout=90)
        text = (done_proc.stdout or "").strip()
    except Exception as exc:  # noqa: BLE001
        return None, f"model_probe_error: {exc}"
    if "model: offered" in text:
        return True, text
    if "model: missing" in text:
        return False, text
    return None, (text or "empty")


def probe_quota(codex_home: str | None, probe_script: str | None) -> tuple[int | None, str]:
    """Return ``(usage_percent_with_margin, raw_line)`` using ``quota_guard.sh``; ``(None, ...)`` when unavailable."""
    if not codex_home or not probe_script or not Path(probe_script).is_file():
        return None, "no_probe"
    try:
        completed = subprocess.run(["bash", probe_script, codex_home], capture_output=True, text=True, timeout=90)
        text = (completed.stdout or "").strip()
    except Exception as exc:  # noqa: BLE001
        return None, f"probe_error: {exc}"
    match = re.search(r"usage:\s*(\d+)\s*%", text, re.IGNORECASE)
    return (int(match.group(1)) if match else None), (text or "empty")


def lab_command(args: argparse.Namespace, task: str, trial: int, gpu: str, cap: int) -> list[str]:
    command = [sys.executable, "-m", "robovolo.lab", "--root", str(args.root), "--label", args.label, "--task", task,
               "--trial", str(trial), "--gpu", gpu, "--mode", args.mode, "--role", args.role,
               "--max-simulators", str(cap)]
    command += access.forward_access_cli(args)
    if args.video:
        command.append("--video")
    for item in args.env or []:
        command += ["--env", item]
    return command


def write_status(logs: Path, *, total: int, queue: int, running: int, finished: list[dict],
                 quota_text: str, quota_paused: bool) -> None:
    payload = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_to_run": total,
        "queued": queue,
        "running": running,
        "finished": len(finished),
        "verdicts_exit0": sum(1 for item in finished if item.get("exit") == 0),
        "quota": quota_text,
        "quota_paused": quota_paused,
    }
    tmp = logs / ".status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    os.replace(tmp, logs / "status.json")


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cells = [c for c in read_cells(args.tasks, args.cells_file, args.trials) if not done(root, args.label, *c)]
    places = slots(args.gpus, args.per_gpu)
    cap = args.max_simulators or (len(places) + 4)
    logs = root / "logs" / args.label
    logs.mkdir(parents=True, exist_ok=True)
    stop = root / f"STOP.{args.label}"
    running: dict[int, tuple[subprocess.Popen, str, int, float, int]] = {}  # slot -> (proc, task, trial, started, tries)
    finished: list[dict] = []
    print(f"[batch] {len(cells)} cells to run on {len(places)} slots (GPUs {','.join(args.gpus)}, cap {cap})",
          flush=True)
    queue: list[tuple[str, int, int]] = [(t, k, 1) for t, k in cells]
    total = len(queue)
    last_start = 0.0
    last_probe = 0.0
    launches_since_probe = 999
    quota_pct: int | None = None
    quota_text = "api" if access.uses_api(args) else "unchecked"
    quota_paused = False
    last_status = 0.0
    env = child_environment()

    while queue or running:
        for slot, (proc, task, trial, started, tries) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                minutes = round((time.time() - started) / 60, 1)
                finished.append({"task": task, "trial": trial, "attempt": tries, "exit": proc.returncode,
                                 "minutes": minutes})
                print(f"[batch] {time.strftime('%H:%M:%S')} {task} k{trial} (a{tries}) exit {proc.returncode} "
                      f"({minutes} min)", flush=True)
                if proc.returncode not in (0, 4) and not done(root, args.label, task, trial) and tries < args.max_attempts:
                    queue.append((task, trial, tries + 1))
                    print(f"[batch] {time.strftime('%H:%M:%S')} {task} k{trial} queued for retry {tries + 1}",
                          flush=True)
        if stop.exists() and queue:
            print(f"[batch] {stop} exists: {len(queue)} cells not launched", flush=True)
            queue = []
        free = [i for i in range(len(places)) if i not in running]
        now = time.time()
        probe_interval = 900.0 if quota_paused else 180.0
        if queue and free and args.codex_home and args.quota_probe and (
            launches_since_probe >= 6 or now - last_probe >= probe_interval
        ):
            offered, model_text = probe_model(args.codex_home)
            if offered is False:
                print(f"[batch] {time.strftime('%H:%M:%S')} model pre-flight refused ({model_text}): stopping launches",
                      flush=True)
                quota_text = model_text
                queue = []
                continue
            pct, text = probe_quota(args.codex_home, args.quota_probe)
            last_probe = now
            launches_since_probe = 0
            quota_text = text
            if pct is not None:
                quota_pct = pct
            print(f"[batch] {time.strftime('%H:%M:%S')} quota check: {quota_text}", flush=True)
            if quota_pct is not None and quota_pct >= args.usage_limit:
                if args.wait_for_reset:
                    if not quota_paused:
                        print(f"[batch] quota {quota_pct}% >= {args.usage_limit}%: pausing new launches until reset "
                              f"({len(queue)} cells remaining)", flush=True)
                    quota_paused = True
                else:
                    print(f"[batch] quota {quota_pct}% >= {args.usage_limit}%: stopping new launches "
                          f"({len(queue)} cells left in queue)", flush=True)
                    queue = []
            elif quota_pct is not None and quota_paused:
                print(f"[batch] quota reset ({quota_pct}% < {args.usage_limit}%): resuming launches!", flush=True)
                quota_paused = False

        if queue and free and not quota_paused and time.time() - last_start >= args.stagger_s:
            task, trial, tries = queue.pop(0)
            slot = free[0]
            log = open(logs / f"{task}_k{trial}.log", "ab")  # noqa: SIM115
            proc = subprocess.Popen(lab_command(args, task, trial, places[slot], cap), cwd=str(TREE),
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            log.close()
            running[slot] = (proc, task, trial, time.time(), tries)
            last_start = time.time()
            launches_since_probe += 1
            print(f"[batch] {time.strftime('%H:%M:%S')} {task} k{trial} (a{tries}) on GPU {places[slot]}", flush=True)

        if time.time() - last_status >= 30.0:
            write_status(logs, total=total, queue=len(queue), running=len(running), finished=finished,
                         quota_text=quota_text, quota_paused=quota_paused)
            last_status = time.time()
        time.sleep(2.0)

    write_status(logs, total=total, queue=len(queue), running=len(running), finished=finished,
                 quota_text=quota_text, quota_paused=quota_paused)
    (logs / "batch_summary.json").write_text(json.dumps(finished, indent=1) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--cells-file", default=None)
    parser.add_argument("--trials", type=lambda s: [int(x) for x in s.split(",") if x.strip()], default=[0])
    parser.add_argument("--gpus", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], required=True)
    parser.add_argument("--per-gpu", type=int, default=2)
    parser.add_argument("--max-simulators", type=int, default=None)
    parser.add_argument("--stagger-s", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--mode", choices=("dev", "evaluation"), default="dev")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="practice")
    access.add_access_args(parser)
    parser.add_argument("--quota-probe", default=DEFAULT_QUOTA_PROBE)
    parser.add_argument("--usage-limit", type=int, default=DEFAULT_USAGE_LIMIT)
    parser.add_argument("--wait-for-reset", action="store_true",
                        help="Pause new launches at usage-limit and automatically resume when weekly quota resets.")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--env", action="append", default=[])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ok_access, access_reason = access.validate_access(args)
    if not ok_access:
        print(f"[batch] {access_reason}", flush=True)
        return 4
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
