"""Multi-GPU batch scheduler for LIBERO-Pro (Core-800 or custom suites), using Codex CLI account mode with quota guard.

    python -m libero_pro.batch --root R --label L (--suites S1 S2 ... | --cells-file FILE)
        [--tasks 0-9] [--seeds 0-9] --gpus 0,1,2,3,4,5,6,7 [--per-gpu 3]
        --mode evaluation --role evaluation (--codex-home H | --codex-script FILE)
        [--wait-for-reset] [--video] [--step-limit N] [--env KEY=VALUE ...]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from libero_pro.env import tasks as libero_tasks
from libero_pro.lab import LiberoCell
from robovolo.batch import (
    DEFAULT_QUOTA_PROBE,
    DEFAULT_USAGE_LIMIT,
    cell_in_flight,
    child_environment,
    probe_model,
    probe_quota,
    write_status,
)
from worldrua.lab import access, book
from worldrua.lab.episode import is_done, read_outcome

TREE = Path(__file__).resolve().parents[1]


def parse_int_spec(spec: str) -> list[int]:
    out: list[int] = []
    for chunk in (spec or "").split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def expand_suites(names: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in names or []:
        if raw.upper() in ("CORE8", "CORE_8"):
            out.extend(libero_tasks.CORE_8_SUITES)
        elif raw.upper() in ("ALL_PRO", "PRO16"):
            out.extend(libero_tasks.ALL_PRO_SUITES)
        else:
            out.append(raw.strip().lower())
    return out


def read_cells(
    suites: list[str] | None,
    cells_file: str | None,
    task_ids: list[int],
    seeds: list[int],
) -> list[tuple[str, int, int]]:
    """Return unique (suite, task_id, seed) cells in launch order (seed-major interleaved across suites & tasks)."""
    cells: list[tuple[str, int, int]] = []
    if cells_file:
        for raw in Path(cells_file).read_text().splitlines():
            parts = raw.split("#", 1)[0].split()
            if not parts:
                continue
            if len(parts) == 1:
                for s in seeds:
                    for t in task_ids:
                        cells.append((parts[0].lower(), t, s))
            elif len(parts) == 2:
                for s in seeds:
                    cells.append((parts[0].lower(), int(parts[1]), s))
            elif len(parts) == 3:
                cells.append((parts[0].lower(), int(parts[1]), int(parts[2])))
            else:
                raise ValueError(f"bad LIBERO-Pro cell line {raw!r}: expected 'suite [task_id [seed]]'")
    expanded = expand_suites(suites)
    if expanded:
        for s in seeds:
            for suite in expanded:
                for t in task_ids:
                    cells.append((suite, t, s))
    seen, unique = set(), []
    for c in cells:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def done(root: Path, label: str, suite: str, task_id: int, seed: int) -> bool:
    folder = book.find(root, label, LiberoCell(suite, task_id, seed))
    if not folder:
        return False
    cell_dir = book.runs_dir(root, label) / folder
    if cell_in_flight(cell_dir):
        return True
    outcome_file = cell_dir / "record" / "outcome.json"
    if not outcome_file.is_file():
        return False
    raw = book.read_json(outcome_file)
    return raw == {} or is_done(read_outcome(cell_dir))


def slots(gpus: list[str], per_gpu: int) -> list[str]:
    return [gpu for _, gpu in itertools.product(range(max(1, per_gpu)), gpus)]


def lab_command(args: argparse.Namespace, suite: str, task_id: int, seed: int, gpu: str, cap: int) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "libero_pro.lab",
        "--root",
        str(args.root),
        "--label",
        args.label,
        "--suite",
        suite,
        "--task-id",
        str(task_id),
        "--seed",
        str(seed),
        "--gpu",
        gpu,
        "--mode",
        args.mode,
        "--role",
        args.role,
        "--max-simulators",
        str(cap),
    ]
    cmd += access.forward_access_cli(args)
    if args.step_limit is not None:
        cmd += ["--step-limit", str(args.step_limit)]
    if args.video:
        cmd.append("--video")
    for item in args.env or []:
        cmd += ["--env", item]
    return cmd


def model_override(env_items: list[str] | None) -> str:
    for item in env_items or []:
        key, sep, val = item.partition("=")
        if sep and key.strip() == "WORLDRUA_MODEL" and val.strip():
            return val.strip()
    return os.environ.get("WORLDRUA_MODEL") or "gpt-6.2-astra"


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cells = [c for c in read_cells(args.suites, args.cells_file, args.tasks, args.seeds) if not done(root, args.label, *c)]
    places = slots(args.gpus, args.per_gpu)
    cap = args.max_simulators or (len(places) + 4)
    logs = root / "logs" / args.label
    logs.mkdir(parents=True, exist_ok=True)
    stop = root / f"STOP.{args.label}"
    running: dict[int, tuple[subprocess.Popen, str, int, int, float, int]] = {}
    finished: list[dict] = []
    print(f"[libero_pro.batch] {len(cells)} cells to run on {len(places)} slots (GPUs {','.join(args.gpus)}, cap {cap})", flush=True)
    queue: list[tuple[str, int, int, int]] = [(s, t, k, 1) for s, t, k in cells]
    total = len(queue)
    last_start = last_probe = last_status = 0.0
    launches_since_probe = 999
    quota_pct: int | None = None
    quota_text = "api" if access.uses_api(args) else "unchecked"
    quota_paused = False
    env = child_environment()
    target_model = model_override(args.env)

    while queue or running:
        for slot, (proc, suite, tid, seed, started, tries) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                minutes = round((time.time() - started) / 60.0, 1)
                finished.append(
                    {"suite": suite, "task_id": tid, "seed": seed, "attempt": tries, "exit": proc.returncode, "minutes": minutes}
                )
                print(
                    f"[libero_pro.batch] {time.strftime('%H:%M:%S')} {suite} t{tid} s{seed} (a{tries}) exit {proc.returncode} ({minutes} min)",
                    flush=True,
                )
                if proc.returncode not in (0, 4) and not done(root, args.label, suite, tid, seed) and tries < args.max_attempts:
                    queue.append((suite, tid, seed, tries + 1))
        if stop.exists() and queue:
            print(f"[libero_pro.batch] {stop} exists: {len(queue)} cells not launched", flush=True)
            queue = []
        free = [i for i in range(len(places)) if i not in running]
        now = time.time()
        probe_interval = 900.0 if quota_paused else 180.0
        if queue and free and args.codex_home and args.quota_probe and (
            launches_since_probe >= 6 or now - last_probe >= probe_interval
        ):
            offered, model_text = probe_model(args.codex_home, model=target_model)
            if offered is False:
                print(f"[libero_pro.batch] model pre-flight refused ({model_text}): stopping launches", flush=True)
                quota_text = model_text
                queue = []
                continue
            pct, text = probe_quota(args.codex_home, args.quota_probe)
            last_probe = now
            launches_since_probe = 0
            quota_text = text
            if pct is not None:
                quota_pct = pct
            print(f"[libero_pro.batch] {time.strftime('%H:%M:%S')} quota check: {quota_text}", flush=True)
            if quota_pct is not None and quota_pct >= args.usage_limit:
                if args.wait_for_reset:
                    if not quota_paused:
                        print(f"[libero_pro.batch] quota {quota_pct}% >= {args.usage_limit}%: pausing until reset", flush=True)
                    quota_paused = True
                else:
                    print(f"[libero_pro.batch] quota {quota_pct}% >= {args.usage_limit}%: stopping new launches", flush=True)
                    queue = []
            elif quota_pct is not None and quota_paused:
                print(f"[libero_pro.batch] quota reset ({quota_pct}% < {args.usage_limit}%): resuming!", flush=True)
                quota_paused = False

        if queue and free and not quota_paused and time.time() - last_start >= args.stagger_s:
            suite, tid, seed, tries = queue.pop(0)
            slot = free[0]
            log_fh = open(logs / f"{suite}_t{tid}_s{seed}.log", "ab")  # noqa: SIM115
            proc = subprocess.Popen(
                lab_command(args, suite, tid, seed, places[slot], cap),
                cwd=str(TREE),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
            log_fh.close()
            running[slot] = (proc, suite, tid, seed, time.time(), tries)
            last_start = time.time()
            launches_since_probe += 1
            print(f"[libero_pro.batch] {time.strftime('%H:%M:%S')} {suite} t{tid} s{seed} (a{tries}) on GPU {places[slot]}", flush=True)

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--suites", nargs="*", default=None, help="Suite names or CORE8 / PRO16")
    parser.add_argument("--cells-file", default=None)
    parser.add_argument("--tasks", type=parse_int_spec, default=list(range(10)), help="e.g. 0-9 or 0,1,2")
    parser.add_argument("--seeds", type=parse_int_spec, default=list(range(10)), help="e.g. 0-9 or 0")
    parser.add_argument("--gpus", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], required=True)
    parser.add_argument("--per-gpu", type=int, default=3)
    parser.add_argument("--max-simulators", type=int, default=None)
    parser.add_argument("--stagger-s", type=float, default=12.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--mode", choices=("dev", "evaluation"), default="evaluation")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="evaluation")
    access.add_access_args(parser)
    parser.add_argument("--quota-probe", default=DEFAULT_QUOTA_PROBE)
    parser.add_argument("--usage-limit", type=int, default=DEFAULT_USAGE_LIMIT)
    parser.add_argument("--wait-for-reset", action="store_true")
    parser.add_argument("--step-limit", type=int, default=None)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--env", action="append", default=[])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ok_access, access_reason = access.validate_access(args)
    if not ok_access:
        print(f"[libero_pro.batch] {access_reason}", flush=True)
        return 4
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
