"""Run a list of RoboTwin 2.0 cells with robotwin.lab, several at once on given GPUs, skipping cells already done.

    python -m robotwin.batch --root R --label L (--tasks T1 T2 ... | --cells-file FILE) [--seed 0]
        [--indices 0,1,...,19] [--task-config demo_randomized] --gpus 0,1,2,3,4,5,6,7 [--per-gpu 2]
        [--stagger-s 10] [--mode dev|evaluation] [--role practice|evaluation]
        (--codex-home H | --codex-script FILE) [--allow-judge-gpu] [--wait-for-reset] [--video] [--env KEY=VALUE ...]

A cell is (task, seed, index). ``--cells-file`` has one cell a line, ``task seed index`` (or ``task`` alone to expand
with ``--seed`` and ``--indices``; ``#`` starts a comment). ``quota_guard.sh`` is probed automatically when
``--codex-home`` is given so account usage never crosses ``--usage-limit`` (default 97 %, i.e. real 92 % on account a).
Logs: ``R/logs/<label>/<task>_s<seed>_k<index>.log``.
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

from robovolo.batch import (DEFAULT_QUOTA_PROBE, DEFAULT_USAGE_LIMIT, cell_in_flight, child_environment, probe_model,
                            probe_quota, slots, write_status)
from robotwin import tasks as twin_tasks
from robotwin.lab import TwinCell
from worldrua.lab import access, book
from worldrua.lab.episode import is_done, read_outcome

TREE = Path(__file__).resolve().parents[1]


def parse_indices(spec: str) -> list[int]:
    """Parse ``0,1,2`` or ``0-19`` into an ordered list of episode indices."""
    out: list[int] = []
    for chunk in spec.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def read_cells(tasks: list[str] | None, cells_file: str | None, seed: int, indices: list[int],
               default_config: str = "demo_randomized") -> list[tuple[str, str, int, int]]:
    """The cells ``(task, task_config, seed, index)`` in order, without repeats."""
    cells: list[tuple[str, str, int, int]] = []
    if cells_file:
        for raw in Path(cells_file).read_text().splitlines():
            line = raw.split("#", 1)[0].split()
            if not line:
                continue
            if len(line) == 1:
                cells += [(line[0], default_config, seed, k) for k in indices]
            elif len(line) == 2:
                cells.append((line[0], default_config, seed, int(line[1])))
            elif len(line) == 3:
                if line[1].lstrip("-").isdigit():
                    cells.append((line[0], default_config, int(line[1]), int(line[2])))
                else:
                    # leaderboard_main.txt format: 'task config K'
                    cells.append((line[0], line[1], seed, int(line[2])))
            elif len(line) == 4:
                cells.append((line[0], line[1], int(line[2]), int(line[3])))
            else:
                raise ValueError(f"bad cell line {raw!r}: 'task [config|seed] [index]'")
    expanded_tasks = list(tasks or [])
    if expanded_tasks == ["WITHHELD"]:
        interleaved = [t for pair in zip(twin_tasks.WITHHELD_F, twin_tasks.WITHHELD_N) for t in pair]
        for k in indices:
            for t in interleaved:
                cells.append((t, default_config, seed, k))
    else:
        for k in indices:
            for task in expanded_tasks:
                cells.append((task, default_config, seed, k))
    seen, out = set(), []
    for cell in cells:
        if cell not in seen:
            seen.add(cell)
            out.append(cell)
    return out


def done(root: Path, label: str, task: str, task_config: str, seed: int, index: int) -> bool:
    folder = book.find(root, label, TwinCell(task, seed, index, task_config))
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


def lab_command(args: argparse.Namespace, task: str, task_config: str, seed: int, index: int, gpu: str,
                cap: int) -> list[str]:
    command = [sys.executable, "-m", "robotwin.lab", "--root", str(args.root), "--label", args.label, "--task", task,
               "--seed", str(seed), "--index", str(index), "--task-config", task_config, "--gpu", gpu,
               "--mode", args.mode, "--role", args.role, "--max-simulators", str(cap)]
    if getattr(args, "embodiment", None):
        command += ["--embodiment", str(args.embodiment)]
    if getattr(args, "seed_cache", None):
        command += ["--seed-cache", str(args.seed_cache)]
    if getattr(args, "allow_judge_gpu", False):
        command.append("--allow-judge-gpu")
    command += access.forward_access_cli(args)
    if args.video:
        command.append("--video")
    for item in args.env or []:
        command += ["--env", item]
    return command


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    all_cells = read_cells(args.tasks, args.cells_file, args.seed, args.indices, args.task_config)
    cells = [c for c in all_cells if not done(root, args.label, *c)]
    places = slots(args.gpus, args.per_gpu)
    cap = args.max_simulators or len(places)
    logs = root / "logs" / args.label
    logs.mkdir(parents=True, exist_ok=True)
    stop = root / f"STOP.{args.label}"
    running: dict[int, tuple[subprocess.Popen, str, str, int, int, float, int]] = {}
    finished: list[dict] = []
    print(f"[batch] {len(cells)} RoboTwin cells to run on {len(places)} slots (GPUs {','.join(args.gpus)}, cap {cap})",
          flush=True)
    queue: list[tuple[str, str, int, int, int]] = [(t, cfg, s, k, 1) for t, cfg, s, k in cells]
    total = len(queue)
    last_start = 0.0
    last_probe = 0.0
    launches_since_probe = 999
    quota_pct: int | None = None
    quota_text = "unchecked"
    quota_paused = False
    last_status = 0.0
    env = child_environment()

    while queue or running:
        for slot, (proc, task, cfg, seed, index, started, tries) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                minutes = round((time.time() - started) / 60, 1)
                finished.append({"task": task, "task_config": cfg, "seed": seed, "index": index, "attempt": tries,
                                 "exit": proc.returncode, "minutes": minutes})
                print(f"[batch] {time.strftime('%H:%M:%S')} {task} {cfg} s{seed} k{index} (a{tries}) "
                      f"exit {proc.returncode} ({minutes} min)", flush=True)
                if (proc.returncode not in (0, 3, 4)
                        and not done(root, args.label, task, cfg, seed, index)
                        and tries < args.max_attempts):
                    queue.append((task, cfg, seed, index, tries + 1))
                    print(f"[batch] {time.strftime('%H:%M:%S')} {task} {cfg} s{seed} k{index} "
                          f"queued for retry {tries + 1}", flush=True)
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
            task, cfg, seed, index, tries = queue.pop(0)
            slot = free[0]
            log = open(logs / f"{task}_{cfg}_s{seed}_k{index}.log", "ab")  # noqa: SIM115
            proc = subprocess.Popen(lab_command(args, task, cfg, seed, index, places[slot], cap), cwd=str(TREE),
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            log.close()
            running[slot] = (proc, task, cfg, seed, index, time.time(), tries)
            last_start = time.time()
            launches_since_probe += 1
            print(f"[batch] {time.strftime('%H:%M:%S')} {task} {cfg} s{seed} k{index} (a{tries}) on GPU {places[slot]}",
                  flush=True)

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
    parser.add_argument("--tasks", nargs="*", default=None, help="Task names, or WITHHELD for the 10 withheld tasks.")
    parser.add_argument("--cells-file", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--indices", type=parse_indices, default=[0])
    parser.add_argument("--task-config", default="demo_randomized")
    parser.add_argument("--embodiment", default="config")
    parser.add_argument("--seed-cache", default="/mnt/sqh/rsi/robotwin/worldrua_runs/seed_cache.json")
    parser.add_argument("--gpus", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], required=True)
    parser.add_argument("--per-gpu", type=int, default=2)
    parser.add_argument("--max-simulators", type=int, default=None)
    parser.add_argument("--stagger-s", type=float, default=10.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--mode", choices=("dev", "evaluation"), default="dev")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="practice")
    access.add_access_args(parser)
    parser.add_argument("--quota-probe", default=DEFAULT_QUOTA_PROBE)
    parser.add_argument("--usage-limit", type=int, default=DEFAULT_USAGE_LIMIT)
    parser.add_argument("--wait-for-reset", action="store_true",
                        help="Pause new launches at usage-limit and automatically resume when weekly quota resets.")
    parser.add_argument("--allow-judge-gpu", action="store_true")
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
