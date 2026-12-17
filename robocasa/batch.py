"""Multi-GPU batch scheduler for RoboCasa 365 (Target50 340-episode protocol or custom task lists), Codex CLI account mode.

    python -m robocasa.batch --root R --label L (--tasks TARGET50 | --cells-file FILE)
        [--split target] [--seeds 1-10] --gpus 0,1,2,3,4,5,6,7 [--per-gpu 2]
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

from libero_pro.batch import model_override, parse_int_spec
from robocasa.env import tasks as casa_tasks
from robocasa.lab import CasaCell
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


def read_cells(
    tasks_arg: list[str] | None,
    cells_file: str | None,
    default_split: str,
    seeds: list[int] | None,
) -> list[tuple[str, str, int]]:
    """Return unique ``(task_name, split, seed)`` cells in launch order."""
    cells: list[tuple[str, str, int]] = []
    if cells_file:
        for raw in Path(cells_file).read_text().splitlines():
            parts = raw.split("#", 1)[0].split()
            if not parts:
                continue
            if len(parts) == 1:
                seed_list = seeds if seeds is not None else [1]
                for s in seed_list:
                    cells.append((parts[0], default_split, s))
            elif len(parts) == 2:
                if parts[1].isdigit():
                    cells.append((parts[0], default_split, int(parts[1])))
                else:
                    seed_list = seeds if seeds is not None else [1]
                    for s in seed_list:
                        cells.append((parts[0], parts[1].lower(), s))
            elif len(parts) == 3:
                cells.append((parts[0], parts[1].lower(), int(parts[2])))
            else:
                raise ValueError(f"bad RoboCasa cell line {raw!r}: expected 'Task [split] [seed]'")
    for token in tasks_arg or []:
        upper = token.upper()
        if upper == "TARGET50":
            for t, sp, s in casa_tasks.target50_cells(interleave_seeds=True):
                if seeds is None or s in seeds:
                    cells.append((t, sp, s))
        elif upper in ("ATOMIC", "COMPOSITE_SEEN", "COMPOSITE_UNSEEN"):
            group_tasks, group_seeds = casa_tasks.TARGET50_GROUPS[upper.lower()]
            use_seeds = seeds if seeds is not None else list(group_seeds)
            for s in use_seeds:
                for t in group_tasks:
                    cells.append((t, default_split, s))
        else:
            use_seeds = seeds if seeds is not None else [1]
            for s in use_seeds:
                cells.append((token, default_split, s))
    seen, unique = set(), []
    for c in cells:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def done(root: Path, label: str, task_name: str, split: str, seed: int) -> bool:
    folder = book.find(root, label, CasaCell(task_name, split, seed))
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


def lab_command(args: argparse.Namespace, task_name: str, split: str, seed: int, gpu: str, cap: int) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "robocasa.lab",
        "--root",
        str(args.root),
        "--label",
        args.label,
        "--task",
        task_name,
        "--split",
        split,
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


def run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cells = [c for c in read_cells(args.tasks, args.cells_file, args.split, args.seeds) if not done(root, args.label, *c)]
    places = slots(args.gpus, args.per_gpu)
    cap = args.max_simulators or (len(places) + 4)
    logs = root / "logs" / args.label
    logs.mkdir(parents=True, exist_ok=True)
    stop = root / f"STOP.{args.label}"
    running: dict[int, tuple[subprocess.Popen, str, str, int, float, int]] = {}
    finished: list[dict] = []
    print(f"[robocasa.batch] {len(cells)} cells to run on {len(places)} slots (GPUs {','.join(args.gpus)}, cap {cap})", flush=True)
    queue: list[tuple[str, str, int, int]] = [(t, sp, s, 1) for t, sp, s in cells]
    total = len(queue)
    last_start = last_probe = last_status = 0.0
    launches_since_probe = 999
    quota_pct: int | None = None
    quota_text = "api" if access.uses_api(args) else "unchecked"
    quota_paused = False
    env = child_environment()
    target_model = model_override(args.env)

    while queue or running:
        for slot, (proc, task_name, split, seed, started, tries) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                minutes = round((time.time() - started) / 60.0, 1)
                finished.append(
                    {"task": task_name, "split": split, "seed": seed, "attempt": tries, "exit": proc.returncode, "minutes": minutes}
                )
                print(
                    f"[robocasa.batch] {time.strftime('%H:%M:%S')} {task_name} {split} s{seed} (a{tries}) exit {proc.returncode} ({minutes} min)",
                    flush=True,
                )
                if proc.returncode not in (0, 4) and not done(root, args.label, task_name, split, seed) and tries < args.max_attempts:
                    queue.append((task_name, split, seed, tries + 1))
        if stop.exists() and queue:
            print(f"[robocasa.batch] {stop} exists: {len(queue)} cells not launched", flush=True)
            queue = []
        free = [i for i in range(len(places)) if i not in running]
        now = time.time()
        probe_interval = 900.0 if quota_paused else 180.0
        if queue and free and args.codex_home and args.quota_probe and (
            launches_since_probe >= 6 or now - last_probe >= probe_interval
        ):
            offered, model_text = probe_model(args.codex_home, model=target_model)
            if offered is False:
                print(f"[robocasa.batch] model pre-flight refused ({model_text}): stopping launches", flush=True)
                quota_text = model_text
                queue = []
                continue
            pct, text = probe_quota(args.codex_home, args.quota_probe)
            last_probe = now
            launches_since_probe = 0
            quota_text = text
            if pct is not None:
                quota_pct = pct
            print(f"[robocasa.batch] {time.strftime('%H:%M:%S')} quota check: {quota_text}", flush=True)
            if quota_pct is not None and quota_pct >= args.usage_limit:
                if args.wait_for_reset:
                    if not quota_paused:
                        print(f"[robocasa.batch] quota {quota_pct}% >= {args.usage_limit}%: pausing until reset", flush=True)
                    quota_paused = True
                else:
                    print(f"[robocasa.batch] quota {quota_pct}% >= {args.usage_limit}%: stopping new launches", flush=True)
                    queue = []
            elif quota_pct is not None and quota_paused:
                print(f"[robocasa.batch] quota reset ({quota_pct}% < {args.usage_limit}%): resuming!", flush=True)
                quota_paused = False

        if queue and free and not quota_paused and time.time() - last_start >= args.stagger_s:
            task_name, split, seed, tries = queue.pop(0)
            slot = free[0]
            log_fh = open(logs / f"{task_name}_{split}_s{seed}.log", "ab")  # noqa: SIM115
            proc = subprocess.Popen(
                lab_command(args, task_name, split, seed, places[slot], cap),
                cwd=str(TREE),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
            log_fh.close()
            running[slot] = (proc, task_name, split, seed, time.time(), tries)
            last_start = time.time()
            launches_since_probe += 1
            print(f"[robocasa.batch] {time.strftime('%H:%M:%S')} {task_name} {split} s{seed} (a{tries}) on GPU {places[slot]}", flush=True)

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
    parser.add_argument("--tasks", nargs="*", default=None, help="Task names or TARGET50 / ATOMIC / COMPOSITE_SEEN / COMPOSITE_UNSEEN")
    parser.add_argument("--cells-file", default=None)
    parser.add_argument("--split", default="target", choices=casa_tasks.SPLITS)
    parser.add_argument("--seeds", type=parse_int_spec, default=None, help="Optional seed filter, e.g. 1-10 or 1")
    parser.add_argument("--gpus", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], required=True)
    parser.add_argument("--per-gpu", type=int, default=2)
    parser.add_argument("--max-simulators", type=int, default=None)
    parser.add_argument("--stagger-s", type=float, default=15.0)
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
        print(f"[robocasa.batch] {access_reason}", flush=True)
        return 4
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
