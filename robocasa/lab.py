"""Run one RoboCasa 365 episode with WorldRUA and write its sequestered outcome.

    python -m robocasa.lab --root R --label L --task OpenDrawer [--split target] [--seed 1] --gpu G
        [--mode dev|evaluation] (--codex-home H | --codex-script FILE) [--step-limit N] [--video]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from robocasa.env import tasks
from worldrua.lab import access, book
from worldrua.lab.episode import (
    episode_groups,
    free_port,
    host_env,
    is_done,
    kill_group,
    log,
    now_iso,
    parse_env,
    read_outcome,
    record_state,
    settle_records,
    stop_groups,
    wait_listening,
    write_outcome,
)
from worldrua.lab.validity import discard, episode_end, planner_failure

TREE = Path(__file__).resolve().parents[1]
ROBOCASA_PYTHON = "/mnt/sqh/rsi/robocasa/venv/bin/python"
ROBOCASA_ASSETS = "/mnt/sqh/rsi/robocasa/assets"
ROBOCASA_MACROS = "/mnt/sqh/rsi/robocasa/macros_private.py"
XPOLICYLAB = "/mnt/sqh/rsi/robotwin/XPolicyLab"
POLICY_PYTHON = "/root/ext/worldrua_runs/envs/policy/bin/python"
DRIVER_SCRIPT = TREE / "robocasa" / "env" / "driver.py"
EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_REFUSED = 0, 2, 4
MAX_SIMULATORS = 8
ALLOWED_GPUS = tuple(str(g) for g in range(8))


@dataclass(frozen=True)
class CasaCell:
    task: str
    split: str = "target"
    seed: int = 1

    @property
    def layout(self) -> int:
        return int(self.seed)

    @property
    def group(self) -> str:
        return tasks.group_of(self.task)

    @property
    def key(self) -> str:
        return f"robocasa/{self.split}/{self.task}/s{self.seed}"

    @property
    def line(self) -> str:
        return f"{self.task} {self.seed} {self.layout}"

    def as_dict(self) -> dict:
        return {"task": self.task, "group": self.group, "split": self.split, "seed": int(self.seed)}


def running_simulators(proc_root: Path = Path("/proc")) -> int:
    needle = b"robocasa/env/driver.py"
    count = 0
    for entry in proc_root.iterdir() if proc_root.is_dir() else []:
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if needle in raw:
            count += 1
    return count


def process_env(base: dict, *, gpu: str | None, pythonpath: list[str], extra: dict | None = None) -> dict:
    env = {
        k: v
        for k, v in base.items()
        if not k.startswith("WORLDRUA_") and k not in ("CODEX_HOME", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "RLDX_RESET_SEED")
    }
    no_proxy = ",".join(dict.fromkeys(["127.0.0.1", "localhost", *filter(None, env.get("NO_PROXY", "").split(","))]))
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
            "PYTHONPATH": ":".join(pythonpath),
            "NUMBA_CACHE_DIR": env.get("NUMBA_CACHE_DIR") or str(Path(tempfile.gettempdir()) / "numba_robocasa"),
        }
    )
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.update(extra or {})
    out = host_env(env)
    if gpu is None:
        out.pop("CUDA_VISIBLE_DEVICES", None)
    return out


def server_variables(
    cell: CasaCell,
    cell_dir: Path,
    *,
    label: str,
    folder: str,
    role: str,
    codex_home: str | None,
    codex_script: str | None,
) -> dict:
    out = {
        "WORLDRUA_EPISODE_DIR": str(cell_dir / "record"),
        "WORLDRUA_EPISODE_ID": f"{label}/{folder}",
        "WORLDRUA_CELL": cell.line,
        "WORLDRUA_LAYOUT": str(cell.layout),
        "WORLDRUA_ROLE": role,
    }
    if codex_script:
        out["WORLDRUA_CODEX_SCRIPT"] = str(Path(codex_script).resolve())
    if codex_home:
        out["CODEX_HOME"] = out["WORLDRUA_CODEX_HOME"] = codex_home
    return out


def read_result(path: Path) -> dict:
    data = book.read_json(path)
    return data if isinstance(data, dict) else {}


def run_cell(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    label = book.check_label(args.label)
    gpu = str(args.gpu).strip()
    if gpu not in args.allowed_gpus:
        log(f"refused: GPU {args.gpu} not in allowed GPUs ({', '.join(args.allowed_gpus)})")
        return EXIT_REFUSED
    ok_access, access_reason = access.validate_access(args)
    if not ok_access:
        log(f"refused: {access_reason}")
        return EXIT_REFUSED
    try:
        clean_task, clean_split = tasks.guard(
            args.task, args.split, int(args.seed), args.mode, scripted=bool(args.codex_script)
        )
        cell = CasaCell(clean_task, clean_split, int(args.seed))
    except (tasks.Refused, ValueError) as exc:
        log(f"refused: {exc}")
        return EXIT_REFUSED
    running = running_simulators()
    if running >= args.max_simulators:
        log(f"refused: {running} RoboCasa drivers running already (max {args.max_simulators})")
        return EXIT_REFUSED
    folder = book.claim(root, label, cell, platform="robocasa365")
    cell_dir = book.runs_dir(root, label) / folder
    if is_done(read_outcome(cell_dir)) and not args.force:
        log(f"{cell.key} ({folder}): done already")
        return EXIT_VERDICT
    if cell_dir.exists():
        aside = root / "aside" / label / f"{folder}.{time.strftime('%m%d%H%M%S')}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        cell_dir.rename(aside)
    logs = cell_dir / "logs"
    logs.mkdir(parents=True)
    out = cell_dir / "robocasa"
    Path(os.environ.get("NUMBA_CACHE_DIR") or (Path(tempfile.gettempdir()) / "numba_robocasa")).mkdir(
        parents=True, exist_ok=True
    )
    started, started_iso = time.time(), now_iso()
    problems: list[str] = []
    book.update(root, label, folder, started=started_iso)
    port = free_port()
    xpl = str(Path(args.xpolicylab).resolve())
    server_env = process_env(
        dict(os.environ),
        gpu=gpu,
        pythonpath=[str(TREE), str(Path(xpl).parent), xpl],
        extra={
            **server_variables(
                cell,
                cell_dir,
                label=label,
                folder=folder,
                role=args.role,
                codex_home=args.codex_home,
                codex_script=args.codex_script,
            ),
            **access.server_access_variables(args),
            **dict(args.env or []),
        },
    )
    # Deliberately omit TREE from driver PYTHONPATH so `import robocasa` resolves to site-packages/robocasa!
    driver_env = process_env(
        dict(os.environ),
        gpu=None,
        pythonpath=[xpl],
        extra={
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "ROBOCASA_ASSETS_PATH": str(args.assets_path),
            "ROBOCASA_MACROS_PATH": str(args.macros_path),
        },
    )
    server_log = open(logs / "policy_server.log", "ab")  # noqa: SIM115
    server = subprocess.Popen(
        [args.policy_python, "-m", "robocasa.policy.serve", "--port", str(port), "--host", "127.0.0.1"],
        cwd=str(TREE),
        env=server_env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    driver, code = None, None
    command = [
        args.robocasa_python,
        str(DRIVER_SCRIPT),
        "--task",
        cell.task,
        "--split",
        cell.split,
        "--seed",
        str(cell.seed),
        "--mode",
        args.mode,
        "--port",
        str(port),
        "--out",
        str(out),
        "--cuda-device",
        gpu,
    ]
    if args.step_limit is not None:
        command += ["--step-limit", str(args.step_limit)]
    if args.codex_script:
        command.append("--scripted")
    if args.video:
        command.append("--video")
    try:
        if not wait_listening(port, server, args.server_wait_s):
            problems.append("infra: policy server did not start")
            raise RuntimeError
        log(f"{folder}: policy server on {port}; RoboCasa 365 driver on GPU {gpu}")
        with open(logs / "driver.log", "ab") as driver_log:
            driver = subprocess.Popen(
                command,
                cwd=str(TREE),
                env=driver_env,
                stdout=driver_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = driver.wait(timeout=args.timeout_h * 3600)
            except subprocess.TimeoutExpired:
                problems.append(f"driver exceeded {args.timeout_h:g} h")
                kill_group(driver, wait_s=20.0)
                code = 124
        deadline = time.monotonic() + args.wrap_up_s
        while record_state(cell_dir)["present"] and not record_state(cell_dir)["complete"]:
            if server.poll() is not None or time.monotonic() > deadline:
                break
            time.sleep(2.0)
    except RuntimeError:
        pass
    finally:
        kill_group(driver)
        kill_group(server)
        server_log.close()
        strays = episode_groups(cell_dir)
        if strays:
            problems.append(f"stopped {len(strays)} process group(s) the episode left running")
            stop_groups(strays)

    result = read_result(out / "result.json")
    state = record_state(cell_dir)
    record = settle_records(cell_dir)
    evaluated = bool(result.get("evaluated"))
    if not evaluated:
        problems.append(f"infra: no RoboCasa verdict (driver exit {code}): {str(result.get('error'))[:300]}")
    elif not state["present"]:
        problems.append("the base wrote no episode.json")
    end_mode, end_reason = episode_end(record)
    failure = planner_failure(record) if evaluated else None
    if failure is not None:
        problems.append(f"infra: episode ended in planner/base failure, verdict set aside ({failure[:160]})")
    official = {
        k: result.get(k)
        for k in ("success", "score", "steps", "step_limit", "base_horizon", "terminated_at_step", "instruction", "control_hz")
    }
    outcome = {
        "schema": "worldrua.outcome/1",
        "platform": "robocasa365",
        "cell": cell.as_dict(),
        "label": label,
        "folder": folder,
        "evaluated": evaluated,
        "success": bool(result.get("success")) if evaluated else None,
        "score": (1.0 if result.get("success") else 0.0) if evaluated else None,
        "official": official,
        "unstable": False,
        "role": args.role,
        "mode": args.mode,
        "policy": "WorldRUA/robocasa",
        "codex_home": access.access_tag(args),
        "scripted": bool(args.codex_script),
        "gpu": gpu,
        "driver_exit": code,
        "record": state,
        "end": end_mode,
        "end_reason": end_reason,
        "video": result.get("video"),
        "started": started_iso,
        "finished": now_iso(),
        "elapsed_s": round(time.time() - started, 1),
        "problems": problems,
    }
    if failure is not None:
        outcome = discard(outcome, failure)
    write_outcome(cell_dir, outcome)
    book.update(
        root,
        label,
        folder,
        finished=outcome["finished"],
        summary={k: outcome[k] for k in ("evaluated", "success", "score", "elapsed_s")},
    )
    verdict = "no verdict" if not outcome["evaluated"] else ("success" if outcome["success"] else "fail")
    log(f"CELL {cell.key} ({folder}) {verdict} ({outcome['elapsed_s']:.0f} s)")
    return EXIT_VERDICT if outcome["evaluated"] else EXIT_NO_VERDICT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", required=True, help="RoboCasa 365 task name, e.g. OpenDrawer")
    parser.add_argument("--split", default="target", choices=tasks.SPLITS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu", required=True)
    parser.add_argument(
        "--allowed-gpus",
        type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()),
        default=ALLOWED_GPUS,
    )
    parser.add_argument("--mode", choices=tasks.MODES, default="dev")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="practice")
    access.add_access_args(parser)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--policy-python", default=POLICY_PYTHON)
    parser.add_argument("--robocasa-python", default=ROBOCASA_PYTHON)
    parser.add_argument("--assets-path", default=ROBOCASA_ASSETS)
    parser.add_argument("--macros-path", default=ROBOCASA_MACROS)
    parser.add_argument("--xpolicylab", default=XPOLICYLAB)
    parser.add_argument("--max-simulators", type=int, default=MAX_SIMULATORS)
    parser.add_argument("--step-limit", type=int, default=None)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--timeout-h", type=float, default=2.0)
    parser.add_argument("--wrap-up-s", type=float, default=120.0)
    parser.add_argument("--server-wait-s", type=float, default=600.0)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.env = parse_env(args.env)
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
