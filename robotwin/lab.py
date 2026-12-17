"""Run one RoboTwin 2.0 episode with WorldRUA and write its outcome.

    python -m robotwin.lab --root R --label L --task T --seed S [--index K] --gpu G
        [--task-config demo_clean] [--mode dev|evaluation] [--codex-home H | --codex-script FILE]
        [--env KEY=VALUE ...] [--video] [--timeout-h 2.5]

Two processes, as an official RoboDojo episode has (worldrua.lab.episode):

* the policy server: WorldRUA's RoboTwin policy shell (``robotwin.policy.serve``) in the policy interpreter; it starts
  the planner process (codex with a codex home, or the scripted stand-in with ``--codex-script``);
* the environment driver (``robotwin.env.driver``) in RoboTwin's interpreter, from RoboTwin's root: the scene, its
  seed and instruction, the episode loop and RoboTwin's own success check.

The cell is (task, evaluation seed S, episode index K): the K-th episode of RoboTwin's evaluation of seed S. Its
folder is ``R/runs/<label>/ep-<12 hex>``, a random id (so the paths the agent's processes are given name no task;
the cell is kept in ``R/book/<label>/``, outside ``runs/``)::

    record/      the episode's record (WORLDRUA_EPISODE_DIR); outcome.json is added after the episode
    robotwin/    the driver's result.json (RoboTwin's verdict) and video.mp4 (with --video)
    logs/        policy server and driver logs

``record/outcome.json`` is written only after both processes have stopped, so the agent never sees it.
Exit status: 0 verdict; 2 no verdict (infrastructure, or an episode that ended in a planner or base failure);
3 no seed gave the episode; 4 refused (a withheld task outside an evaluation, GPU 7, too many simulators, ...).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from worldrua.lab import access, book
from worldrua.lab.episode import (REFUSED_GPUS, episode_groups, free_port, host_env, is_done, kill_group, log, now_iso,
                                  parse_env, read_outcome, record_state, settle_records, stop_groups, wait_listening,
                                  write_outcome)
from worldrua.lab.validity import discard, episode_end, planner_failure
from robotwin import tasks
from robotwin.env.driver import CONFIG_EMBODIMENT, embodiment_name, parse_embodiment

TREE = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = "/mnt/sqh/rsi/robotwin/RoboTwin2"
ROBOTWIN_PYTHON = "/mnt/sqh/rsi/robotwin/venv/bin/python"
XPOLICYLAB = "/mnt/sqh/rsi/robotwin/XPolicyLab"
POLICY_PYTHON = "/root/ext/worldrua_runs/envs/policy/bin/python"
DRIVER = "robotwin.env.driver"
EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_NO_SEED, EXIT_REFUSED = 0, 2, 3, 4
#: RoboTwin simulators this machine runs at once (any runner, any label).
MAX_SIMULATORS = 2


@dataclass(frozen=True)
class TwinCell:
    """One RoboTwin episode: ``layout`` is the episode index K (the cell book's third field)."""

    task: str
    seed: int
    layout: int
    config: str = "demo_clean"

    @property
    def key(self) -> str:
        return f"robotwin/{self.config}/{self.task}/s{self.seed}/k{self.layout}"

    @property
    def line(self) -> str:
        return f"{self.task} {self.seed} {self.layout}"

    def as_dict(self) -> dict:
        return {"task": self.task, "seed": self.seed, "index": self.layout, "task_config": self.config}


def running_simulators(proc_root: Path = Path("/proc")) -> int:
    """RoboTwin environment drivers running on this machine (any runner)."""
    count = 0
    for entry in proc_root.iterdir() if proc_root.is_dir() else []:
        if not entry.name.isdigit():
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(w.decode(errors="ignore") == DRIVER for w in words) and int(entry.name) != os.getpid():
            count += 1
    return count


def process_env(base: dict, *, gpu: str, pythonpath: list[str], extra: dict | None = None) -> dict:
    env = {k: v for k, v in base.items() if not k.startswith("WORLDRUA_") and k not in ("CODEX_HOME", "PYTHONPATH")}
    no_proxy = ",".join(dict.fromkeys(["127.0.0.1", "localhost", *filter(None, env.get("NO_PROXY", "").split(","))]))
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "NO_PROXY": no_proxy, "no_proxy": no_proxy,
                "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ":".join(pythonpath)})
    env.update(extra or {})
    return host_env(env)


def server_variables(cell: TwinCell, cell_dir: Path, *, label: str, folder: str, role: str,
                     codex_home: str | None, codex_script: str | None) -> dict:
    out = {"WORLDRUA_EPISODE_DIR": str(cell_dir / "record"), "WORLDRUA_EPISODE_ID": f"{label}/{folder}",
           "WORLDRUA_CELL": cell.line, "WORLDRUA_LAYOUT": str(cell.layout), "WORLDRUA_ROLE": role}
    if codex_script:
        out["WORLDRUA_CODEX_SCRIPT"] = str(Path(codex_script).resolve())
    if codex_home:
        out["CODEX_HOME"] = out["WORLDRUA_CODEX_HOME"] = codex_home
    return out


def resolve_embodiment(text: str, robotwin_root: str, task_config: str) -> str:
    embodiment = parse_embodiment(text)
    if embodiment is None:
        import yaml

        path = Path(robotwin_root) / "env_cfg" / "task_config" / f"{task_config}.yml"
        embodiment = parse_embodiment((yaml.safe_load(path.read_text()) or {}).get("embodiment") or [])
    return embodiment_name(embodiment)


def read_result(path: Path) -> dict:
    data = book.read_json(path)
    return data if isinstance(data, dict) else {}


def run_cell(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    label = book.check_label(args.label)
    if not getattr(args, "allow_judge_gpu", False) and str(args.gpu).strip() in REFUSED_GPUS:
        log(f"refused: GPU {args.gpu} is not ours")
        return EXIT_REFUSED
    try:
        tasks.guard(args.task, args.mode)
        cell = TwinCell(args.task, int(args.seed), int(args.index), args.task_config)
    except (tasks.Refused, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    ok_access, access_reason = access.validate_access(args)
    if not ok_access:
        log(f"refused: {access_reason}")
        return EXIT_REFUSED
    try:
        embodiment = resolve_embodiment(args.embodiment, args.robotwin_root, cell.config)
        from robotwin.policy.model import body_for

        body_for(embodiment)
    except (OSError, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    running = running_simulators()
    if running >= args.max_simulators:
        log(f"refused: {running} RoboTwin simulators run already (at most {args.max_simulators})")
        return EXIT_REFUSED
    folder = book.claim(root, label, cell, platform="robotwin2")
    cell_dir = book.runs_dir(root, label) / folder
    if is_done(read_outcome(cell_dir)) and not args.force:
        log(f"{cell.key} ({folder}): done already")
        return EXIT_VERDICT
    if cell_dir.exists():  # an earlier attempt: out of the way, outside runs/
        aside = root / "aside" / label / f"{folder}.{time.strftime('%m%d%H%M%S')}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        cell_dir.rename(aside)
    logs = cell_dir / "logs"
    logs.mkdir(parents=True)
    out = cell_dir / "robotwin"
    started, started_iso = time.time(), now_iso()
    problems: list[str] = []
    book.update(root, label, folder, started=started_iso)
    port = free_port()
    xpl = str(Path(args.xpolicylab).resolve())
    server_env = process_env(dict(os.environ), gpu=args.gpu, pythonpath=[str(TREE), str(Path(xpl).parent), xpl],
                             extra={**server_variables(cell, cell_dir, label=label, folder=folder, role=args.role,
                                                       codex_home=args.codex_home, codex_script=args.codex_script),
                                    **access.server_access_variables(args),
                                    **dict(args.env or [])})
    driver_env = process_env(dict(os.environ), gpu=args.gpu, pythonpath=[str(TREE)])
    server_log = open(logs / "policy_server.log", "ab")  # noqa: SIM115
    server = subprocess.Popen([args.policy_python, "-m", "robotwin.policy.serve", "--port", str(port), "--host", "127.0.0.1",
                               f"embodiment={embodiment}"],
                              cwd=str(TREE), env=server_env, stdout=server_log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    driver, code = None, None
    command = [args.robotwin_python, "-m", DRIVER, "--robotwin-root", args.robotwin_root, "--task", cell.task,
               "--seed", str(cell.seed), "--index", str(cell.layout), "--task-config", cell.config, "--mode", args.mode,
               "--port", str(port), "--out", str(out), "--embodiment", embodiment,
               "--max-seed-tries", str(args.max_seed_tries), "--seed-cache", args.seed_cache]
    if args.instruction_type:
        command += ["--instruction-type", args.instruction_type]
    if args.video:
        command.append("--video")
    try:
        if not wait_listening(port, server, args.server_wait_s):
            problems.append("infra: policy server did not start")
            raise RuntimeError
        log(f"{folder}: policy server on {port}; RoboTwin driver on GPU {args.gpu}")
        with open(logs / "driver.log", "ab") as driver_log:
            driver = subprocess.Popen(command, cwd=str(TREE), env=driver_env, stdout=driver_log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = driver.wait(timeout=args.timeout_h * 3600)
            except subprocess.TimeoutExpired:
                problems.append(f"driver exceeded {args.timeout_h:g} h")
                kill_group(driver, wait_s=20.0)
                code = 124
        # The base finishes its record after the episode; give it the time.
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
        problems.append(f"infra: no RoboTwin verdict (driver exit {code}): {str(result.get('error'))[:300]}")
    elif not state["present"]:
        problems.append("the base wrote no episode.json")
    end_mode, end_reason = episode_end(record)
    failure = planner_failure(record) if evaluated else None
    if failure is not None:
        problems.append(f"infra: the episode ended in a planner or base failure, its verdict is set aside ({failure[:160]})")
    official = {k: result.get(k) for k in ("success", "steps", "step_limit", "sim_seed", "instruction",
                                           "instruction_type", "embodiment", "task_config", "seeds", "table_top_z")}
    outcome = {
        "schema": "worldrua.outcome/1", "platform": "robotwin2",
        "cell": cell.as_dict(), "label": label, "folder": folder,
        "evaluated": evaluated, "success": bool(result.get("success")) if evaluated else None,
        "score": (1.0 if result.get("success") else 0.0) if evaluated else None,
        "official": official, "embodiment": embodiment, "unstable": False, "role": args.role, "mode": args.mode,
        "policy": "WorldRUA/robotwin", "codex_home": access.access_tag(args),
        "scripted": bool(args.codex_script), "gpu": str(args.gpu), "driver_exit": code,
        "record": state, "end": end_mode, "end_reason": end_reason,
        "video": result.get("video"), "started": started_iso, "finished": now_iso(),
        "elapsed_s": round(time.time() - started, 1), "problems": problems,
    }
    if failure is not None:
        outcome = discard(outcome, failure)
    write_outcome(cell_dir, outcome)
    book.update(root, label, folder, finished=outcome["finished"],
                summary={k: outcome[k] for k in ("evaluated", "success", "score", "elapsed_s")})
    if code == EXIT_NO_SEED:
        log(f"CELL {cell.key} ({folder}): no seed gave the episode")
        return EXIT_NO_SEED
    verdict = ("no verdict" if not outcome["evaluated"] else ("success" if outcome["success"] else "fail"))
    log(f"CELL {cell.key} ({folder}) {verdict} ({outcome['elapsed_s']:.0f} s)")
    return EXIT_VERDICT if outcome["evaluated"] else EXIT_NO_VERDICT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Workspace: runs/ and book/ live here.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Evaluation seed S (seeds from 100000 * (1 + S)).")
    parser.add_argument("--index", type=int, default=0, help="Episode K of seed S.")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--embodiment", default=CONFIG_EMBODIMENT,
                        help="config (the task config's robot; official configs: aloha-agilex), aloha-agilex, or "
                             "ARX-X5,ARX-X5,0.6.")
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default=None)
    parser.add_argument("--mode", choices=tasks.MODES, default="dev",
                        help="evaluation: the only mode in which a withheld task is built.")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="practice")
    access.add_access_args(parser)
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the policy server.")
    parser.add_argument("--policy-python", default=POLICY_PYTHON)
    parser.add_argument("--robotwin-python", default=ROBOTWIN_PYTHON)
    parser.add_argument("--robotwin-root", default=ROBOTWIN_ROOT)
    parser.add_argument("--xpolicylab", default=XPOLICYLAB)
    parser.add_argument("--max-seed-tries", type=int, default=200)
    parser.add_argument("--seed-cache", default="/mnt/sqh/rsi/robotwin/worldrua_runs/seed_cache.json")
    parser.add_argument("--max-simulators", type=int, default=MAX_SIMULATORS)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--timeout-h", type=float, default=2.5)
    parser.add_argument("--wrap-up-s", type=float, default=120.0)
    parser.add_argument("--server-wait-s", type=float, default=600.0)
    parser.add_argument("--allow-judge-gpu", action="store_true", help="Allow GPU 7 when no local judge runs on it.")
    parser.add_argument("--force", action="store_true", help="Run again although the cell has an outcome.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.env = parse_env(args.env)
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
