"""Run one RoboVoLo (RoboLab) episode with WorldRUA and write its outcome.

    python -m robovolo.lab --root R --label L --task T [--trial K] --gpu G [--mode dev|evaluation]
        (--codex-home H | --codex-script FILE) [--env KEY=VALUE ...] [--video] [--timeout-h 3]

Two processes, as an official RoboDojo episode has (worldrua.lab.episode):

* the policy server: WorldRUA's RoboVoLo policy shell (``robovolo.policy.serve``) in the policy interpreter; it
  starts the planner process (codex with a codex home, or the scripted stand-in with ``--codex-script``);
* the environment driver (``robovolo.env.driver``) in RoboLab's interpreter: RoboLab's official environment for the
  task, the episode loop and RoboLab's own verdict.

The cell is (task, trial K): trial K of RoboVoLo's three per task. Its folder is ``R/runs/<label>/ep-<12 hex>``, a
random id (the paths the agent's processes are given name no task; the cell is kept in ``R/book/<label>/``)::

    record/      the episode's record (WORLDRUA_EPISODE_DIR); outcome.json is added after the episode
    robovolo/    the driver's result.json (RoboLab's verdict), RoboLab's own records (robolab/) and video.mp4
    logs/        policy server and driver logs

``record/outcome.json`` is written only after both processes have stopped, so the agent never sees it.
Exit status: 0 verdict; 2 no verdict (infrastructure, or an episode that ended in a planner or base failure);
4 refused (a RoboVoLo task with the model outside an evaluation, a GPU not ours, too many simulators, ...).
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
from worldrua.lab.episode import (episode_groups, free_port, host_env, is_done, kill_group, log, now_iso, parse_env,
                                  read_outcome, record_state, settle_records, stop_groups, wait_listening, write_outcome)
from worldrua.lab.validity import discard, episode_end, planner_failure
from robovolo.env import tasks

TREE = Path(__file__).resolve().parents[1]
ROBOLAB_PYTHON = "/mnt/sqh/workspace/RPent/data/RoboLab/.venv-51/bin/python"
XPOLICYLAB = "/mnt/sqh/rsi/robotwin/XPolicyLab"
POLICY_PYTHON = "/root/ext/worldrua_runs/envs/policy/bin/python"
DRIVER = "robovolo.env.driver"
EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_REFUSED = 0, 2, 4
#: RoboLab simulators this machine runs at once (any runner, any label; --max-simulators), and the GPUs that may be
#: given (--allowed-gpus; several simulators may share one GPU when the cap allows).
MAX_SIMULATORS = 2
ALLOWED_GPUS = tuple(str(g) for g in range(8))
#: The Franka's joint speed limits are 2.175 rad/s (joints 1-4) and 2.61 rad/s (5-7); WorldRUA's controller drives
#: every joint at most this fast here (RoboDojo's ARX X5: 4 rad/s).
JOINT_SPEED_RAD_S = "2.0"


@dataclass(frozen=True)
class VoloCell:
    """One RoboVoLo episode: ``layout`` is the trial K (the cell book's third field); ``seed`` is always 0 (RoboLab's
    runner builds every environment with seed 0)."""

    task: str
    layout: int
    suite: str = "robovolo"
    seed: int = 0

    @property
    def key(self) -> str:
        return f"robovolo/{self.suite}/{self.task}/k{self.layout}"

    @property
    def line(self) -> str:
        return f"{self.task} {self.seed} {self.layout}"

    def as_dict(self) -> dict:
        return {"task": self.task, "trial": self.layout, "suite": self.suite}


def running_simulators(proc_root: Path = Path("/proc")) -> int:
    """RoboVoLo environment drivers running on this machine (any runner)."""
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
                "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ":".join(pythonpath), "OMNI_KIT_ACCEPT_EULA": "YES"})
    env.update(extra or {})
    return host_env(env)


def server_variables(cell: VoloCell, cell_dir: Path, *, label: str, folder: str, role: str,
                     codex_home: str | None, codex_script: str | None) -> dict:
    out = {"WORLDRUA_EPISODE_DIR": str(cell_dir / "record"), "WORLDRUA_EPISODE_ID": f"{label}/{folder}",
           "WORLDRUA_CELL": cell.line, "WORLDRUA_LAYOUT": str(cell.layout), "WORLDRUA_ROLE": role,
           "WORLDRUA_JOINT_SPEED_RAD_S": JOINT_SPEED_RAD_S}
    if codex_script:
        out["WORLDRUA_CODEX_SCRIPT"] = str(Path(codex_script).resolve())
    if codex_home:
        out["CODEX_HOME"] = out["WORLDRUA_CODEX_HOME"] = codex_home
    return out


def annotate(cell_dir: Path, out: Path, label: str, outcome: dict, problems: list[str]) -> str | None:
    """The annotated episode video (worldrua.lab.video: the shoulder camera large, the front and wrist cameras beside
    it, the planner's words and the group timeline below), rendered after the episode; None when it fails."""
    from worldrua.lab import video

    facts = {"success": outcome.get("success"), "score": None}
    try:
        video.render(cell_dir, out, label, facts)
        return str(out)
    except Exception as error:  # noqa: BLE001 - the video is a by-product
        problems.append(f"annotated video: {type(error).__name__}: {str(error)[:200]}")
        return None


def read_result(path: Path) -> dict:
    data = book.read_json(path)
    return data if isinstance(data, dict) else {}


def run_cell(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    label = book.check_label(args.label)
    gpu = str(args.gpu).strip()
    if gpu not in args.allowed_gpus:
        log(f"refused: GPU {args.gpu} is not ours (allowed: {', '.join(args.allowed_gpus)})")
        return EXIT_REFUSED
    ok_access, access_reason = access.validate_access(args)
    if not ok_access:
        log(f"refused: {access_reason}")
        return EXIT_REFUSED
    try:
        suite = tasks.guard(args.task, args.mode, scripted=bool(args.codex_script))
        if int(args.trial) < 0:
            raise ValueError("the trial is non-negative")
        cell = VoloCell(args.task, int(args.trial), suite)
    except (tasks.Refused, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    running = running_simulators()
    if running >= args.max_simulators:
        log(f"refused: {running} RoboLab simulators run already (at most {args.max_simulators})")
        return EXIT_REFUSED
    folder = book.claim(root, label, cell, platform="robovolo")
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
    out = cell_dir / "robovolo"
    started, started_iso = time.time(), now_iso()
    problems: list[str] = []
    book.update(root, label, folder, started=started_iso)
    port = free_port()
    xpl = str(Path(args.xpolicylab).resolve())
    server_env = process_env(dict(os.environ), gpu=gpu, pythonpath=[str(TREE), str(Path(xpl).parent), xpl],
                             extra={**server_variables(cell, cell_dir, label=label, folder=folder, role=args.role,
                                                       codex_home=args.codex_home, codex_script=args.codex_script),
                                    **access.server_access_variables(args),
                                    **dict(args.env or [])})
    driver_env = process_env(dict(os.environ), gpu=gpu, pythonpath=[str(TREE), xpl])
    server_log = open(logs / "policy_server.log", "ab")  # noqa: SIM115
    server = subprocess.Popen([args.policy_python, "-m", "robovolo.policy.serve", "--port", str(port), "--host", "127.0.0.1"],
                              cwd=str(TREE), env=server_env, stdout=server_log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    driver, code = None, None
    command = [args.robolab_python, "-m", DRIVER, "--task", cell.task, "--trial", str(cell.layout), "--suite", suite,
               "--mode", args.mode, "--port", str(port), "--out", str(out), "--instruction-type", args.instruction_type]
    if args.codex_script:
        command.append("--scripted")
    if args.video:
        command.append("--video")
    try:
        if not wait_listening(port, server, args.server_wait_s):
            problems.append("infra: policy server did not start")
            raise RuntimeError
        log(f"{folder}: policy server on {port}; RoboLab driver on GPU {gpu}")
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
        problems.append(f"infra: no RoboLab verdict (driver exit {code}): {str(result.get('error'))[:300]}")
    elif not state["present"]:
        problems.append("the base wrote no episode.json")
    end_mode, end_reason = episode_end(record)
    failure = planner_failure(record) if evaluated else None
    if failure is not None:
        problems.append(f"infra: the episode ended in a planner or base failure, its verdict is set aside ({failure[:160]})")
    official = {k: result.get(k) for k in ("success", "score", "reason", "events", "steps", "step_limit",
                                           "terminated_at_step", "instruction", "control_hz")}
    outcome = {
        "schema": "worldrua.outcome/1", "platform": "robovolo",
        "cell": cell.as_dict(), "label": label, "folder": folder,
        "evaluated": evaluated, "success": bool(result.get("success")) if evaluated else None,
        "score": (1.0 if result.get("success") else 0.0) if evaluated else None,
        "official": official, "unstable": False, "role": args.role, "mode": args.mode,
        "policy": "WorldRUA/robovolo", "codex_home": access.access_tag(args),
        "scripted": bool(args.codex_script), "gpu": gpu, "driver_exit": code,
        "record": state, "end": end_mode, "end_reason": end_reason,
        "video": result.get("video"), "started": started_iso, "finished": now_iso(),
        "elapsed_s": round(time.time() - started, 1), "problems": problems,
    }
    if failure is not None:
        outcome = discard(outcome, failure)
    if args.video and (out / "cam_head.mp4").is_file():
        outcome["annotated_video"] = annotate(cell_dir, out / "annotated.mp4", label, outcome, problems)
    write_outcome(cell_dir, outcome)
    book.update(root, label, folder, finished=outcome["finished"],
                summary={k: outcome[k] for k in ("evaluated", "success", "score", "elapsed_s")})
    verdict = ("no verdict" if not outcome["evaluated"] else ("success" if outcome["success"] else "fail"))
    log(f"CELL {cell.key} ({folder}) {verdict} ({outcome['elapsed_s']:.0f} s)")
    return EXIT_VERDICT if outcome["evaluated"] else EXIT_NO_VERDICT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Workspace: runs/ and book/ live here.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", required=True, help="RoboLab task class (RoboVoLo or RoboLab benchmark).")
    parser.add_argument("--trial", type=int, default=0, help="Trial K of RoboVoLo's three per task.")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--allowed-gpus", type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()),
                        default=ALLOWED_GPUS)
    parser.add_argument("--mode", choices=tasks.MODES, default="dev",
                        help="evaluation: the only mode in which a RoboVoLo task runs with the model.")
    parser.add_argument("--role", choices=("practice", "evaluation"), default="practice")
    parser.add_argument("--instruction-type", default="default")
    access.add_access_args(parser)
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the policy server.")
    parser.add_argument("--policy-python", default=POLICY_PYTHON)
    parser.add_argument("--robolab-python", default=ROBOLAB_PYTHON)
    parser.add_argument("--xpolicylab", default=XPOLICYLAB)
    parser.add_argument("--max-simulators", type=int, default=MAX_SIMULATORS)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--timeout-h", type=float, default=3.0)
    parser.add_argument("--wrap-up-s", type=float, default=120.0)
    parser.add_argument("--server-wait-s", type=float, default=600.0)
    parser.add_argument("--force", action="store_true", help="Run again although the cell has an outcome.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.env = parse_env(args.env)
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
