"""Run one official RoboDojo episode of one (task, seed, layout) cell and write its outcome.

    python -m worldrua.lab.episode --root R --label L --task T --seed S --layout N --gpu G --eval-root E
        [--policy WorldRUA] [--policy-env PY] [--codex-home H]
        [--role practice|evaluation] [--mode dev|confirmation]

The episode runs as the official evaluation runs it: the policy shell's own server script
(``XPolicyLab/policy/<policy>/setup_eval_policy_server.sh``, standard XPolicyLab arguments, arx_x5 /
joint) and RoboDojo's client behind the shell's ``setup_eval_env_client.sh`` (``scripts/eval_policy.sh``).
One layout is selected as XPolicyLab's layout selection does it: a resume manifest that leaves every other
layout of the seed out, and ``EVAL_NUM=1``.

The cell's folder is ``R/runs/<label>/ep-<12 hex>`` (its cell is kept in ``R/book/<label>/``)::

    record/                the episode's record (DESIGN section 6): WORLDRUA_EPISODE_DIR. The base creates it and
                           writes episode.json and rounds/NNN/ there; after the episode the runner adds
                           outcome.json
    robodojo/              the client's _result.json and one video per camera
    logs/                  policy server and client logs
    attempts/record_<k>/   earlier episodes of a client restart (the base numbers them record_2, record_3, ...)

``record/`` does not exist when the policy server starts (the base takes an existing one for a client restart).
``outcome.json`` holds the official verdict (``success``, ``score``); it is written only once the episode is over
and both processes are stopped, so the agent never sees it.

Environment the policy server gets (beside the shell's):

* ``WORLDRUA_EPISODE_DIR``   ``<cell>/record``;
* ``WORLDRUA_EPISODE_ID``    ``<label>/<folder>``, an opaque id;
* ``WORLDRUA_CELL``          ``task seed layout``; ``WORLDRUA_LAYOUT`` the layout id (the record's cell field);
* ``WORLDRUA_COMMIT``        the frozen commit of the evaluation root;
* ``WORLDRUA_ROLE``          practice or evaluation;
* ``WORLDRUA_CODEX_HOME`` and ``CODEX_HOME``  the codex home the dispatcher picked, if any.

Exit status: 0 the official verdict is written (or was there already); 2 no verdict (infrastructure: the
dispatcher runs the cell again; this includes an episode that ended in a planner or base failure, whose official
score is kept as ``discarded_official`` but not counted, :mod:`worldrua.lab.validity`); 3 RoboDojo refused the layout (unstable scene, recorded in
``R/layouts/<seed>_rejected.json``; no fallback layout is run); 4 refused before anything started (a held-out
cell outside confirmation mode, an Open task outside evaluation, a bad evaluation root).

The sequence, environment, ports and failure handling follow RPent's runner (rpent/lab/xpl_cell.py of
/root/ext/frozen/lb-cand-3) and Q0-Preview's launch scripts; nothing of either is imported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from worldrua.lab import book
from worldrua.lab.cells import MODES, ROLES, Cell, GuardError, guard
from worldrua.lab.validity import discard, effective_outcome, episode_end, planner_failure

BENCH = "RoboDojo"
POLICY = "WorldRUA"
ENV_CFG = "arx_x5"
ACTION_TYPE = "joint"
CKPT = "no-checkpoint"
#: The policy server's interpreter: one that runs XPolicyLab's websocket server (websockets >= 13, msgpack-numpy).
DEFAULT_POLICY_ENV = "/root/ext/worldrua_runs/envs/policy"  # RoboDojo site-packages + websockets 14.2 + cuRobo; simate lacks them
#: m1's driver-580 user-space graphics and CUDA libraries (first in LD_LIBRARY_PATH) and NVIDIA's EGL vendor file.
NV580GL = "/mnt/sqh/rsi/nv580gl"
CUDA_LIB = "/usr/local/cuda/lib64"
EGL_VENDOR = f"{NV580GL}/10_nvidia.json"
UNSTABLE = re.compile(r"UnStableError|All scene Unstable|unstable_nums: [1-9]|Unstable nums: [1-9]")
#: What Kit logs when its RTX renderer did not start; it then waits on an error dialog for ever.
RENDERER_FAILED = ("HydraEngine rtx failed creating scene renderer", "rtx driver verification failed")
#: A restart of the client's Python by eval_policy.sh's own retry loop (the episode starts again).
CLIENT_RESTART = re.compile(r"\[eval_policy\] python exited rc=\d+, restarting")
RECORD = "record"
#: GPUs no episode may use (m1's GPU 7 runs the shared judge).
REFUSED_GPUS = frozenset({"7"})
EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_UNSTABLE, EXIT_REFUSED = 0, 2, 3, 4


class Refused(RuntimeError):
    """The cell cannot run as asked (exit 4)."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def additional_info(ckpt: str = CKPT, action_type: str = ACTION_TYPE) -> str:
    return f"ckpt_name={ckpt},action_type={action_type}"


# -- the evaluation root -------------------------------------------------------------------------------------------

def layout_count(eval_root: Path, task: str, seed: int) -> int:
    folder = eval_root / "Assets" / "Eval_Layout" / BENCH / ENV_CFG / str(seed)
    pattern = re.compile(rf"{re.escape(task)}_\d+\.json")
    return sum(1 for p in folder.iterdir() if pattern.fullmatch(p.name)) if folder.is_dir() else 0


def root_manifest(eval_root: Path) -> dict[str, Any]:
    """The installer's record of an evaluation root (``roots/<name>.json`` beside the root), or ``{}``."""
    data = book.read_json(eval_root.parent / f"{eval_root.name}.json")
    return data if isinstance(data, dict) else {}


def check_eval_root(eval_root: Path, policy: str) -> list[str]:
    problems = []
    shell = eval_root / "XPolicyLab" / "policy" / policy
    for name in ("setup_eval_policy_server.sh", "setup_eval_env_client.sh", "deploy.yml", "deploy.py", "model.py"):
        if not (shell / name).is_file():
            problems.append(f"{shell / name} missing")
    if not (eval_root / "scripts" / "eval_policy.sh").is_file():
        problems.append(f"{eval_root}/scripts/eval_policy.sh missing")
    return problems


def manifest_path(eval_root: Path, task: str, seed: int, run_id: str, policy: str, info: str) -> Path:
    return (eval_root / "eval_result" / BENCH / task / policy / ENV_CFG / f"{seed}_{info}" / f"_resume_{run_id}.json")


def write_manifest(eval_root: Path, cell: Cell, *, run_id: str, save_dir: Path, policy: str = POLICY,
                   info: str | None = None) -> Path:
    """The resume manifest that has the client evaluate ``cell.layout`` and no other layout of its seed."""
    info = info or additional_info()
    count = layout_count(eval_root, cell.task, cell.seed)
    if not 0 <= cell.layout < count:
        raise ValueError(f"layout {cell.layout} of {cell.task}: seed {cell.seed} holds {count} layouts")
    path = manifest_path(eval_root, cell.task, cell.seed, run_id, policy, info)
    payload = {
        "run_id": run_id, "save_dir": str(save_dir), "task_name": cell.task, "policy_name": policy,
        "config_name": ENV_CFG, "eval_seed": cell.seed, "additional_info": info,
        "success_nums": 0, "fail_nums": 0, "unstable_nums": 0, "total_score": 0.0,
        "completed_layout_ids": [],
        # Every other layout of the seed is declined, as XPolicyLab's layout selection records it.
        "abandoned_layout_ids": [i for i in range(count) if i != cell.layout],
        "details": {}, "restart_count": 0,
    }
    book.write_json(path, payload)
    return path


def official_result(save_dir: Path, layout: int | None = None) -> dict[str, Any] | None:
    """The client's verdict of the cell's episode: ``layout_id``, ``success``, ``score``."""
    data = book.read_json(save_dir / "_result.json")
    if not isinstance(data, dict):
        return None
    for entry in (data.get("details") or {}).values():
        if isinstance(entry, dict) and "layout_id" in entry and (layout is None or int(entry["layout_id"]) == layout):
            return entry
    return None


# -- the record ----------------------------------------------------------------------------------------------------

def record_dirs(cell_dir: Path) -> list[Path]:
    """``record``, ``record_2``, ... (the base numbers the episodes of a client restart), in order."""
    found = []
    for path in cell_dir.glob(f"{RECORD}*"):
        suffix = path.name[len(RECORD):]
        if path.is_dir() and (suffix == "" or (suffix.startswith("_") and suffix[1:].isdigit())):
            found.append((1 if suffix == "" else int(suffix[1:]), path))
    return [path for _, path in sorted(found)]


def record_complete(data: dict[str, Any]) -> bool:
    """The base has finished episode.json: ``status`` final (or, without a status, an end recorded)."""
    if "status" in data:
        return data.get("status") == "final"
    return any(data.get(key) for key in ("end", "ended", "ended_by", "ended_at"))


def record_state(cell_dir: Path) -> dict[str, Any]:
    """Of the latest record folder: is there an episode.json, is it complete; how many record folders."""
    folders = [path for path in record_dirs(cell_dir) if (path / "episode.json").is_file()]
    data = book.read_json(folders[-1] / "episode.json") if folders else None
    present = isinstance(data, dict)
    return {"present": present, "complete": present and record_complete(data), "episodes": len(folders)}


def episode_began(cell_dir: Path, save_dir: Path) -> bool:
    """Did an episode start: the base's record, the client's streaming videos or its verdict."""
    if record_state(cell_dir)["present"] or (save_dir / "_result.json").is_file():
        return True
    stream = save_dir / "_stream"
    return stream.is_dir() and any(stream.iterdir())


def settle_records(cell_dir: Path) -> Path:
    """Leave the episode the verdict is about (the latest record folder) as ``record/``, earlier ones in
    ``attempts/``; ``record/`` is created when the episode left no record."""
    folders = [path for path in record_dirs(cell_dir) if (path / "episode.json").is_file()]
    final = cell_dir / RECORD
    if len(folders) > 1 or (folders and folders[-1] != final):
        attempts = cell_dir / "attempts"
        attempts.mkdir(exist_ok=True)
        for index, path in enumerate(folders[:-1], start=1):
            path.rename(attempts / f"{RECORD}_{index}")
        if final.exists():  # a record folder without episode.json
            final.rename(attempts / f"{RECORD}_empty")
        folders[-1].rename(final)
    final.mkdir(exist_ok=True)
    return final


def write_outcome(cell_dir: Path, outcome: dict[str, Any]) -> None:
    book.write_json(cell_dir / RECORD / "outcome.json", outcome)


def read_outcome(cell_dir: Path) -> dict[str, Any] | None:
    """The cell's outcome; a verdict of an episode that ended in an infrastructure failure (the planner's model
    turns failed, its account or network was lost, the base died) reads as no verdict
    (:func:`worldrua.lab.validity.effective_outcome`), whoever wrote it."""
    data = book.read_json(cell_dir / RECORD / "outcome.json")
    return effective_outcome(data, cell_dir / RECORD) if isinstance(data, dict) else None


def is_done(outcome: dict[str, Any] | None) -> bool:
    """A verdict (or RoboDojo's refusal of the layout): the cell needs no further run."""
    return bool(outcome) and (bool(outcome.get("evaluated")) or bool(outcome.get("unstable")))


# -- the layouts RoboDojo refuses ------------------------------------------------------------------------------

def rejected_path(root: Path, seed: int) -> Path:
    return root / "layouts" / f"{seed}_rejected.json"


def record_rejection(root: Path, cell: Cell) -> None:
    path = rejected_path(root, cell.seed)
    keys = set(book.read_json(path) or [])
    keys.add(cell.key)
    book.write_json(path, sorted(keys))


def is_rejected(root: Path, cell: Cell) -> bool:
    return cell.key in set(book.read_json(rejected_path(root, cell.seed)) or [])


# -- processes -----------------------------------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_listening(port: int, proc: subprocess.Popen, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(1.0)
    return False


def kill_group(proc: subprocess.Popen | None, sig: int = signal.SIGTERM, wait_s: float = 30.0) -> None:
    """Stop the process group this runner started (``start_new_session``): ``sig``, then SIGKILL to what is left.

    The group outlives its leader: a hung Kit ignores SIGTERM while the shell scripts above it exit.
    """
    if proc is None:
        return
    group = proc.pid
    try:
        os.killpg(group, sig)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            os.killpg(group, 0)
        except (ProcessLookupError, PermissionError):
            break
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
    else:
        try:
            os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def watch_client(client: subprocess.Popen, log_path: Path, began: Any, timeout_s: float, problems: list[str],
                 poll_s: float = 10.0) -> int:
    """Wait for the client to exit; stop it when it cannot go on (time out, Kit renderer failed at start)."""
    deadline = time.monotonic() + float(timeout_s)
    while True:
        try:
            return client.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() > deadline:
            problems.append(f"client exceeded {timeout_s / 3600:g} h")
            kill_group(client, wait_s=20.0)
            return 124
        if not began() and log_path.is_file():
            text = log_path.read_text(errors="ignore")
            if any(mark in text for mark in RENDERER_FAILED):
                problems.append("infra: Kit failed to create its RTX renderer at start")
                kill_group(client, wait_s=20.0)
                return 125


def episode_groups(cell_dir: Path, proc_root: Path = Path("/proc")) -> set[int]:
    """Process groups of this episode that outlive the policy server's group: processes whose command line
    names a folder of this cell after ``--episode-dir`` (the base starts its planner so, in a session of its
    own). The cell's folder is a random id, so nothing else matches; this runner's own group never does."""
    prefix = str(cell_dir) + os.sep
    groups = set()
    for entry in proc_root.iterdir() if proc_root.is_dir() else []:
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [word.decode(errors="ignore") for word in argv]
        hit = any(word == "--episode-dir" and (nxt + os.sep).startswith(prefix) for word, nxt in zip(words, words[1:]))
        if hit:
            try:
                groups.add(os.getpgid(int(entry.name)))
            except (ProcessLookupError, PermissionError):
                continue
    groups.discard(os.getpgid(0))
    return groups


def stop_groups(groups: set[int], wait_s: float = 20.0) -> None:
    """SIGTERM each group, then SIGKILL what is left after ``wait_s``."""
    for group in groups:
        try:
            os.killpg(group, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + wait_s
    alive = set(groups)
    while alive and time.monotonic() < deadline:
        for group in list(alive):
            try:
                os.killpg(group, 0)
            except (ProcessLookupError, PermissionError):
                alive.discard(group)
        time.sleep(0.5)
    for group in alive:
        try:
            os.killpg(group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def host_env(env: dict[str, str]) -> dict[str, str]:
    """m1's simulator libraries: nv580gl first in LD_LIBRARY_PATH, NVIDIA's EGL vendor file (when present)."""
    env = dict(env)
    if Path(NV580GL).is_dir():
        parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and p not in (NV580GL, CUDA_LIB)]
        env["LD_LIBRARY_PATH"] = ":".join([NV580GL, CUDA_LIB, *parts])
        if Path(EGL_VENDOR).is_file():
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = EGL_VENDOR
    return env


def episode_env(base: dict[str, str], *, run_id: str, cell: Cell, cell_dir: Path, label: str, folder: str,
                role: str, commit: str | None, codex_home: str | None,
                extra: dict[str, str] | None = None, apply_host_env: bool = True) -> dict[str, str]:
    env = dict(base)
    env.pop("EVAL_ENV_TYPE", None)
    for name in [k for k in env if k.startswith("WORLDRUA_")]:
        env.pop(name)
    no_proxy = ",".join(dict.fromkeys(["127.0.0.1", "localhost", *filter(None, env.get("NO_PROXY", "").split(","))]))
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": no_proxy, "no_proxy": no_proxy, "OMNI_KIT_ACCEPT_EULA": "YES",
        "ROBODOJO_RUN_ID": run_id, "EVAL_NUM": "1",
        "WORLDRUA_EPISODE_DIR": str(cell_dir / RECORD), "WORLDRUA_EPISODE_ID": f"{label}/{folder}",
        "WORLDRUA_CELL": cell.line, "WORLDRUA_LAYOUT": str(cell.layout), "WORLDRUA_ROLE": role,
    })
    if commit:
        env["WORLDRUA_COMMIT"] = commit
    if codex_home:
        env["CODEX_HOME"] = env["WORLDRUA_CODEX_HOME"] = codex_home
    env.update(extra or {})
    return host_env(env) if apply_host_env else env


# -- one cell --------------------------------------------------------------------------------------------------

def run_cell(args: argparse.Namespace) -> int:
    root, eval_root = Path(args.root).resolve(), Path(args.eval_root).resolve()
    label = book.check_label(args.label)
    if not getattr(args, "allow_judge_gpu", False) and str(args.gpu).strip() in REFUSED_GPUS:
        log(f"refused: GPU {args.gpu} is the shared judge's")
        return EXIT_REFUSED
    try:
        cell = guard([Cell(args.task, args.seed, args.layout)], mode=args.mode, role=args.role)[0]
    except (GuardError, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    problems_root = check_eval_root(eval_root, args.policy)
    if problems_root:
        log(f"refused: evaluation root {eval_root}: {'; '.join(problems_root)}")
        return EXIT_REFUSED
    if is_rejected(root, cell):
        log(f"{cell.key}: RoboDojo refused this layout before")
        return EXIT_UNSTABLE
    folder = book.claim(root, label, cell)
    cell_dir = book.runs_dir(root, label) / folder
    done = read_outcome(cell_dir)
    if is_done(done) and not args.force:
        log(f"{cell.key} ({folder}): done already")
        return EXIT_UNSTABLE if done.get("unstable") and not done.get("evaluated") else EXIT_VERDICT
    if cell_dir.exists():  # an earlier attempt without a verdict: out of the way, outside runs/
        aside = root / "aside" / label / f"{folder}.{time.strftime('%m%d%H%M%S')}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cell_dir), str(aside))
    logs = cell_dir / "logs"
    logs.mkdir(parents=True)
    save_dir = cell_dir / "robodojo"
    manifest = root_manifest(eval_root)
    run_id = f"worldrua-{label}-{folder}-{os.getpid()}-{int(time.time())}"
    started, started_iso = time.time(), now_iso()
    problems: list[str] = []
    book.update(root, label, folder, run_id=run_id, started=started_iso)
    env = episode_env(dict(os.environ), run_id=run_id, cell=cell, cell_dir=cell_dir, label=label, folder=folder,
                      role=args.role, commit=manifest.get("commit"), codex_home=args.codex_home,
                      extra=dict(args.env or []), apply_host_env=not args.no_host_env)
    shell = eval_root / "XPolicyLab" / "policy" / args.policy
    info = additional_info(args.ckpt, ACTION_TYPE)
    try:
        resume = write_manifest(eval_root, cell, run_id=run_id, save_dir=save_dir, policy=args.policy, info=info)
    except ValueError as error:
        log(f"refused: {error}")
        shutil.rmtree(cell_dir, ignore_errors=True)
        return EXIT_REFUSED
    port = free_port()
    server_log = open(logs / "policy_server.log", "ab")  # noqa: SIM115
    server = subprocess.Popen(  # noqa: S603 - the policy shell's own script
        ["bash", str(shell / "setup_eval_policy_server.sh"), BENCH, cell.task, args.ckpt, ENV_CFG, ACTION_TYPE,
         str(cell.seed), str(args.gpu), args.policy_env, str(port), "127.0.0.1"],
        cwd=str(shell), env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
    client = None
    code = 1
    attempts = 0
    began = lambda: episode_began(cell_dir, save_dir)  # noqa: E731
    try:
        if not wait_listening(port, server, args.server_wait_s):
            problems.append("infra: policy server did not start")
            raise RuntimeError
        log(f"{folder}: policy server on {port}; client on GPU {args.gpu}")
        base_run_id = run_id
        for attempt in range(1, max(1, args.client_attempts) + 1):
            attempts = attempt
            # A client whose Kit or CUDA fails while it starts (several simulators starting on one GPU) is
            # started again: same policy server, a fresh run id and manifest, its own log.
            if attempt > 1:
                resume.unlink(missing_ok=True)
                run_id = f"{base_run_id}-a{attempt}"
                resume = write_manifest(eval_root, cell, run_id=run_id, save_dir=save_dir, policy=args.policy,
                                        info=info)
            client_log_path = logs / ("client.log" if attempt == 1 else f"client_a{attempt}.log")
            with open(client_log_path, "ab") as client_log:
                client = subprocess.Popen(  # noqa: S603 - the shell's script, RoboDojo's client behind it
                    ["bash", str(shell / "setup_eval_env_client.sh"), BENCH, cell.task, args.ckpt, ENV_CFG,
                     ACTION_TYPE, str(cell.seed), str(args.gpu), args.eval_env, info, str(port), "127.0.0.1"],
                    cwd=str(shell), env={**env, "ROBODOJO_RUN_ID": run_id}, stdout=client_log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )  # fmt: skip
            code = watch_client(client, client_log_path, began, args.timeout_h * 3600, problems)
            kill_group(client)
            refused = bool(UNSTABLE.search(client_log_path.read_text(errors="ignore")))
            if began() or refused or attempt == args.client_attempts:
                break
            problems.append(f"client attempt {attempt} ended before the episode began (exit {code}); started again")
            log(problems[-1])
        # The base finishes its record after the verdict; give it the time (if an episode began).
        deadline = time.monotonic() + args.wrap_up_s
        while record_state(cell_dir)["present"] and not record_state(cell_dir)["complete"]:
            if server.poll() is not None or time.monotonic() > deadline:
                break
            time.sleep(2.0)
    except RuntimeError:
        pass
    finally:
        kill_group(client)
        kill_group(server)
        server_log.close()
        resume.unlink(missing_ok=True)
        strays = episode_groups(cell_dir)
        if strays:  # the planner of a server that was stopped before it could stop its planner
            problems.append(f"stopped {len(strays)} process group(s) the episode left running")
            stop_groups(strays)
    official = official_result(save_dir, cell.layout)
    client_logs = sorted(logs.glob("client*.log"), key=lambda p: p.stat().st_mtime)
    client_text = "\n".join(p.read_text(errors="ignore") for p in client_logs)
    unstable = official is None and bool(UNSTABLE.search(client_text))
    state = record_state(cell_dir)
    record = settle_records(cell_dir)
    if official is None and not unstable:
        problems.append(f"infra: no official verdict (client exit {code})")
    if official is not None and not state["present"]:
        problems.append("the base wrote no episode.json")
    end_mode, end_reason = episode_end(record)
    failure = planner_failure(record) if official is not None else None
    if failure is not None:
        problems.append(f"infra: the episode ended in a planner or base failure, its official verdict is set aside "
                        f"({failure[:160]})")
    if state["episodes"] > 1:
        problems.append(f"the client restarted the episode: {state['episodes'] - 1} earlier record(s) in attempts/")
    outcome = {
        "schema": "worldrua.outcome/1",
        "cell": cell.as_dict(), "label": label, "folder": folder,
        "evaluated": official is not None,
        "success": None if official is None else bool(official.get("success")),
        "score": None if official is None else float(official.get("score") or 0.0),
        "official": official, "unstable": unstable,
        "role": args.role, "mode": args.mode,
        "policy": args.policy, "eval_root": str(eval_root), "commit": manifest.get("commit"),
        "codex_home": Path(args.codex_home).name if args.codex_home else None,
        "gpu": str(args.gpu), "run_id": run_id, "client_exit": code, "client_attempts": attempts,
        "client_restarts": len(CLIENT_RESTART.findall(client_text)),
        "record": {"present": state["present"], "complete": state["complete"], "episodes": state["episodes"]},
        "end": end_mode, "end_reason": end_reason,
        "started": started_iso, "finished": now_iso(), "elapsed_s": round(time.time() - started, 1),
        "problems": problems,
    }
    if failure is not None:
        outcome = discard(outcome, failure)
    write_outcome(cell_dir, outcome)
    summary = {k: outcome[k] for k in ("evaluated", "success", "score", "unstable", "elapsed_s")}
    book.update(root, label, folder, finished=outcome["finished"], summary=summary)
    if unstable:
        log(f"{cell.key} ({folder}): RoboDojo refused the layout (unstable scene)")
        record_rejection(root, cell)
        return EXIT_UNSTABLE
    if failure is not None:
        verdict = f"no verdict (infrastructure ending: {failure[:120]})"
    else:
        verdict = "no verdict" if official is None else ("success" if outcome["success"] else "fail")
    log(f"CELL {cell.key} ({folder}) {verdict} score {outcome['score']} ({outcome['elapsed_s']:.0f} s)")
    return EXIT_VERDICT if outcome["evaluated"] else EXIT_NO_VERDICT


#: What the runner sets for each cell itself; ``--env`` and a dispatcher's ``env`` may not give them.
RUNNER_VARIABLES = ("WORLDRUA_EPISODE_DIR", "WORLDRUA_EPISODE_ID", "WORLDRUA_CELL", "WORLDRUA_LAYOUT", "WORLDRUA_ROLE",
                    "WORLDRUA_COMMIT", "WORLDRUA_CODEX_HOME", "CODEX_HOME")


def parse_env(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or key in RUNNER_VARIABLES:
            raise SystemExit(f"bad --env {item!r} (KEY=VALUE; the cell's variables are the runner's)")
        out.append((key, value))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Workspace: runs/, book/, layouts/ live here.")
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True, help="RoboDojo evaluation seed (layout set 0, 1 or 2).")
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--gpu", required=True, help="GPU of the simulator and of the policy server.")
    parser.add_argument("--eval-root", required=True, help="An evaluation root of worldrua.lab.install.")
    parser.add_argument("--policy", default=POLICY, help="Policy shell under XPolicyLab/policy/.")
    parser.add_argument("--policy-env", default=DEFAULT_POLICY_ENV, help="Interpreter (venv) of the policy server.")
    parser.add_argument("--eval-env", default=None, help="Interpreter (venv) of the client; default <eval-root>/.venv.")
    parser.add_argument("--ckpt", default=CKPT, help="ckpt_name of the official result path.")
    parser.add_argument("--codex-home", default=None)
    parser.add_argument("--role", choices=ROLES, default="practice")
    parser.add_argument("--mode", choices=MODES, default="dev",
                        help="confirmation: only the confirmation cells (third held-out list) run, nothing else.")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the episode's processes.")
    parser.add_argument("--timeout-h", type=float, default=2.5)
    parser.add_argument("--wrap-up-s", type=float, default=120.0)
    parser.add_argument("--server-wait-s", type=float, default=600.0)
    parser.add_argument("--client-attempts", type=int, default=3,
                        help="Starts of the client when it fails before the episode begins (Kit/CUDA start-up).")
    parser.add_argument("--no-host-env", action="store_true", help="Do not add m1's nv580gl/EGL settings.")
    parser.add_argument("--allow-judge-gpu", action="store_true", help="Allow GPU 7 when no local judge runs on it.")
    parser.add_argument("--force", action="store_true", help="Run again although the cell has a verdict.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.env = parse_env(args.env)
    if args.eval_env is None:
        args.eval_env = str(Path(args.eval_root) / ".venv")
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
