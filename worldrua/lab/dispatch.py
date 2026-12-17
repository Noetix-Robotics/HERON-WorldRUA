"""Run many cells over GPUs and codex homes, each through ``worldrua.lab.episode``.

    python -m worldrua.lab.dispatch --config D.json [--dry-run] [--max-launches N]

``D.json`` (see :class:`Config` for every key)::

    {"root": "/root/ext/worldrua_runs/.../practice_r1",       # runs/, book/, dispatch/, results.jsonl
     "eval_root": "/root/ext/worldrua_runs/roots/<name>", "lab_tree": "/root/ext/worldrua_runs/frozen/<name>",
     "policy": "WorldRUA", "policy_env": "...", "python": "...", "mode": "dev",
     "cells": "cells.txt" or [["task", seed, layout], ...],
     "labels": {"r1": {"role": "practice"}},
     "hosts": {"m1": {"gpus": [3, 4], "per_gpu": 3, "homes": {"/mnt/sqh/.codex_homes/a": 4}},
               "s2": {"ssh": {"host": "root@<address>", "port": 22}, "gpus": [0, 1, 2, 3], "per_gpu": 3,
                      "gpu_caps": {"3": 2}, "homes": {"/mnt/sqh/.codex_homes/b": 5}, "env": {...}}}}

A host with ``ssh`` is remote: it has this machine's paths (frozen trees, evaluation root, policy env, held-out
lists under the same names; /mnt/sqh shared). Its episodes run through ``worldrua.lab.remote``: the job's
book entry goes there, the runner runs there detached, and the cell folder comes
back here before the job ends, so every later step reads it here. At most one host is local.

Jobs are the cells times the labels, interleaved cell by cell. Safeguards (from the leaderboard dispatcher,
/root/ext/lb_runs/dispatch_lbx.py):

* slots per GPU, at most 3 simulators per GPU, GPU 7 refused (the shared judge), a GPU with less than
  ``min_free_gpu_mb`` free memory is given no start, one start every ``stagger_s`` seconds;
* a cap of concurrent episodes per codex home; a home whose usage probe reads >= 97 % gets no more starts;
* the model pre-flight: a home whose account does not offer the planner's model (``model``, else WORLDRUA_MODEL,
  else the evaluation root's deploy.yml; ``python -m worldrua.lab.models`` = ``codex debug models`` on the host
  that owns the home, through the codex program the planner starts (WORLDRUA_CODEX_BIN, else the deploy.yml
  ``codex_bin``), no model call) gets no starts until a later pre-flight finds the model again; it runs at
  start, every 15 minutes with the usage probe, and at once for a home after an attempt on it ended in a planner
  failure; with no home left that can start, new starts stop (``model_check`` false turns it off);
* a codex home is used by one host only: in one configuration a home belongs to one host, and a lease in
  ``lease_dir`` (one file per account, ``<home basename>``) refuses a home another live dispatcher holds for
  another host;
* the inode floor: no start while min(free inodes of the root's volume, /, /mnt/sqh) < ``min_free_inodes``;
* every cell passes the guards before anything starts (held-out lists unless ``mode`` is confirmation, the
  Open tasks only for labels whose role is evaluation);
* an attempt that ends without a verdict (infrastructure) is run again at the end of the queue, up to
  ``max_attempts``; an unstable layout or a refusal is not. An episode that ended in a planner or base failure
  (its model turns failed, its account or network was lost, the base died: :mod:`worldrua.lab.validity`) has no
  verdict even when RoboDojo scored it, whichever runner wrote its outcome; ``results.jsonl`` rows carry the
  episode's ``end_reason`` and, for those, ``no_verdict``;
* ``R/STOP`` stops new starts (running episodes finish); ``R/results.jsonl`` gets one row per finished
  attempt; ``R/status.json`` is rewritten every minute; running the command again resumes: cells with a
  verdict are skipped, and episodes an earlier call started that still run are adopted (they hold their slot).

Each episode runs detached through ``R/dispatch/<label>/<folder>.a<k>.{sh,json,pid,log,exit}``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from worldrua.lab import book
from worldrua.lab.cells import MODES, ROLES, Cell, CellError, GuardError, HeldOutGuard, guard, read_cells
from worldrua.lab.episode import DEFAULT_POLICY_ENV, POLICY, RUNNER_VARIABLES, is_done, read_outcome
from worldrua.lab.models import parse_line, planner_codex_bin, planner_model
from worldrua.lab.remote import ssh_command
from worldrua.lab.report import episode_row

PYTHON = "/mnt/sqh/workspace/robo/RSI/envs/rpent/bin/python"
RUNS = Path("/root/ext/worldrua_runs")
LEASE_DIR = RUNS / "leases"
REFUSED_GPUS = frozenset({7})
MAX_PER_GPU = 3
#: Every episode's shell on m1: the proxy the planner reaches its service through, localhost direct.
HOST_ENV = {
    "https_proxy": "http://127.0.0.1:7890", "http_proxy": "http://127.0.0.1:7890",
    "HTTPS_PROXY": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890",
    "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
    "PYTHONDONTWRITEBYTECODE": "1",
}
PRELUDE = ("source /mnt/sqh/.cache/env.sh 2>/dev/null", "export PATH=/root/.nvm/versions/node/v24.19.0/bin:$PATH")
USAGE_LIMIT = 97


def now() -> str:
    return time.strftime("%m-%d %H:%M:%S")


class ConfigError(ValueError):
    pass


HOST_KEYS = frozenset({"gpus", "per_gpu", "gpu_caps", "homes", "env", "ssh", "note"})
#: How long a remote host's GPU reading is reused.
REMOTE_GPU_PROBE_S = 30.0


@dataclass
class Host:
    name: str
    gpus: list[int]
    per_gpu: int
    homes: dict[str, int]
    env: dict[str, str]
    #: The ssh command (target last) of a remote host; ``None`` for this machine.
    ssh: list[str] | None = None
    #: Per-GPU caps below ``per_gpu`` (a GPU that also holds a judge).
    gpu_caps: dict[int, int] = field(default_factory=dict)

    def cap(self, gpu: int) -> int:
        return self.gpu_caps.get(gpu, self.per_gpu)


@dataclass
class Label:
    name: str
    role: str
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    root: Path
    eval_root: str
    lab_tree: str
    cells: list[Cell]
    labels: dict[str, Label]
    hosts: dict[str, Host]
    policy: str = POLICY
    policy_env: str = DEFAULT_POLICY_ENV
    python: str = PYTHON
    mode: str = "dev"
    codex: bool = True
    env: dict[str, str] = field(default_factory=dict)
    timeout_h: float = 2.5
    stagger_s: float = 15.0
    poll_s: float = 10.0
    min_free_inodes: int = 12000
    min_free_gpu_mb: int = 14000
    max_attempts: int = 2
    lease_dir: Path = LEASE_DIR
    usage_probe: list[str] | None = None
    runner_args: list[str] = field(default_factory=list)
    #: The planner's model, checked per codex home before starts (default: the evaluation root's deploy.yml model,
    #: or WORLDRUA_MODEL in ``env`` / a label's ``env``); ``model_check`` false turns the pre-flight off.
    model: str | None = None
    model_check: bool = True

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, base=path.parent)

    @classmethod
    def from_dict(cls, data: dict[str, Any], base: Path | None = None) -> "Config":
        known = {"root", "eval_root", "lab_tree", "tree", "cells", "labels", "hosts", "policy", "policy_env", "python",
                 "mode", "codex", "env", "timeout_h", "stagger_s", "poll_s", "min_free_inodes", "min_free_gpu_mb",
                 "max_attempts", "lease_dir", "usage_probe", "runner_args", "model", "model_check", "note"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"unknown configuration keys: {', '.join(unknown)}")
        cells = data.get("cells")
        if isinstance(cells, str):
            cells_path = Path(cells) if Path(cells).is_absolute() or base is None else base / cells
            cells = read_cells(cells_path)
        elif isinstance(cells, list):
            cells = [Cell.of(item) for item in cells]
        else:
            raise ConfigError("cells: a cell file or a list of [task, seed, layout]")
        labels = {}
        for name, spec in (data.get("labels") or {}).items():
            book.check_label(name)
            spec = spec or {}
            role = spec.get("role", "practice")
            if role not in ROLES:
                raise ConfigError(f"label {name}: role {role!r} (one of {', '.join(ROLES)})")
            labels[name] = Label(name, role, dict(spec.get("env") or {}))
        if not labels:
            raise ConfigError("labels: at least one")
        runner_args = [str(a) for a in data.get("runner_args") or []]
        allow_judge_gpu = "--allow-judge-gpu" in runner_args
        hosts = {}
        owner: dict[str, str] = {}
        for name, spec in (data.get("hosts") or {}).items():
            unknown_host = sorted(set(spec or {}) - HOST_KEYS)
            if unknown_host:
                raise ConfigError(f"host {name}: unknown keys {', '.join(unknown_host)}")
            gpus = [int(g) for g in spec.get("gpus") or []]
            per_gpu = int(spec.get("per_gpu", 2))
            if not gpus:
                raise ConfigError(f"host {name}: no GPUs")
            refused = sorted(set(gpus) & REFUSED_GPUS)
            if refused and not allow_judge_gpu:
                raise ConfigError(f"host {name}: GPU {refused[0]} is refused (the shared judge)")
            if not 1 <= per_gpu <= MAX_PER_GPU:
                raise ConfigError(f"host {name}: per_gpu {per_gpu} (1 to {MAX_PER_GPU} simulators per GPU)")
            homes = {}
            for home, cap in (spec.get("homes") or {}).items():
                account = Path(home).name
                if account in owner:
                    raise ConfigError(f"codex home {account} is given to two hosts ({owner[account]} and {name}): "
                                      "a codex home is used by one host only")
                owner[account] = name
                if int(cap) < 1:
                    raise ConfigError(f"host {name}: cap of {home} must be >= 1")
                homes[str(home)] = int(cap)
            try:
                ssh = ssh_command(spec["ssh"]) if spec.get("ssh") else None
            except ValueError as error:
                raise ConfigError(f"host {name}: {error}") from None
            caps = {int(gpu): int(cap) for gpu, cap in (spec.get("gpu_caps") or {}).items()}
            bad_caps = sorted(gpu for gpu, cap in caps.items() if gpu not in gpus or not 1 <= cap <= per_gpu)
            if bad_caps:
                raise ConfigError(f"host {name}: gpu_caps for GPU {bad_caps[0]} (a listed GPU, 1 to per_gpu)")
            hosts[name] = Host(name, gpus, per_gpu, homes, {**HOST_ENV, **(spec.get("env") or {})}, ssh, caps)
        if not hosts:
            raise ConfigError("hosts: at least one")
        if sum(1 for host in hosts.values() if host.ssh is None) > 1:
            raise ConfigError("hosts: at most one is this machine (the others need ssh)")
        codex = bool(data.get("codex", True))
        if codex and not any(host.homes for host in hosts.values()):
            raise ConfigError("codex episodes need at least one codex home (or \"codex\": false for a stub policy)")
        mode = data.get("mode", "dev")
        if mode not in MODES:
            raise ConfigError(f"mode {mode!r} (one of {', '.join(MODES)})")
        lab_tree = data.get("lab_tree") or data.get("tree")
        if not lab_tree or not data.get("eval_root") or not data.get("root"):
            raise ConfigError("root, eval_root and lab_tree are required")
        max_attempts = int(data.get("max_attempts", 2))
        if max_attempts < 1:
            raise ConfigError("max_attempts >= 1")
        for where, env in ([("env", data.get("env") or {})] + [(f"label {name}: env", label.env) for name, label in labels.items()]
                           + [(f"host {name}: env", spec.get("env") or {}) for name, spec in (data.get("hosts") or {}).items()]):
            owned = sorted(set(env) & set(RUNNER_VARIABLES))
            if owned:
                raise ConfigError(f"{where}: {', '.join(owned)} is set by the runner for each cell "
                                  "(codex homes are given under hosts)")
        return cls(
            root=Path(data["root"]), eval_root=str(data["eval_root"]), lab_tree=str(lab_tree), cells=cells,
            labels=labels, hosts=hosts, policy=data.get("policy", POLICY),
            policy_env=data.get("policy_env", DEFAULT_POLICY_ENV), python=data.get("python", PYTHON), mode=mode,
            codex=codex, env=dict(data.get("env") or {}), timeout_h=float(data.get("timeout_h", 2.5)),
            stagger_s=float(data.get("stagger_s", 15.0)), poll_s=float(data.get("poll_s", 10.0)),
            min_free_inodes=int(data.get("min_free_inodes", 12000)),
            min_free_gpu_mb=int(data.get("min_free_gpu_mb", 14000)), max_attempts=max_attempts,
            lease_dir=Path(data.get("lease_dir") or LEASE_DIR), usage_probe=data.get("usage_probe"),
            runner_args=[str(a) for a in data.get("runner_args") or []],
            model=str(data["model"]) if data.get("model") else None, model_check=bool(data.get("model_check", True)),
        )

    def check_cells(self, heldout: HeldOutGuard | None = None) -> None:
        """Every label's cells through the guards, before anything starts."""
        heldout = heldout or HeldOutGuard()
        for label in self.labels.values():
            guard(self.cells, mode=self.mode, role=label.role, heldout=heldout)


# -- codex home leases ---------------------------------------------------------------------------------------------

def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Leases:
    """One lease file per codex account: which host's dispatchers use it. A home is used by one host only."""

    def __init__(self, folder: Path, host: str, root: Path, alive: Callable[[int], bool] = pid_alive,
                 this_host: str | None = None) -> None:
        self.folder, self.host, self.root, self.alive = Path(folder), host, str(root), alive
        self.machine = this_host or socket.gethostname()
        self.held: list[str] = []

    def _path(self, account: str) -> Path:
        return self.folder / f"{account}.json"

    def _live(self, holder: dict[str, Any]) -> bool:
        if holder.get("machine") != self.machine:
            return True  # a dispatcher elsewhere: kept until its owner removes it
        return self.alive(int(holder.get("pid", -1)))

    def acquire(self, homes: list[str]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / ".lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                plans = {}
                for home in homes:
                    account = Path(home).name
                    data = book.read_json(self._path(account)) or {}
                    holders = [h for h in data.get("holders") or [] if self._live(h)]
                    other = [h for h in holders if h.get("host") != self.host]
                    if other:
                        raise ConfigError(f"codex home {account} is in use on host {other[0].get('host')} "
                                          f"(dispatcher {other[0].get('root')}, pid {other[0].get('pid')}): "
                                          "a codex home is used by one host only")
                    plans[account] = (home, holders)
                for account, (home, holders) in plans.items():
                    holders.append({"host": self.host, "machine": self.machine, "pid": os.getpid(),
                                    "root": self.root, "since": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    book.write_json(self._path(account), {"account": account, "home": home, "holders": holders})
                    self.held.append(account)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def release(self) -> None:
        if not self.held:
            return
        with open(self.folder / ".lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                for account in self.held:
                    data = book.read_json(self._path(account)) or {}
                    holders = [h for h in data.get("holders") or []
                               if not (h.get("pid") == os.getpid() and h.get("machine") == self.machine)
                               and self._live(h)]
                    book.write_json(self._path(account), {**data, "holders": holders})
                self.held = []
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


# -- probes --------------------------------------------------------------------------------------------------------

def free_inodes(paths: list[str]) -> int:
    """The smallest free-inode count among the volumes of ``paths`` (those that exist)."""
    counts = []
    for path in paths:
        try:
            counts.append(int(os.statvfs(path).f_favail))
        except OSError:
            continue
    return min(counts) if counts else 0


GPU_QUERY = ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]


def gpu_free_mb(_host: str, ssh: list[str] | None = None) -> dict[int, int]:
    """Free memory per GPU, here or (``ssh``) on a remote host; ``{}`` when it cannot be read (no start)."""
    command = [*ssh, " ".join(GPU_QUERY)] if ssh else GPU_QUERY
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
        return {int(a): int(b) for a, b in (line.split(",") for line in out.strip().splitlines())}
    except Exception:  # noqa: BLE001 - no probe: no start
        return {}


def launch_detached(script: Path) -> None:
    subprocess.Popen(["setsid", "nohup", "bash", str(script)], stdin=subprocess.DEVNULL,  # noqa: S603,S607
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


# -- the dispatcher ------------------------------------------------------------------------------------------------

@dataclass
class Job:
    label: str
    cell: Cell
    attempt: int = 0
    host: str | None = None
    gpu: int | None = None
    home: str | None = None
    folder: str | None = None
    base: str | None = None
    started: float = 0.0
    overdue_logged: bool = False
    #: Attempts this call made (``attempt`` numbers the attempt's files, counting earlier calls' attempts too).
    tries: int = 0

    @property
    def key(self) -> str:
        return f"{self.label}/{self.cell.line}"


class Dispatcher:
    def __init__(self, cfg: Config, *, launcher: Callable[[Path], None] = launch_detached,
                 gpu_probe: Callable[[str], dict[int, int]] | None = None,
                 inode_probe: Callable[[], int] | None = None, alive: Callable[[int], bool] = pid_alive,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 out: Callable[[str], None] | None = None, max_launches: int | None = None,
                 dry_run: bool = False, heldout: HeldOutGuard | None = None,
                 model_probe: Callable[[str, str, str], bool | None] | None = None) -> None:
        self.cfg, self.root, self.heldout = cfg, cfg.root, heldout
        self.launcher, self.alive, self.clock, self.sleep = launcher, alive, clock, sleep
        self.gpu_probe = gpu_probe or self.probe_gpus
        self._gpu_readings: dict[str, tuple[float, dict[int, int]]] = {}
        self.inode_probe = inode_probe or (lambda: free_inodes([str(self.root), "/", "/mnt/sqh"]))
        self.out = out or (lambda line: print(line, flush=True))
        self.max_launches, self.dry_run = max_launches, dry_run
        self.running: dict[str, Job] = {}
        self.disabled: set[str] = set()
        #: (host, home, model) -> offered? (None: could not be read); the model pre-flight, here or over ssh.
        self.model_probe = model_probe or self.probe_model
        #: {label: model} the pre-flight checks (empty without codex or with ``model_check`` off).
        self.models: dict[str, str] = {}
        #: {model: codex program} the pre-flight asks through (``None``: the one bundled with ``python``).
        self.programs: dict[str, str | None] = {}
        #: {(home, model): offered} from the latest readable pre-flight; a home with False gets no starts.
        self.model_ok: dict[tuple[str, str], bool] = {}
        #: Homes to probe again at once (an attempt on them ended in a planner failure).
        self.recheck: set[str] = set()
        self.launches = 0
        self.last_probe = -1e18
        self.last_status = -1e18
        self.given_up: list[str] = []
        #: {label: {cell key: folder}}: the book, read once (book.find scans every entry).
        self.folders: dict[str, dict[str, str]] = {}

    # -- logging and files --
    def log(self, message: str) -> None:
        line = f"[{now()}] {message}"
        self.out(line)
        if not self.dry_run:
            with open(self.root / "dispatch.log", "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def jobs(self) -> list[Job]:
        return [Job(label, cell) for cell in self.cfg.cells for label in self.cfg.labels]

    def folder_of(self, job: Job) -> str | None:
        if job.label not in self.folders:
            self.folders[job.label] = {str(e["cell"]): str(e["folder"]) for e in book.entries(self.root, job.label)
                                       if e.get("cell") and e.get("folder")}
        return self.folders[job.label].get(job.cell.key)

    def cell_dir(self, job: Job, folder: str | None = None) -> Path | None:
        folder = folder or self.folder_of(job)
        return None if folder is None else book.runs_dir(self.root, job.label) / folder

    def done(self, job: Job) -> bool:
        cell_dir = self.cell_dir(job)
        return cell_dir is not None and is_done(read_outcome(cell_dir))

    # -- resources --
    def probe_gpus(self, name: str) -> dict[int, int]:
        """Free GPU memory on a host: read each time here, at most every 30 s on a remote host (over ssh)."""
        host = self.cfg.hosts[name]
        if host.ssh is None:
            return gpu_free_mb(name)
        reading = self._gpu_readings.get(name)
        if reading is not None and self.clock() - reading[0] < REMOTE_GPU_PROBE_S:
            return reading[1]
        free = gpu_free_mb(name, host.ssh)
        self._gpu_readings[name] = (self.clock(), free)
        return free

    def label_models(self) -> dict[str, str]:
        """The model each label's planner uses: the label's WORLDRUA_MODEL, the run's, ``model``, else the
        evaluation root's deploy.yml; nothing when codex is off or the pre-flight is turned off."""
        if not self.cfg.codex or not self.cfg.model_check:
            return {}
        models = {}
        for name, label in self.cfg.labels.items():
            model = (label.env.get("WORLDRUA_MODEL") or self.cfg.env.get("WORLDRUA_MODEL") or self.cfg.model
                     or planner_model(self.cfg.eval_root, self.cfg.policy))
            if model:
                models[name] = str(model)
            else:
                self.log(f"model pre-flight: the model of label {name} is unknown (no deploy.yml model): not checked")
        return models

    def model_programs(self) -> dict[str, str | None]:
        """The codex program each checked model is asked through, which is the one the planner will start: the
        label's WORLDRUA_CODEX_BIN, the run's, else the evaluation root's deploy.yml ``codex_bin``. An account
        lists a newer model only to a newer codex, so asking through another program would report it missing."""
        programs: dict[str, str | None] = {}
        for name, model in self.models.items():
            env = {**self.cfg.env, **self.cfg.labels[name].env}
            program = planner_codex_bin(self.cfg.eval_root, self.cfg.policy, env)
            if model in programs and programs[model] != program:
                self.log(f"model pre-flight: labels name two codex programs for {model}; asking through "
                         f"{programs[model] or 'the bundled one'}")
                continue
            programs[model] = program
        return programs

    def probe_model(self, host_name: str, home: str, model: str) -> bool | None:
        """Does ``home``'s account offer ``model``: ``python -m worldrua.lab.models`` on the host that owns the home
        (``codex debug models`` through the planner's codex program; no model call)."""
        host = self.cfg.hosts[host_name]
        args = [self.cfg.python, "-m", "worldrua.lab.models", "--home", home, "--model", model]
        if self.programs.get(model):
            args += ["--codex-bin", str(self.programs[model])]
        try:
            if host.ssh is None:
                env = {**os.environ, **host.env, "PYTHONPATH": self.cfg.lab_tree, "PYTHONDONTWRITEBYTECODE": "1"}
                done = subprocess.run(args, capture_output=True, text=True, timeout=150, cwd=self.cfg.lab_tree, env=env)
            else:
                exports = " ".join(f"{key}={shlex.quote(value)}" for key, value in
                                   {**host.env, "PYTHONPATH": self.cfg.lab_tree}.items())
                remote = f"cd {shlex.quote(self.cfg.lab_tree)} && env {exports} {' '.join(map(shlex.quote, args))}"
                done = subprocess.run([*host.ssh, remote], capture_output=True, text=True, timeout=180)
        except Exception as error:  # noqa: BLE001 - unreadable: the home keeps its last state
            self.log(f"model pre-flight of {Path(home).name} failed: {error}")
            return None
        return parse_line(done.stdout)

    def check_models(self, homes: set[str] | None = None) -> None:
        """The model pre-flight (all homes, or ``homes``): a home whose account does not offer a label's model gets
        no starts for that label until a later pre-flight finds it again."""
        if not self.models:
            return
        for host in self.cfg.hosts.values():
            for home in host.homes:
                if (homes is not None and home not in homes) or home in self.disabled:
                    continue
                for model in sorted(set(self.models.values())):
                    offered = self.model_probe(host.name, home, model)
                    name = Path(home).name
                    if offered is None:
                        self.log(f"model pre-flight: could not read the models of {name}; it keeps its last state")
                        continue
                    before = self.model_ok.get((home, model))
                    self.model_ok[(home, model)] = offered
                    if not offered and before is not False:
                        self.log(f"{name} does not offer {model}: no starts on it")
                    elif offered and before is False:
                        self.log(f"{name} offers {model} again: starts on it resume")

    def home_usable(self, home: str, model: str | None) -> bool:
        return home not in self.disabled and (model is None or self.model_ok.get((home, model)) is not False)

    def any_home_usable(self, model: str | None) -> bool:
        return any(self.home_usable(home, model) for host in self.cfg.hosts.values() for home in host.homes)

    def probe_homes(self, homes: set[str] | None = None) -> None:
        """The model pre-flight, then the usage probe (all homes, or ``homes``)."""
        self.check_models(homes)
        if not self.cfg.usage_probe:
            return
        for host in self.cfg.hosts.values():
            for home in host.homes:
                if home in self.disabled or (homes is not None and home not in homes):
                    continue
                command = [part.format(python=self.cfg.python, home=home) for part in self.cfg.usage_probe]
                try:
                    text = subprocess.run(command, capture_output=True, text=True, timeout=120, cwd=self.cfg.lab_tree,
                                          env={**os.environ, "CODEX_HOME": home, "PYTHONPATH": self.cfg.lab_tree,
                                               "PYTHONDONTWRITEBYTECODE": "1"}).stdout
                except Exception as error:  # noqa: BLE001
                    self.log(f"usage probe of {Path(home).name} failed: {error}")
                    continue
                match = re.search(r"usage: (\d+)\s*%", text, re.IGNORECASE)
                if match and int(match.group(1)) >= USAGE_LIMIT:
                    self.disabled.add(home)
                    self.log(f"{Path(home).name} at {match.group(1)} %: no more starts on it")

    def pick_slot(self, model: str | None = None) -> tuple[str, int, str | None] | None:
        for host in self.cfg.hosts.values():
            load = {gpu: 0 for gpu in host.gpus}
            homes = {home: 0 for home in host.homes}
            for job in self.running.values():
                if job.host == host.name:
                    if job.gpu in load:
                        load[job.gpu] += 1
                    if job.home in homes:
                        homes[job.home] += 1
            free_mb = self.gpu_probe(host.name)
            gpus = [g for g in host.gpus if load[g] < host.cap(g) and free_mb.get(g, 0) >= self.cfg.min_free_gpu_mb]
            if not gpus:
                continue
            gpu = min(gpus, key=lambda g: (load[g], g))
            if not self.cfg.codex:
                return host.name, gpu, None
            free = [h for h, cap in host.homes.items() if self.home_usable(h, model) and homes[h] < cap]
            if free:
                return host.name, gpu, max(free, key=lambda h: (host.homes[h] - homes[h], h))
        return None

    # -- one episode --
    def script(self, job: Job, base: Path) -> str:
        """The job's script here: the runner itself, or for a remote host ``worldrua.lab.remote`` on its job file."""
        host = self.cfg.hosts[job.host]
        if host.ssh is None:
            return self.runner_script(job, base)
        lines = ["#!/bin/bash", f"# WorldRUA lab: label {job.label}, folder {job.folder}, attempt {job.attempt} "
                 f"on host {host.name} (worldrua.lab.remote; the cell is in the book)",
                 "export PYTHONDONTWRITEBYTECODE=1", f"echo $$ > {shlex.quote(str(base))}.pid",
                 f"cd {shlex.quote(self.cfg.lab_tree)} && PYTHONPATH={shlex.quote(self.cfg.lab_tree)} "
                 f"{shlex.join([self.cfg.python, '-m', 'worldrua.lab.remote', '--job', f'{base}.remote.json'])} "
                 f"> {shlex.quote(str(base))}.log 2>&1",
                 f"code=$?\necho $code > {shlex.quote(str(base))}.exit.tmp && "
                 f"mv {shlex.quote(str(base))}.exit.tmp {shlex.quote(str(base))}.exit"]  # fmt: skip
        return "\n".join(lines) + "\n"

    def remote_job(self, job: Job, base: Path) -> dict[str, Any]:
        """What ``worldrua.lab.remote`` needs for a job on a remote host (the paths are the same there)."""
        cfg, label = self.cfg, self.cfg.labels[job.label]
        host = cfg.hosts[job.host]
        entry = str(book.book_dir(self.root, job.label) / f"{job.folder}.json")
        push: list[dict[str, Any]] = [{"path": entry}]
        layouts = self.root / "layouts"
        push.append({"path": str(layouts)})
        return {"host": host.name, "ssh": host.ssh, "base": str(base), "script": self.runner_script(job, base, ".remote"),
                "cell_dir": str(book.runs_dir(self.root, job.label) / str(job.folder)),
                "aside": str(self.root / "aside" / job.label), "layouts": str(layouts), "push": push,
                "fetch": [entry], "wait_s": int((cfg.timeout_h + 0.75) * 3600), "poll_s": 30}

    def runner_script(self, job: Job, base: Path, suffix: str = "") -> str:
        """The runner's script; ``suffix`` ``.remote`` names its pid, log and exit files on a remote host."""
        cfg, label = self.cfg, self.cfg.labels[job.label]
        host = cfg.hosts[job.host]
        env = {**host.env, **cfg.env, **label.env}
        base = Path(f"{base}{suffix}")
        # The runner drops every WORLDRUA_* variable it inherits and keeps only its own and its --env arguments, so
        # the settings of the run and of the label go to it as arguments (before runner_args, which win).
        settings = [arg for key, value in env.items() if key.startswith("WORLDRUA_") for arg in ("--env", f"{key}={value}")]
        runner = [cfg.python, "-m", "worldrua.lab.episode", "--root", str(self.root), "--label", job.label,
                  "--task", job.cell.task, "--seed", str(job.cell.seed), "--layout", str(job.cell.layout),
                  "--gpu", str(job.gpu), "--eval-root", cfg.eval_root, "--policy", cfg.policy,
                  "--policy-env", cfg.policy_env, "--role", label.role, "--mode", cfg.mode,
                  "--timeout-h", f"{cfg.timeout_h:g}", *settings, *cfg.runner_args]
        if job.home:
            runner += ["--codex-home", job.home]
        lines = ["#!/bin/bash", f"# WorldRUA lab: label {job.label}, folder {job.folder}, attempt {job.attempt} "
                 f"(the cell is in the book)", *PRELUDE]
        lines += [f"export {key}={shlex.quote(str(value))}" for key, value in env.items()]
        lines.append(f"echo $$ > {shlex.quote(str(base))}.pid")
        lines.append(f"cd {shlex.quote(cfg.lab_tree)} && PYTHONPATH={shlex.quote(cfg.lab_tree)} "
                     f"{shlex.join(runner)} > {shlex.quote(str(base))}.log 2>&1")
        lines.append(f"code=$?\necho $code > {shlex.quote(str(base))}.exit.tmp && "
                     f"mv {shlex.quote(str(base))}.exit.tmp {shlex.quote(str(base))}.exit")
        return "\n".join(lines) + "\n"

    def launch(self, job: Job, host: str, gpu: int, home: str | None) -> None:
        job.attempt += 1
        job.tries += 1
        job.host, job.gpu, job.home = host, gpu, home
        job.folder = book.claim(self.root, job.label, job.cell)
        self.folders.setdefault(job.label, {})[job.cell.key] = job.folder
        # A cell run again by a later call (it had no verdict, or its verdict was set aside) gets the next free
        # attempt number: an earlier attempt's exit file must not be read as this one's.
        while Path(f"{self.root / 'dispatch' / job.label / f'{job.folder}.a{job.attempt}'}.json").exists():
            job.attempt += 1
        base = self.root / "dispatch" / job.label / f"{job.folder}.a{job.attempt}"
        base.parent.mkdir(parents=True, exist_ok=True)
        job.base, job.started = str(base), self.clock()
        if self.cfg.hosts[host].ssh is not None:
            book.write_json(Path(f"{base}.remote.json"), self.remote_job(job, base))
        Path(f"{base}.sh").write_text(self.script(job, base), encoding="utf-8")
        book.write_json(Path(f"{base}.json"), {"label": job.label, "cell": job.cell.line, "folder": job.folder,
                                               "attempt": job.attempt, "host": host, "gpu": gpu, "home": home,
                                               "started": job.started})
        self.launcher(Path(f"{base}.sh"))
        self.running[job.key] = job
        self.launches += 1
        where = f"host {host} " if self.cfg.hosts[host].ssh is not None else ""
        self.log(f"start {job.label} {job.folder} attempt {job.attempt} {where}gpu {gpu} home "
                 f"{Path(home).name if home else '-'}")

    def adopt(self) -> None:
        """Episodes an earlier call started that still run: they hold their slots and are reaped as ours."""
        for sidecar in sorted((self.root / "dispatch").glob("*/*.a*.json")):
            base = str(sidecar)[: -len(".json")]
            if Path(f"{base}.exit").exists():
                continue
            pid_text = Path(f"{base}.pid").read_text().strip() if Path(f"{base}.pid").exists() else ""
            if not pid_text.isdigit() or not self.alive(int(pid_text)):
                continue
            data = book.read_json(sidecar) or {}
            try:
                job = Job(str(data["label"]), Cell.of(data["cell"]), int(data["attempt"]), data.get("host"),
                          data.get("gpu"), data.get("home"), data.get("folder"), base, float(data["started"]))
            except (KeyError, TypeError, ValueError, CellError):
                continue
            if job.label in self.cfg.labels and job.key not in self.running:
                job.tries = 1  # the adopted attempt counts as this call's first
                self.running[job.key] = job
                self.log(f"adopted {job.label} {job.folder} attempt {job.attempt} (pid {pid_text}, gpu {job.gpu})")

    def reap(self, queue: list[Job]) -> None:
        for key, job in list(self.running.items()):
            exit_file = Path(f"{job.base}.exit")
            if exit_file.exists():
                code = exit_file.read_text().strip()
            else:
                pid_file = Path(f"{job.base}.pid")
                pid_text = pid_file.read_text().strip() if pid_file.exists() else ""
                if pid_text.isdigit() and not self.alive(int(pid_text)):
                    code = "vanished"  # killed before it wrote its exit file
                elif not pid_text and self.clock() - job.started > 600:
                    code = "never_started"
                else:
                    if self.clock() - job.started > (self.cfg.timeout_h + 0.5) * 3600 and not job.overdue_logged:
                        job.overdue_logged = True
                        self.log(f"{key} ({job.folder}) overdue and still running: left for a look")
                    continue
            del self.running[key]
            cell_dir = self.cell_dir(job, job.folder)
            outcome = read_outcome(cell_dir) if cell_dir else None
            row = {"time": now(), "label": job.label, **job.cell.as_dict(), "folder": job.folder,
                   "attempt": job.attempt, "exit": code, "host": job.host, "gpu": job.gpu,
                   "home": Path(job.home).name if job.home else None,
                   "minutes": round((self.clock() - job.started) / 60, 1)}
            if cell_dir is not None and outcome:
                measured = episode_row(cell_dir)
                row.update({k: measured.get(k) for k in ("evaluated", "success", "score", "unstable",
                                                         "planning_rounds", "tokens_input", "control_steps",
                                                         "wall_s", "end_reason", "no_verdict")})
            with open(self.root / "results.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, default=str) + "\n")
            if outcome and outcome.get("no_verdict"):
                self.log(f"{key} ({job.folder}) ended in a planner or base failure on "
                         f"{Path(job.home).name if job.home else '-'}: its official verdict is set aside "
                         f"({str(outcome['no_verdict'])[:160]})")
                if job.home:
                    self.recheck.add(job.home)
            if is_done(outcome):
                what = "unstable layout" if outcome.get("unstable") and not outcome.get("evaluated") else \
                    f"success={outcome.get('success')} score={outcome.get('score')}"
                self.log(f"done {key} ({job.folder}) {what} ({row['minutes']} min)")
            elif code in ("3", "4"):
                self.given_up.append(key)
                self.log(f"{key} ({job.folder}) exit {code} ({'unstable layout' if code == '3' else 'refused'}): "
                         "not run again")
            elif job.tries < self.cfg.max_attempts:
                queue.append(job)
                self.log(f"{key} ({job.folder}) exit {code} without a verdict: again at the end of the queue")
            else:
                self.given_up.append(key)
                self.log(f"{key} ({job.folder}) exit {code} without a verdict {job.tries} times: given up")

    def status(self) -> None:
        out: dict[str, Any] = {"time": now(), "running": len(self.running), "launches": self.launches,
                               "disabled": sorted(Path(h).name for h in self.disabled), "given_up": self.given_up}
        for label in self.cfg.labels:
            rows = [episode_row(self.root / "runs" / label / str(entry["folder"]), entry)
                    for entry in book.entries(self.root, label)]
            verdicts = [r for r in rows if isinstance(r.get("success"), bool)]
            out[label] = {"booked": len(rows), "verdicts": len(verdicts),
                          "successes": sum(bool(r["success"]) for r in verdicts),
                          "unstable": sum(bool(r.get("unstable")) for r in rows)}
        book.write_json(self.root / "status.json", out)

    def stopped(self) -> bool:
        return (self.root / "STOP").exists() or (self.max_launches is not None and self.launches >= self.max_launches)

    # -- the loop --
    def run(self) -> int:
        self.cfg.check_cells(self.heldout)
        jobs = self.jobs()
        if not self.dry_run:
            self.root.mkdir(parents=True, exist_ok=True)
        queue = [job for job in jobs if not self.done(job)]
        slots = sum(len(h.gpus) * h.per_gpu for h in self.cfg.hosts.values())
        self.log(f"run: {len(queue)} episodes to run ({len(jobs)} planned, {len(self.cfg.cells)} cells x "
                 f"{len(self.cfg.labels)} labels), {slots} slots, mode {self.cfg.mode}")
        if self.dry_run:
            for job in queue[:8]:
                self.out(f"  {job.label} {job.cell.line} ({self.cfg.labels[job.label].role})")
            return 0
        leases = [Leases(self.cfg.lease_dir, host.name, self.root, self.alive) for host in self.cfg.hosts.values()]
        try:
            if self.cfg.codex:
                for lease, host in zip(leases, self.cfg.hosts.values()):
                    lease.acquire(list(host.homes))
        except ConfigError:
            for lease in leases:
                lease.release()
            raise
        try:
            self.adopt()
            self.models = self.label_models()
            self.programs = self.model_programs()
            queue = [job for job in queue if job.key not in self.running]
            while queue or self.running:
                if self.clock() - self.last_probe > 900:
                    self.probe_homes()
                    self.last_probe = self.clock()
                self.reap(queue)
                if self.recheck:
                    homes, self.recheck = set(self.recheck), set()
                    self.probe_homes(homes)
                stop = self.stopped()
                if queue and not stop:
                    inodes = self.inode_probe()
                    if inodes < self.cfg.min_free_inodes:
                        self.log(f"free inodes {inodes} below {self.cfg.min_free_inodes}: waiting")
                        self.sleep(60)
                        continue
                    model = self.models.get(queue[0].label)
                    slot = self.pick_slot(model)
                    if slot is not None:
                        job = queue.pop(0)
                        if not self.done(job):
                            self.launch(job, *slot)
                            self.sleep(self.cfg.stagger_s)
                        continue
                    if self.cfg.codex and not self.any_home_usable(model):
                        if not self.running:
                            self.log(f"no codex home can start {queue[0].label} (model {model or '-'}: not offered, "
                                     "or usage at its limit): no more starts")
                            break
                elif stop and not self.running:
                    break
                if self.clock() - self.last_status > 60:
                    self.status()
                    self.last_status = self.clock()
                self.sleep(self.cfg.poll_s)
            self.status()
            left = len(queue)
            self.log(f"run: nothing running; {left} not started" + (" (STOP)" if left and self.stopped() else ""))
            return 0 if not left else 1
        finally:
            for lease in leases:
                lease.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-launches", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        cfg = Config.load(args.config)
        return Dispatcher(cfg, dry_run=args.dry_run, max_launches=args.max_launches).run()
    except (ConfigError, GuardError, CellError) as error:
        print(f"refused: {error}", file=sys.stderr, flush=True)
        return 4


if __name__ == "__main__":
    sys.exit(main())
