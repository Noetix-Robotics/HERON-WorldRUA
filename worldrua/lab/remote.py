"""Run one dispatcher job on another host that has this machine's paths, over ssh and rsync.

    python -m worldrua.lab.remote --job B.remote.json

The dispatcher writes ``B.remote.json`` beside the job's script (``B`` = ``R/dispatch/<label>/<folder>.a<k>``)
when the job's host is remote, and the job's script runs this module in place of the runner::

    {"host": "s2", "ssh": ["ssh", ..., "root@host"], "base": B, "script": "<the runner's script there>",
     "cell_dir": "R/runs/<label>/<folder>", "aside": "R/aside/<label>", "layouts": "R/layouts",
     "push": [{"path": P, "exclude": [...]}, ...], "fetch": [P, ...], "wait_s": 11700, "poll_s": 30}

1. push: each path (a file, or a folder whose contents are mirrored) is copied to the same path there;
2. start: the script is written to ``B.remote.sh`` there and started detached (``setsid``: its pid is its
   process group, written to ``B.remote.pid`` there); it writes ``B.remote.exit`` when the runner exits;
3. wait: every ``poll_s`` seconds, the exit file, else whether that process still lives; ssh failures are
   retried (an hour of them in a row ends the wait); after ``wait_s`` seconds, or on SIGTERM, the job's
   processes there are stopped: its process group and the group of every process whose environment names
   its cell's record folder (the runner gives the policy server and the client sessions of their own);
4. fetch: a local copy of the cell folder from an earlier attempt goes aside (as the runner moves its own),
   then the cell folder, the paths in ``fetch`` and the runner's log (``B.runner.log``) come back, and the
   layouts rejected there are merged into ours.

Exit: the runner's exit status there; 2 (no verdict: the dispatcher runs the cell again) when there is none.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from worldrua.lab import book

EXIT_NO_VERDICT = 2
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
               "-o", "ServerAliveCountMax=6")  # fmt: skip
#: ssh failing this long in a row ends the wait (the job is then stopped there and fetched if it can be).
GIVE_UP_S = 3600.0
#: Before this many seconds a missing pid file is not yet a vanished job.
START_GRACE_S = 90.0


def ssh_command(spec: Any) -> list[str]:
    """The ssh command (target last) for a host's ``ssh`` entry: ``{"host": "user@addr", "port": N}`` or a list."""
    if isinstance(spec, (list, tuple)):
        command = [str(part) for part in spec]
        if len(command) < 2 or Path(command[0]).name != "ssh":
            raise ValueError(f"ssh: a command starting with ssh and ending with its target, got {command}")
        return command
    if not isinstance(spec, dict) or not spec.get("host"):
        raise ValueError(f"ssh: {{\"host\": \"user@address\", \"port\": N}} or a command list, got {spec!r}")
    command = ["ssh", *SSH_OPTIONS]
    if spec.get("port"):
        command += ["-p", str(int(spec["port"]))]
    return [*command, str(spec["host"])]


def now() -> str:
    return time.strftime("%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{now()}] remote: {message}", flush=True)


@dataclass
class Remote:
    """ssh and rsync to one host; ``run`` is injectable (tests)."""

    ssh: list[str]
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run

    @property
    def target(self) -> str:
        return self.ssh[-1]

    def sh(self, command: str, stdin: str | None = None, timeout: float = 120.0) -> tuple[int, str]:
        try:
            done = self.run([*self.ssh, command], input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 255, "ssh timed out"
        except OSError as error:
            return 255, f"ssh: {error}"
        return done.returncode, (done.stdout or "") + (done.stderr or "")

    def rsync(self, source: str, dest: str, *, delete: bool = False, exclude: list[str] | tuple[str, ...] = (),
              timeout: float = 1800.0) -> tuple[int, str]:  # fmt: skip
        command = ["rsync", "-a", "-e", shlex.join(self.ssh[:-1])]
        if delete:
            command.append("--delete")
        command += [f"--exclude={item}" for item in exclude]
        try:
            done = self.run([*command, source, dest], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 255, "rsync timed out"
        except OSError as error:
            return 255, f"rsync: {error}"
        return done.returncode, (done.stdout or "") + (done.stderr or "")

    def push(self, path: str, exclude: list[str] | tuple[str, ...] = ()) -> tuple[int, str]:
        """``path`` to the same path there (a folder's contents mirrored, ``exclude`` left out)."""
        local = Path(path)
        folder = local.is_dir()
        parent = local if folder else local.parent
        code, out = self.sh(f"mkdir -p {shlex.quote(str(parent))}")
        if code != 0:
            return code, out
        if folder:
            return self.rsync(f"{local}/", f"{self.target}:{local}/", delete=True, exclude=exclude)
        return self.rsync(str(local), f"{self.target}:{local}")

    def pull(self, path: str, dest: str | None = None, *, folder: bool = False, delete: bool = False) -> tuple[int, str]:
        dest = dest or path
        Path(dest if folder else Path(dest).parent).mkdir(parents=True, exist_ok=True)
        if folder:
            return self.rsync(f"{self.target}:{path}/", f"{dest}/", delete=delete)
        return self.rsync(f"{self.target}:{path}", dest)


def start_command(base: str) -> str:
    """Write the script (stdin) to ``B.remote.sh`` there and start it detached; prints ``started``."""
    script = shlex.quote(f"{base}.remote.sh")
    folder = shlex.quote(str(Path(base).parent))
    return (f"mkdir -p {folder} && rm -f {shlex.quote(base + '.remote.exit')} && cat > {script} && "
            f"(setsid nohup bash {script} > /dev/null 2>&1 < /dev/null &) && echo started")


def poll_command(base: str) -> str:
    """Prints ``EXIT <code>``, ``RUNNING`` or ``GONE`` (no live process and no exit file) or ``NOPID``."""
    exit_file, pid_file = shlex.quote(base + ".remote.exit"), shlex.quote(base + ".remote.pid")
    return (f"if [ -s {exit_file} ]; then echo EXIT $(cat {exit_file}); "
            f"elif [ ! -s {pid_file} ]; then echo NOPID; "
            f"elif kill -0 $(cat {pid_file}) 2>/dev/null; then echo RUNNING; else echo GONE; fi")


def stop_command(base: str, cell_dir: str) -> str:
    """Stop the job there: its own group and the groups of processes whose environment names its record."""
    pid_file = shlex.quote(base + ".remote.pid")
    marker = shlex.quote(f"WORLDRUA_EPISODE_DIR={cell_dir}/record")
    return ("groups() { g=$(cat " + pid_file + " 2>/dev/null); [ -n \"$g\" ] && echo $g; "
            "for f in $(grep -lsaF " + marker + " /proc/[0-9]*/environ 2>/dev/null); do "
            "p=${f#/proc/}; p=${p%/environ}; ps -o pgid= -p $p 2>/dev/null | tr -d ' '; done | sort -u; }; "
            "for g in $(groups); do kill -TERM -- -$g 2>/dev/null; done; sleep 15; "
            "for g in $(groups); do kill -KILL -- -$g 2>/dev/null; done; echo stopped")


def merge_layouts(fetched: Path, local: Path) -> list[str]:
    """Union the rejected-layout lists fetched from there into ours; the files that changed."""
    changed = []
    for path in sorted(fetched.glob("*_rejected.json")):
        theirs = set(book.read_json(path) or [])
        target = local / path.name
        ours = set(book.read_json(target) or [])
        if theirs - ours:
            local.mkdir(parents=True, exist_ok=True)
            book.write_json(target, sorted(ours | theirs))
            changed.append(path.name)
    return changed


class Job:
    def __init__(self, spec: dict[str, Any], remote: Remote, *, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep) -> None:  # fmt: skip
        self.spec, self.remote, self.clock, self.sleep = spec, remote, clock, sleep
        self.base = str(spec["base"])
        self.cell_dir = str(spec["cell_dir"])
        self.stop_requested = False

    def request_stop(self, *_: Any) -> None:
        self.stop_requested = True

    def push(self) -> bool:
        for item in self.spec.get("push") or []:
            entry = item if isinstance(item, dict) else {"path": item}
            path = str(entry["path"])
            if not Path(path).exists():
                continue
            code, out = self.remote.push(path, exclude=entry.get("exclude") or ())
            if code != 0:
                log(f"push {path} failed ({code}): {out.strip()[-300:]}")
                return False
        return True

    def start(self) -> bool:
        code, out = self.remote.sh(start_command(self.base), stdin=str(self.spec["script"]))
        if code != 0 or "started" not in out:
            log(f"start failed ({code}): {out.strip()[-300:]}")
            return False
        log(f"started on {self.spec.get('host')} ({self.remote.target})")
        return True

    def wait(self) -> int | None:
        """The runner's exit status there, or ``None`` (vanished, stopped, given up)."""
        began = self.clock()
        failing_since: float | None = None
        gone = 0
        while True:
            if self.stop_requested:
                log("asked to stop: stopping the job there")
                return None
            if self.clock() - began > float(self.spec.get("wait_s", 11700)):
                log(f"no exit after {self.spec.get('wait_s')} s: stopping the job there")
                return None
            code, out = self.remote.sh(poll_command(self.base), timeout=60)
            words = out.split()
            if code != 0 or not words:
                failing_since = failing_since or self.clock()
                if self.clock() - failing_since > GIVE_UP_S:
                    log(f"ssh failing for {GIVE_UP_S:.0f} s: giving up the wait")
                    return None
            else:
                failing_since = None
                if words[0] == "EXIT":
                    try:
                        return int(words[1])
                    except (IndexError, ValueError):
                        return None
                if words[0] in ("GONE", "NOPID") and (words[0] == "GONE" or self.clock() - began > START_GRACE_S):
                    gone += 1
                    if gone >= 2:
                        log(f"the job there is gone without an exit status ({words[0]})")
                        return None
                else:
                    gone = 0
            self.sleep(float(self.spec.get("poll_s", 30)))

    def stop(self) -> None:
        code, out = self.remote.sh(stop_command(self.base, self.cell_dir), timeout=120)
        log(f"stop there: {code} {out.strip()[-200:]}")

    def fetch(self) -> bool:
        ok = True
        local = Path(self.cell_dir)
        code, out = self.remote.sh(f"test -d {shlex.quote(self.cell_dir)} && echo yes || echo no", timeout=60)
        there = code == 0 and out.strip().endswith("yes")
        if there:
            if local.exists():
                aside = Path(self.spec.get("aside") or local.parent.parent.parent / "aside" / local.parent.name)
                aside.mkdir(parents=True, exist_ok=True)
                target = aside / f"{local.name}.{time.strftime('%m%d%H%M%S')}.local"
                shutil.move(str(local), str(target))
                log(f"an earlier local copy of the cell folder went to {target}")
            code, out = self.remote.pull(self.cell_dir, folder=True, delete=True)
            if code != 0:
                ok = False
                log(f"fetch of the cell folder failed ({code}): {out.strip()[-300:]}")
        for path in self.spec.get("fetch") or []:
            code, out = self.remote.sh(f"test -e {shlex.quote(str(path))} && echo yes || echo no", timeout=60)
            if code == 0 and out.strip().endswith("yes"):
                code, out = self.remote.pull(str(path))
                if code != 0:
                    ok = False
                    log(f"fetch of {path} failed ({code}): {out.strip()[-300:]}")
        self.remote.pull(f"{self.base}.remote.log", f"{self.base}.runner.log")
        layouts = self.spec.get("layouts")
        if layouts:
            with tempfile.TemporaryDirectory() as folder:
                code, _ = self.remote.sh(f"test -d {shlex.quote(str(layouts))} && echo yes || echo no", timeout=60)
                if code == 0:
                    self.remote.pull(str(layouts), folder, folder=True)
                    changed = merge_layouts(Path(folder), Path(layouts))
                    if changed:
                        log(f"rejected layouts merged: {', '.join(changed)}")
        return ok

    def run(self) -> int:
        if not self.push():
            return EXIT_NO_VERDICT
        if not self.start():
            return EXIT_NO_VERDICT
        status = self.wait()
        if status is None:
            self.stop()
        fetched = self.fetch()
        if status is None:
            return EXIT_NO_VERDICT
        if not fetched and status == 0:
            log("the runner reported a verdict there but the cell folder did not come back: no verdict here")
            return EXIT_NO_VERDICT
        log(f"runner exit {status} there")
        return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="The job file the dispatcher wrote (B.remote.json).")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.job).read_text(encoding="utf-8"))
    job = Job(spec, Remote(ssh_command(spec["ssh"])))
    signal.signal(signal.SIGTERM, job.request_stop)
    signal.signal(signal.SIGINT, job.request_stop)
    return job.run()


if __name__ == "__main__":
    sys.exit(main())
