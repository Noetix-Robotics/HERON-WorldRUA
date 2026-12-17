"""worldrua.lab.remote: push, start, wait, stop and fetch over a simulated ssh."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path

from worldrua.lab import book
from worldrua.lab.remote import EXIT_NO_VERDICT, Job, Remote, merge_layouts, ssh_command


class FakeHost:
    """A remote host as a folder: paths there are ``there / <path>``; commands are answered from a script."""

    def __init__(self, there: Path, polls: list[str]):
        self.there, self.polls, self.calls = there, list(polls), []
        self.started_script = None

    def path(self, path: str) -> Path:
        return self.there / str(path).lstrip("/")

    def run(self, command, input=None, capture_output=True, text=True, timeout=None):  # noqa: A002
        self.calls.append(command)
        if command[0] == "rsync":
            source, dest = command[-2], command[-1]
            src = self.path(source.split(":", 1)[1]) if ":" in source else Path(source)
            dst = self.path(dest.split(":", 1)[1]) if ":" in dest else Path(dest)
            if not src.exists():
                return subprocess.CompletedProcess(command, 23, "", "no such file")
            if source.endswith("/"):
                if "--delete" in command and dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns(*[c.split("=", 1)[1] for c in command if c.startswith("--exclude=")]))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            return subprocess.CompletedProcess(command, 0, "", "")
        remote = command[-1]
        if remote.startswith("mkdir -p") and "cat >" not in remote:
            for word in shlex.split(remote)[2:]:
                self.path(word).mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(command, 0, "", "")
        if "cat >" in remote:
            self.started_script = input
            return subprocess.CompletedProcess(command, 0, "started\n", "")
        if remote.startswith("if [ -s"):
            answer = self.polls.pop(0) if self.polls else "RUNNING"
            if answer.startswith("EXIT"):  # the runner wrote its cell folder and log there
                cell = self.path(self.cell)
                (cell / "record").mkdir(parents=True, exist_ok=True)
                (cell / "record" / "outcome.json").write_text(json.dumps({"evaluated": True, "success": True}))
                self.path(self.base + ".remote.log").parent.mkdir(parents=True, exist_ok=True)
                self.path(self.base + ".remote.log").write_text("runner log\n")
            return subprocess.CompletedProcess(command, 0, answer + "\n", "")
        if remote.startswith("test -d") or remote.startswith("test -e"):
            target = shlex.split(remote)[2]
            return subprocess.CompletedProcess(command, 0, "yes\n" if self.path(target).exists() else "no\n", "")
        if remote.startswith("groups()"):
            return subprocess.CompletedProcess(command, 0, "stopped\n", "")
        return subprocess.CompletedProcess(command, 1, "", f"unexpected {remote[:60]}")


def make_job(tmp_path, polls):
    root = tmp_path / "here" / "R"
    there = tmp_path / "there"
    cell = root / "runs" / "r1" / "ep-0123456789ab"
    entry = root / "book" / "r1" / "ep-0123456789ab.json"
    entry.parent.mkdir(parents=True)
    entry.write_text(json.dumps({"folder": "ep-0123456789ab", "cell": "insert_key 0 10"}))
    store = root.parent / "store"
    (store / "versions").mkdir(parents=True)
    (store / "versions" / "v0001.json").write_text("{}")
    (store / "calls").mkdir()
    (store / "calls" / "calls_0001.jsonl").write_text("big\n")
    base = str(root / "dispatch" / "r1" / "ep-0123456789ab.a1")
    Path(base).parent.mkdir(parents=True)
    spec = {"host": "s2", "ssh": ["ssh", "-p", "1", "root@x"], "base": base, "script": "#!/bin/bash\necho runner\n",
            "cell_dir": str(cell), "aside": str(root / "aside" / "r1"), "layouts": str(root / "layouts"),
            "push": [{"path": str(entry)}, {"path": str(store), "exclude": ["calls"]}, {"path": str(root / "layouts")}],
            "fetch": [str(entry)], "wait_s": 3600, "poll_s": 30}
    host = FakeHost(there, polls)
    host.cell, host.base = str(cell), base
    clock = {"t": 0.0}

    def sleep(seconds):
        clock["t"] += seconds

    job = Job(spec, Remote(spec["ssh"], run=host.run), clock=lambda: clock["t"], sleep=sleep)
    return job, host, root, cell, entry, store


def test_ssh_command():
    command = ssh_command({"host": "root@h", "port": 42284})
    assert command[0] == "ssh" and command[-1] == "root@h" and command[command.index("-p") + 1] == "42284"
    assert "BatchMode=yes" in command
    assert ssh_command(["ssh", "root@h"]) == ["ssh", "root@h"]


def test_a_remote_job_runs_and_comes_back(tmp_path):
    job, host, root, cell, entry, store = make_job(tmp_path, ["NOPID", "RUNNING", "RUNNING", "EXIT 0"])
    assert job.run() == 0
    assert host.path(str(entry)).exists() and host.path(str(store / "versions" / "v0001.json")).exists()
    assert not host.path(str(store / "calls")).exists()  # the call logs stay here
    assert host.started_script == "#!/bin/bash\necho runner\n"
    assert json.loads((cell / "record" / "outcome.json").read_text())["success"] is True
    assert Path(job.base + ".runner.log").read_text() == "runner log\n"


def test_an_earlier_local_attempt_goes_aside_before_the_fetch(tmp_path):
    job, host, root, cell, entry, store = make_job(tmp_path, ["EXIT 0"])
    (cell / "record").mkdir(parents=True)
    (cell / "record" / "stale.txt").write_text("attempt 1 here")
    assert job.run() == 0
    assert not (cell / "record" / "stale.txt").exists()
    aside = list((root / "aside" / "r1").glob("ep-0123456789ab.*.local"))
    assert len(aside) == 1 and (aside[0] / "record" / "stale.txt").exists()


def test_a_vanished_or_stopped_job_has_no_verdict(tmp_path):
    job, host, *_ = make_job(tmp_path, ["GONE", "GONE"])
    assert job.run() == EXIT_NO_VERDICT
    assert any(call[-1].startswith("groups()") for call in host.calls)  # stopped there before the fetch
    job, host, *_ = make_job(tmp_path / "b", ["RUNNING"] * 3)
    job.request_stop()
    assert job.run() == EXIT_NO_VERDICT and any(call[-1].startswith("groups()") for call in host.calls)
    job, host, *_ = make_job(tmp_path / "c", ["RUNNING"] * 500)
    assert job.run() == EXIT_NO_VERDICT  # wait_s passed


def test_rejected_layouts_are_merged(tmp_path):
    fetched, local = tmp_path / "fetched", tmp_path / "local"
    fetched.mkdir()
    local.mkdir()
    book.write_json(fetched / "0_rejected.json", ["a 0 10", "b 0 11"])
    book.write_json(local / "0_rejected.json", ["c 0 12"])
    book.write_json(fetched / "1_rejected.json", [])
    assert merge_layouts(fetched, local) == ["0_rejected.json"]
    assert json.loads((local / "0_rejected.json").read_text()) == ["a 0 10", "b 0 11", "c 0 12"]
    assert not (local / "1_rejected.json").exists()
