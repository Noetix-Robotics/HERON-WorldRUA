"""Dispatcher scheduling with a stub runner: slots, caps, GPU 7, inode floor, STOP, retries, resume, homes."""

import json
import os
from pathlib import Path

import pytest

from worldrua.lab import book
from worldrua.lab.cells import Cell, GuardError, HeldOutGuard
from worldrua.lab.dispatch import Config, ConfigError, Dispatcher, Leases


@pytest.fixture()
def heldout(tmp_path):
    files = {}
    for name in ("fresh", "third", "heldout_1106"):
        files[name] = tmp_path / f"{name}.txt"
        files[name].write_text("deposit_coin 0 52\n")
    return HeldOutGuard(files)


def config(tmp_path, cells, labels=None, **extra):
    data = {
        "root": str(tmp_path / "root"), "eval_root": "/nonexistent/root", "lab_tree": "/nonexistent/tree",
        "cells": [list(c) for c in cells], "labels": labels or {"r1": {"role": "practice"}},
        "hosts": {"m1": {"gpus": [3, 4], "per_gpu": 2,
                         "homes": {"/mnt/sqh/.codex_homes/a": 3, "/mnt/sqh/.codex_homes/b": 1}}},
        "stagger_s": 1, "poll_s": 5, "lease_dir": str(tmp_path / "leases"),
    }
    data.update(extra)
    return Config.from_dict(data)


class World:
    """The episodes the dispatcher starts, simulated: each ends after ``duration`` seconds with ``fate``."""

    def __init__(self, cfg, fates=None, duration=100.0):
        self.cfg, self.t, self.duration = cfg, 0.0, duration
        self.fates = fates or {}  # {(label, task, attempt): "success" | "fail" | "infra" | "unstable"}
        self.pending = []  # [finish time, base, info, pid]
        self.alive_pids, self.next_pid = set(), 1000
        self.launched, self.peak_gpu, self.peak_home = [], {}, {}
        self.hooks = []  # callables(world) run at every sleep

    def clock(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds
        for hook in self.hooks:
            hook(self)
        for item in list(self.pending):
            finish, base, info, pid = item
            if finish <= self.t:
                self.pending.remove(item)
                self.alive_pids.discard(pid)
                self.finish(base, info)

    def finish(self, base, info):
        cell = Cell.of(info["cell"])
        fate = self.fates.get((info["label"], cell.task, info["attempt"]), "success")
        cell_dir = book.runs_dir(self.cfg.root, info["label"]) / info["folder"] / "record"
        cell_dir.mkdir(parents=True, exist_ok=True)
        code = {"success": 0, "fail": 0, "infra": 2, "unstable": 3, "planner_error": 0}[fate]
        # The base's ending: a planner whose model turns failed ("planner_error", scored by RoboDojo all the same and,
        # as a runner before the validity rule did, counted with exit 0), else the step budget.
        ending = ({"end": "error", "end_reason": PLANNER_ERROR} if fate == "planner_error"
                  else {"end": "budget", "end_reason": "task_control_step_limit"})
        (cell_dir / "episode.json").write_text(json.dumps({"status": "final", **ending}))
        if fate == "planner_error":
            outcome = {"cell": cell.as_dict(), "label": info["label"], "evaluated": True, "success": False,
                       "score": 0.0, "unstable": False, "official": {"layout_id": cell.layout, "score": 0.0}}
        elif fate in ("success", "fail"):
            outcome = {"cell": cell.as_dict(), "label": info["label"], "evaluated": True,
                       "success": fate == "success", "score": 1.0 if fate == "success" else 0.0, "unstable": False}
        elif fate == "unstable":
            outcome = {"cell": cell.as_dict(), "evaluated": False, "success": None, "unstable": True}
        else:
            outcome = {"cell": cell.as_dict(), "evaluated": False, "success": None, "unstable": False}
        (cell_dir / "outcome.json").write_text(json.dumps(outcome))
        Path(f"{base}.exit").write_text(f"{code}\n")

    def launcher(self, script):
        base = str(script)[: -len(".sh")]
        info = json.loads(Path(f"{base}.json").read_text())
        gpu_load = sum(1 for _, _, other, _ in self.pending if other["gpu"] == info["gpu"])
        home_load = sum(1 for _, _, other, _ in self.pending if other["home"] == info["home"])
        host = self.cfg.hosts[info["host"]]
        assert gpu_load < host.per_gpu, f"GPU {info['gpu']} over its slots"
        if info["home"] is not None:
            assert home_load < host.homes[info["home"]], f"home {info['home']} over its cap"
        self.peak_gpu[info["gpu"]] = max(self.peak_gpu.get(info["gpu"], 0), gpu_load + 1)
        self.peak_home[info["home"]] = max(self.peak_home.get(info["home"], 0), home_load + 1)
        pid = self.next_pid
        self.next_pid += 1
        Path(f"{base}.pid").write_text(f"{pid}\n")
        self.alive_pids.add(pid)
        self.pending.append([self.t + self.duration, base, info, pid])
        self.launched.append(info)

    def dispatcher(self, heldout, **kwargs):
        return Dispatcher(self.cfg, launcher=self.launcher, gpu_probe=lambda host: {3: 80000, 4: 80000},
                          inode_probe=kwargs.pop("inode_probe", lambda: 10**6), alive=lambda pid: pid in self.alive_pids,
                          clock=self.clock, sleep=self.sleep, out=lambda line: None, heldout=heldout, **kwargs)


CELLS = [("deposit_coin", 0, 10), ("insert_key", 0, 10), ("build_tower", 1, 11), ("swap_T", 2, 12),
         ("cover_blocks", 0, 13)]
PLANNER_ERROR = "planner_error: model_not_found (the account does not offer gpt-x)"


def results(cfg):
    path = cfg.root / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_slots_caps_and_results(tmp_path, heldout):
    cfg = config(tmp_path, CELLS, labels={"r1": {"role": "practice"}, "r2a0": {"role": "practice"}})
    world = World(cfg)
    assert world.dispatcher(heldout).run() == 0
    assert len(world.launched) == 10
    assert max(world.peak_gpu.values()) <= 2 and set(world.peak_gpu) <= {3, 4}
    assert world.peak_home["/mnt/sqh/.codex_homes/a"] <= 3 and world.peak_home["/mnt/sqh/.codex_homes/b"] <= 1
    rows = results(cfg)
    assert len(rows) == 10 and all(row["success"] is True for row in rows)
    assert {(row["label"], row["task"]) for row in rows} == {(l, c[0]) for l in ("r1", "r2a0") for c in CELLS}
    # interleaved cell by cell: the two labels of the first cell start first
    assert [(i["label"], i["cell"]) for i in world.launched[:2]] == [("r1", "deposit_coin 0 10"),
                                                                    ("r2a0", "deposit_coin 0 10")]
    script = Path(world.launched[0]["folder"])  # the script names the runner, the GPU and the home
    text = next((cfg.root / "dispatch" / "r1").glob("*.a1.sh")).read_text()
    assert "-m worldrua.lab.episode" in text and "--codex-home /mnt/sqh/.codex_homes/" in text
    assert "--role practice --mode dev" in text and "export https_proxy=" in text
    status = json.loads((cfg.root / "status.json").read_text())
    assert status["r1"]["verdicts"] == 5 and status["running"] == 0
    assert not script.is_absolute()


def test_resume_skips_done_cells(tmp_path, heldout):
    cfg = config(tmp_path, CELLS)
    world = World(cfg)
    world.dispatcher(heldout).run()
    again = World(cfg)
    assert again.dispatcher(heldout).run() == 0
    assert again.launched == []


def test_infra_failures_are_retried_once(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:2])
    world = World(cfg, fates={("r1", "deposit_coin", 1): "infra", ("r1", "insert_key", 1): "infra",
                              ("r1", "insert_key", 2): "infra"})
    dispatcher = world.dispatcher(heldout)
    dispatcher.run()
    attempts = [(i["cell"], i["attempt"]) for i in world.launched]
    assert attempts.count(("deposit_coin 0 10", 2)) == 1 and attempts.count(("insert_key 0 10", 2)) == 1
    assert len(world.launched) == 4
    rows = results(cfg)
    assert [r["exit"] for r in rows if r["task"] == "deposit_coin"] == ["2", "0"]
    assert dispatcher.given_up == ["r1/insert_key 0 10"]


def test_unstable_layouts_are_not_retried(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:1])
    world = World(cfg, fates={("r1", "deposit_coin", 1): "unstable"})
    assert world.dispatcher(heldout).run() == 0
    assert len(world.launched) == 1
    assert results(cfg)[0]["unstable"] is True


def test_inode_floor_holds_starts(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:2], min_free_inodes=12000)
    world = World(cfg)
    probe = lambda: 5000 if world.t < 600 else 50000  # noqa: E731
    world.dispatcher(heldout, inode_probe=probe).run()
    assert len(world.launched) == 2
    first = min(float(json.loads(p.read_text())["started"]) for p in (cfg.root / "dispatch" / "r1").glob("*.json"))
    assert first >= 600


def test_stop_file(tmp_path, heldout):
    cfg = config(tmp_path, CELLS)
    world = World(cfg)

    def stop_after_two(w):
        if len(w.launched) >= 2:
            (cfg.root / "STOP").write_text("")

    world.hooks.append(stop_after_two)
    assert world.dispatcher(heldout).run() == 1  # cells left
    assert len(world.launched) == 2
    assert len(results(cfg)) == 2  # the running ones finished and were recorded


def test_adopts_episodes_of_an_earlier_call(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:2], hosts={"m1": {"gpus": [3], "per_gpu": 1, "homes": {"/h/a": 1}}})
    world = World(cfg)
    # an episode an earlier dispatcher started, still running on GPU 3
    folder = book.claim(cfg.root, "r1", Cell("deposit_coin", 0, 10))
    base = cfg.root / "dispatch" / "r1" / f"{folder}.a1"
    base.parent.mkdir(parents=True)
    book.write_json(Path(f"{base}.json"), {"label": "r1", "cell": "deposit_coin 0 10", "folder": folder, "attempt": 1,
                                           "host": "m1", "gpu": 3, "home": "/h/a", "started": 0.0})
    Path(f"{base}.pid").write_text("77\n")
    world.alive_pids.add(77)
    world.pending.append([300.0, str(base), {"label": "r1", "cell": "deposit_coin 0 10", "folder": folder,
                                             "attempt": 1, "gpu": 3, "home": "/h/a"}, 77])
    world.dispatcher(heldout).run()
    assert [i["cell"] for i in world.launched] == ["insert_key 0 10"]  # the adopted cell is not started again
    started = json.loads(next(p for p in (cfg.root / "dispatch" / "r1").glob("*.json") if p != Path(f"{base}.json"))
                         .read_text())["started"]
    assert started >= 300  # its slot was held until the adopted episode ended
    assert len(results(cfg)) == 2


def test_configuration_guards(tmp_path, heldout):
    with pytest.raises(ConfigError, match="GPU 7"):
        config(tmp_path, CELLS, hosts={"m1": {"gpus": [6, 7], "per_gpu": 1, "homes": {"/h/a": 1}}})
    with pytest.raises(ConfigError, match="per_gpu 4"):
        config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "per_gpu": 4, "homes": {"/h/a": 1}}})
    with pytest.raises(ConfigError, match="one host only"):
        config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "homes": {"/mnt/sqh/.codex_homes/a": 1}},
                                       "m2": {"gpus": [3], "homes": {"/root/codex_homes/a": 1}}})
    with pytest.raises(ConfigError, match="codex home"):
        config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "homes": {}}})
    stub = config(tmp_path, CELLS[:1], hosts={"m1": {"gpus": [3], "per_gpu": 2}}, codex=False)
    world = World(stub)
    world.dispatcher(heldout).run()
    assert world.launched[0]["home"] is None
    with pytest.raises(ConfigError, match="mode"):
        config(tmp_path, CELLS, mode="confirm")


def test_cells_pass_the_guards_before_anything_starts(tmp_path, heldout):
    cfg = config(tmp_path, [("deposit_coin", 0, 10), ("deposit_coin", 0, 52)])
    world = World(cfg)
    with pytest.raises(GuardError, match="held out"):
        world.dispatcher(heldout).run()
    assert world.launched == [] and not (cfg.root / "dispatch").exists()
    cfg = config(tmp_path, [("align_blocks", 0, 10)])
    with pytest.raises(GuardError, match="Open task"):
        World(cfg).dispatcher(heldout).run()
    cfg = config(tmp_path, [("align_blocks", 0, 10)], labels={"e0": {"role": "evaluation"}})
    world = World(cfg)
    world.dispatcher(heldout).run()
    assert len(world.launched) == 1
    cfg = config(tmp_path, [("deposit_coin", 0, 52)], mode="confirmation")
    world = World(cfg)
    world.dispatcher(heldout).run()
    assert len(world.launched) == 1  # a confirmation cell, in confirmation mode
    cfg = config(tmp_path, [("deposit_coin", 0, 10)], mode="confirmation")
    with pytest.raises(GuardError, match="not a confirmation cell"):
        World(cfg).dispatcher(heldout).run()


def test_codex_home_leases(tmp_path):
    folder = tmp_path / "leases"
    mine = Leases(folder, "m1", tmp_path / "r1", alive=lambda pid: True, this_host="machine-1")
    mine.acquire(["/mnt/sqh/.codex_homes/a"])
    same_host = Leases(folder, "m1", tmp_path / "r2", alive=lambda pid: True, this_host="machine-1")
    same_host.acquire(["/mnt/sqh/.codex_homes/a"])  # another dispatcher on the same host: allowed
    other = Leases(folder, "m2", tmp_path / "r3", alive=lambda pid: True, this_host="machine-2")
    with pytest.raises(ConfigError, match="one host only"):
        other.acquire(["/root/codex_homes/a"])  # account a, held for m1
    other.acquire(["/root/codex_homes/c"])
    mine.release()
    same_host.release()
    data = json.loads((folder / "a.json").read_text())
    assert data["holders"] == []
    other.acquire(["/root/codex_homes/a"])  # free again
    # a holder on another machine cannot be checked from here: it stays live until its owner releases it
    third = Leases(folder, "m3", tmp_path / "r4", alive=lambda pid: False, this_host="machine-3")
    with pytest.raises(ConfigError, match="in use on host m2"):
        third.acquire(["/mnt/sqh/.codex_homes/a"])


def test_lease_of_a_dead_dispatcher_lapses(tmp_path):
    folder = tmp_path / "leases"
    book.write_json(folder / "a.json", {"account": "a", "holders": [
        {"host": "m2", "machine": "machine-1", "pid": 999999, "root": "/old"}]})
    fresh = Leases(folder, "m1", tmp_path / "r", alive=lambda pid: pid != 999999, this_host="machine-1")
    fresh.acquire(["/mnt/sqh/.codex_homes/a"])
    holders = json.loads((folder / "a.json").read_text())["holders"]
    assert [h["host"] for h in holders] == ["m1"] and holders[0]["pid"] == os.getpid()


REMOTE = {"ssh": {"host": "root@203.0.113.7", "port": 42284}, "gpus": [0, 1, 2, 3], "per_gpu": 3, "gpu_caps": {"3": 2},
          "homes": {"/mnt/sqh/.codex_homes/b": 2}, "env": {"LD_LIBRARY_PATH": "/mnt/sqh/rsi/nv580gl"}}


def test_remote_host_configuration(tmp_path):
    cfg = config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "per_gpu": 1, "homes": {"/mnt/sqh/.codex_homes/a": 1}},
                                         "s2": REMOTE})
    s2 = cfg.hosts["s2"]
    assert s2.ssh[0] == "ssh" and s2.ssh[-1] == "root@203.0.113.7" and "42284" in s2.ssh
    assert s2.cap(3) == 2 and s2.cap(0) == 3 and cfg.hosts["m1"].ssh is None
    assert s2.env["LD_LIBRARY_PATH"] == "/mnt/sqh/rsi/nv580gl" and s2.env["HTTPS_PROXY"]
    with pytest.raises(ConfigError, match="at most one is this machine"):
        config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "homes": {"/h/a": 1}}, "m2": {"gpus": [3], "homes": {"/h/b": 1}}})
    with pytest.raises(ConfigError, match="unknown keys"):
        config(tmp_path, CELLS, hosts={"s2": {**REMOTE, "gpu": [1]}})
    with pytest.raises(ConfigError, match="gpu_caps"):
        config(tmp_path, CELLS, hosts={"s2": {**REMOTE, "gpu_caps": {"5": 1}}})
    with pytest.raises(ConfigError, match="ssh"):
        config(tmp_path, CELLS, hosts={"s2": {**REMOTE, "ssh": {"port": 22}}})


def test_remote_jobs_get_a_job_file_and_caps_per_gpu(tmp_path, heldout):
    cells = CELLS + [(task, seed, layout + 5) for task, seed, layout in CELLS[:3]]
    cfg = config(tmp_path, cells, labels={"r1": {"role": "practice"}},
                 hosts={"s2": {**REMOTE, "gpus": [2, 3], "per_gpu": 2, "gpu_caps": {"3": 1},
                               "homes": {"/mnt/sqh/.codex_homes/b": 9}}})
    world = World(cfg)
    probes = []

    def probe(host):
        probes.append(host)
        return {2: 80000, 3: 60000}

    dispatcher = Dispatcher(cfg, launcher=world.launcher, gpu_probe=probe, inode_probe=lambda: 10**6,
                            alive=lambda pid: pid in world.alive_pids, clock=world.clock, sleep=world.sleep,
                            out=lambda line: None, heldout=heldout)
    peak = {}

    def watch(_world):
        for gpu in (2, 3):
            load = sum(1 for _, _, info, _ in world.pending if info["gpu"] == gpu)
            peak[gpu] = max(peak.get(gpu, 0), load)

    world.hooks.append(watch)
    assert dispatcher.run() == 0
    assert peak[3] == 1 and peak[2] == 2 and set(probes) == {"s2"}
    first = world.launched[0]
    base = cfg.root / "dispatch" / "r1" / f"{first['folder']}.a1"
    job = json.loads(Path(f"{base}.remote.json").read_text())
    script = Path(f"{base}.sh").read_text()
    assert "worldrua.lab.remote" in script and f"{base}.remote.json" in script and f"echo $$ > {base}.pid" in script
    assert job["host"] == "s2" and job["ssh"][-1] == "root@203.0.113.7" and job["base"] == str(base)
    assert job["cell_dir"] == str(cfg.root / "runs" / "r1" / first["folder"])
    pushed = [item["path"] for item in job["push"]]
    entry = str(cfg.root / "book" / "r1" / f"{first['folder']}.json")
    assert pushed[0] == entry and str(cfg.root / "layouts") in pushed and job["fetch"] == [entry]
    assert f"{base}.remote.pid" in job["script"] and f"{base}.remote.exit" in job["script"]
    assert "worldrua.lab.episode" in job["script"] and "LD_LIBRARY_PATH=/mnt/sqh/rsi/nv580gl" in job["script"]
    assert job["wait_s"] == int((cfg.timeout_h + 0.75) * 3600)


def test_leases_are_held_per_host(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:1], hosts={"m1": {"gpus": [3], "per_gpu": 1, "homes": {"/mnt/sqh/.codex_homes/a": 1}},
                                             "s2": {**REMOTE, "homes": {"/mnt/sqh/.codex_homes/b": 1}}})
    seen = {}

    def hook(_world):
        for account in ("a", "b"):
            data = json.loads((tmp_path / "leases" / f"{account}.json").read_text())
            seen[account] = {holder["host"] for holder in data["holders"]}

    world = World(cfg)
    world.hooks.append(hook)
    Dispatcher(cfg, launcher=world.launcher, gpu_probe=lambda host: {0: 80000, 1: 80000, 2: 80000, 3: 80000},
               inode_probe=lambda: 10**6, alive=lambda pid: pid in world.alive_pids, clock=world.clock,
               sleep=world.sleep, out=lambda line: None, heldout=heldout).run()
    assert seen == {"a": {"m1"}, "b": {"s2"}}
    other = Leases(tmp_path / "leases", "m1", tmp_path / "other", alive=lambda pid: True)
    held = Leases(tmp_path / "leases", "s2", tmp_path / "root", alive=lambda pid: True)
    held.acquire(["/mnt/sqh/.codex_homes/b"])
    with pytest.raises(ConfigError, match="one host only"):
        other.acquire(["/mnt/sqh/.codex_homes/b"])
    held.release()


# -- the model pre-flight and infrastructure endings ---------------------------------------------------------------

HOME_A, HOME_B = "/mnt/sqh/.codex_homes/a", "/mnt/sqh/.codex_homes/b"


def test_a_planner_failure_is_no_verdict_and_its_home_is_checked_again(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:2], model="gpt-x")
    probes = []

    def probe(host, home, model):
        probes.append((host, home, model))
        return True

    world = World(cfg, fates={("r1", "deposit_coin", 1): "planner_error"})
    lines = []
    dispatcher = world.dispatcher(heldout, model_probe=probe)
    dispatcher.out = lines.append
    assert dispatcher.run() == 0
    rows = [row for row in results(cfg) if row["task"] == "deposit_coin"]
    assert [row["attempt"] for row in rows] == [1, 2] and [row["exit"] for row in rows] == ["0", "0"]
    assert rows[0]["evaluated"] is False and rows[0]["success"] is None and rows[0]["no_verdict"] == PLANNER_ERROR
    assert rows[0]["end_reason"] == PLANNER_ERROR
    assert rows[1]["success"] is True and rows[1]["no_verdict"] is None and rows[1]["end_reason"] == "task_control_step_limit"
    failed_home = world.launched[0]["home"]
    assert probes.count(("m1", failed_home, "gpt-x")) == 2  # at start, and again at once after the failure
    assert any("ended in a planner or base failure" in line and "set aside" in line for line in lines)
    status = json.loads((cfg.root / "status.json").read_text())
    assert status["r1"]["verdicts"] == 2


def test_a_home_without_the_model_gets_no_starts(tmp_path, heldout):
    cfg = config(tmp_path, CELLS, model="gpt-x")
    world = World(cfg)
    lines = []
    dispatcher = world.dispatcher(heldout, model_probe=lambda host, home, model: home != HOME_A)
    dispatcher.out = lines.append
    assert dispatcher.run() == 0
    assert len(world.launched) == 5 and {info["home"] for info in world.launched} == {HOME_B}
    assert sum("a does not offer gpt-x: no starts on it" in line for line in lines) == 1


def test_no_home_with_the_model_stops_new_starts(tmp_path, heldout):
    cfg = config(tmp_path, CELLS, model="gpt-x")
    world = World(cfg)
    lines = []
    dispatcher = world.dispatcher(heldout, model_probe=lambda host, home, model: False)
    dispatcher.out = lines.append
    assert dispatcher.run() == 1 and world.launched == []
    assert any("no codex home can start r1 (model gpt-x" in line for line in lines)
    assert any("run: nothing running; 5 not started" in line for line in lines)


def test_a_home_that_offers_the_model_again_gets_starts_again(tmp_path, heldout):
    cfg = config(tmp_path, CELLS, model="gpt-x")
    world = World(cfg, duration=400.0)
    lines = []
    dispatcher = world.dispatcher(heldout, model_probe=lambda host, home, model: home == HOME_B or world.t > 900)
    dispatcher.out = lines.append
    assert dispatcher.run() == 0
    on_a = [info for info in world.launched if info["home"] == HOME_A]
    assert on_a and all(info["started"] > 900 for info in on_a)
    assert any("a offers gpt-x again" in line for line in lines)


def test_the_pre_flight_reads_the_planners_model_and_can_be_off(tmp_path, heldout):
    shell = tmp_path / "eval" / "XPolicyLab" / "policy" / "WorldRUA"
    shell.mkdir(parents=True)
    (shell / "deploy.yml").write_text("model: gpt-6-astra\n")
    labels = {"r1": {"role": "practice"}, "r2": {"role": "practice", "env": {"WORLDRUA_MODEL": "gpt-6-luna"}}}
    cfg = config(tmp_path, CELLS[:1], labels=labels, eval_root=str(tmp_path / "eval"))
    dispatcher = World(cfg).dispatcher(heldout, model_probe=lambda *args: True)
    assert dispatcher.label_models() == {"r1": "gpt-6-astra", "r2": "gpt-6-luna"}
    off = config(tmp_path, CELLS[:1], labels=labels, eval_root=str(tmp_path / "eval"), model_check=False)
    calls = []
    world = World(off)
    assert world.dispatcher(heldout, model_probe=lambda *args: calls.append(args) or True).run() == 0
    assert calls == [] and len(world.launched) == 2
    assert Config.from_dict({**json.loads(json.dumps({"root": str(tmp_path / "x"), "eval_root": "/e", "lab_tree": "/t",
                                                      "cells": [["deposit_coin", 0, 10]], "labels": {"r1": {}},
                                                      "hosts": {"m1": {"gpus": [3], "homes": {HOME_A: 1}}}})),
                             "model": "gpt-z"}).model == "gpt-z"


def test_the_pre_flight_asks_through_the_planners_codex_program(tmp_path, monkeypatch):
    """An account lists a newer model only to a newer codex, so the question goes through the program the planner
    will start: the label's WORLDRUA_CODEX_BIN, else the evaluation root's deploy.yml ``codex_bin``."""
    shell = tmp_path / "eval" / "XPolicyLab" / "policy" / "WorldRUA"
    shell.mkdir(parents=True)
    (shell / "deploy.yml").write_text("model: gpt-new\ncodex_bin: /opt/codex-1/bin/codex\n")
    labels = {"r1": {"role": "practice"},
              "r2": {"role": "practice", "env": {"WORLDRUA_MODEL": "gpt-old", "WORLDRUA_CODEX_BIN": "/opt/codex-0/codex"}}}
    dispatcher = Dispatcher(config(tmp_path, CELLS[:1], labels=labels, eval_root=str(tmp_path / "eval")),
                            out=lambda line: None)
    dispatcher.models = dispatcher.label_models()
    dispatcher.programs = dispatcher.model_programs()
    assert dispatcher.programs == {"gpt-new": "/opt/codex-1/bin/codex", "gpt-old": "/opt/codex-0/codex"}
    seen = []

    class Done:
        stdout = "model: offered (gpt-new, home a)\n"

    monkeypatch.setattr("worldrua.lab.dispatch.subprocess.run", lambda command, **kwargs: seen.append(command) or Done())
    assert dispatcher.probe_model("m1", HOME_A, "gpt-new") is True
    assert seen[-1][1:] == ["-m", "worldrua.lab.models", "--home", HOME_A, "--model", "gpt-new",
                            "--codex-bin", "/opt/codex-1/bin/codex"]
    dispatcher.probe_model("m1", HOME_A, "gpt-old")
    assert seen[-1][-2:] == ["--codex-bin", "/opt/codex-0/codex"]
    # A root that names no program is asked through the bundled one, as before.
    (shell / "deploy.yml").write_text("model: gpt-new\ncodex_bin: null\n")
    dispatcher.programs = dispatcher.model_programs()
    dispatcher.probe_model("m1", HOME_A, "gpt-new")
    assert seen[-1][1:] == ["-m", "worldrua.lab.models", "--home", HOME_A, "--model", "gpt-new"]


def test_the_model_probe_runs_on_the_host_that_owns_the_home(tmp_path, heldout, monkeypatch):
    cfg = config(tmp_path, CELLS, hosts={"m1": {"gpus": [3], "per_gpu": 1, "homes": {HOME_A: 1}}, "s2": REMOTE},
                 model="gpt-x")
    dispatcher = Dispatcher(cfg, out=lambda line: None)
    seen = []

    class Done:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(command, **kwargs):
        seen.append((command, kwargs))
        return Done("model: missing (gpt-x, home b; offered: y)\n" if "codex_homes/b" in " ".join(command)
                    else "model: offered (gpt-x, home a)\n")

    monkeypatch.setattr("worldrua.lab.dispatch.subprocess.run", fake_run)
    assert dispatcher.probe_model("m1", HOME_A, "gpt-x") is True
    command, kwargs = seen[-1]
    assert command[1:] == ["-m", "worldrua.lab.models", "--home", HOME_A, "--model", "gpt-x"]
    assert kwargs["cwd"] == "/nonexistent/tree" and kwargs["env"]["PYTHONPATH"] == "/nonexistent/tree"
    assert dispatcher.probe_model("s2", HOME_B, "gpt-x") is False
    command, _ = seen[-1]
    assert command[0] == "ssh" and command[-2] == "root@203.0.113.7"
    assert command[-1].startswith("cd /nonexistent/tree && env ") and "-m worldrua.lab.models --home " + HOME_B in command[-1]
    assert "LD_LIBRARY_PATH=/mnt/sqh/rsi/nv580gl" in command[-1]


def test_a_planner_failure_on_a_remote_host_is_run_again(tmp_path, heldout):
    """A job on a remote host comes back through worldrua.lab.remote with the runner's exit there; a runner there
    that still counts a planner failure as a verdict (exit 0) is caught here from the fetched record."""
    cfg = config(tmp_path, CELLS[:2], model="gpt-x",
                 hosts={"s2": {**REMOTE, "gpus": [2], "per_gpu": 2, "gpu_caps": {}, "homes": {HOME_B: 2}}})
    world = World(cfg, fates={("r1", "insert_key", 1): "planner_error"})
    probes = []
    dispatcher = Dispatcher(cfg, launcher=world.launcher, gpu_probe=lambda host: {2: 80000}, inode_probe=lambda: 10**6,
                            alive=lambda pid: pid in world.alive_pids, clock=world.clock, sleep=world.sleep,
                            out=lambda line: None, heldout=heldout,
                            model_probe=lambda host, home, model: probes.append((host, home)) or True)
    assert dispatcher.run() == 0
    rows = [row for row in results(cfg) if row["task"] == "insert_key"]
    assert [(row["attempt"], row["evaluated"]) for row in rows] == [(1, False), (2, True)]
    assert rows[0]["host"] == "s2" and rows[0]["no_verdict"] == PLANNER_ERROR
    assert probes.count(("s2", HOME_B)) == 2  # at start and after the failure, on the host that owns the home


def test_a_resumed_run_runs_again_a_cell_whose_old_verdict_was_a_planner_failure(tmp_path, heldout):
    cfg = config(tmp_path, CELLS[:2], max_attempts=1)
    world = World(cfg, fates={("r1", "deposit_coin", 1): "planner_error"})
    first = world.dispatcher(heldout)
    assert first.run() == 0 and first.given_up == ["r1/deposit_coin 0 10"]
    again = World(cfg)
    assert again.dispatcher(heldout).run() == 0
    assert [(info["cell"], info["attempt"]) for info in again.launched] == [("deposit_coin 0 10", 2)]  # fresh files
    assert [(row["attempt"], row["success"]) for row in results(cfg) if row["task"] == "deposit_coin"] == [(1, None), (2, True)]


def test_the_settings_of_the_run_and_of_a_label_reach_the_runner_as_arguments(tmp_path, heldout):
    """The runner drops the WORLDRUA_* variables it inherits; the dispatcher hands them over as --env arguments."""
    labels = {"r1": {"role": "practice"}, "r2": {"role": "practice", "env": {"WORLDRUA_REASONING_EFFORT": "xhigh"}}}
    cfg = config(tmp_path, CELLS[:1], labels=labels, env={"WORLDRUA_CODE_MOTION": "0", "OTHER_SETTING": "/x"},
                 runner_args=["--env", "WORLDRUA_CODE_MOTION=1"], model_check=False)
    world, scripts = World(cfg), {}
    simulated = world.launcher

    def launcher(script):
        info = json.loads(Path(str(script)[: -len(".sh")] + ".json").read_text())
        scripts[info["label"]] = Path(script).read_text()
        simulated(script)

    world.launcher = launcher
    assert world.dispatcher(heldout).run() == 0
    assert set(scripts) == {"r1", "r2"}
    for text in scripts.values():
        assert "export OTHER_SETTING=/x" in text and "--env OTHER_SETTING" not in text
        # the run's setting comes first, so an explicit runner argument wins over it
        assert text.index("--env WORLDRUA_CODE_MOTION=0") < text.index("--env WORLDRUA_CODE_MOTION=1")
    assert "--env WORLDRUA_REASONING_EFFORT=xhigh" in scripts["r2"]
    assert "WORLDRUA_REASONING_EFFORT" not in scripts["r1"]


@pytest.mark.parametrize("where", ["run", "label", "host"])
def test_the_runners_own_variables_cannot_be_given_as_settings(tmp_path, where):
    """A codex home given as an environment setting would bypass the dispatcher's homes, caps and leases."""
    extra = {"run": {"env": {"CODEX_HOME": "/x"}},
             "label": {"labels": {"r1": {"role": "practice", "env": {"WORLDRUA_CODEX_HOME": "/x"}}}},
             "host": {"hosts": {"m1": {"gpus": [3], "homes": {HOME_A: 1}, "env": {"WORLDRUA_ROLE": "evaluation"}}}}}[where]
    with pytest.raises(ConfigError, match="set by the runner"):
        config(tmp_path, CELLS[:1], **extra)
