"""The single-episode runner: manifest, verdict parsing, records, outcome, views, guards, and the process sequence
against a fake evaluation root (a server script that listens and writes a record, a client script that plays the
official client)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from worldrua.lab import book, episode
from worldrua.lab.cells import HELDOUT_FILES, Cell, read_cells

SERVER = r"""#!/bin/bash
# fake policy server: bench task ckpt env action seed gpu policy_env port host
[[ -e "$WORLDRUA_EPISODE_DIR" ]] && { echo "the record folder exists before the episode" >&2; exit 3; }
record() {
    mkdir -p "$1"
    printf '{"task": "%s", "started": "2026-11-09T10:00:00+0800", "ended": "2026-11-09T10:02:00+0800", "end": "%s", "end_reason": "%s", "status": "%s", "control_steps": 300, "wall_seconds": 120.0, "cell_env": "%s", "commit": "%s"}' \
        "$2" "${FAKE_END:-budget}" "${FAKE_END_REASON:-task_control_step_limit}" "$3" "$WORLDRUA_CELL" "${WORLDRUA_COMMIT:-}" > "$1/episode.json"
}
record "$WORLDRUA_EPISODE_DIR" "$2" final
env | grep -E '^(WORLDRUA_|CODEX_HOME|EVAL_NUM|OMNI_KIT)' | sort > "$WORLDRUA_EPISODE_DIR/server_env.txt"
[[ -n "${FAKE_RESTART:-}" ]] && record "${WORLDRUA_EPISODE_DIR}_2" "$2" final
exec "$PYTHON_FOR_TEST" -c "
import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(('127.0.0.1', int(sys.argv[1]))); s.listen(); time.sleep(600)" "$9"
"""

CLIENT = r"""#!/bin/bash
# fake client: bench task ckpt env action seed gpu eval_env info port host
exec "$PYTHON_FOR_TEST" - "$2" "$6" "$9" <<'PY'
import json, os, sys
from pathlib import Path
task, seed, info = sys.argv[1], sys.argv[2], sys.argv[3]
fate = os.environ.get("FAKE_FATE", "success")
manifest = Path(os.environ["FAKE_EVAL_ROOT"]) / "eval_result" / "RoboDojo" / task / os.environ["FAKE_POLICY"] / "arx_x5" / f"{seed}_{info}" / f"_resume_{os.environ['ROBODOJO_RUN_ID']}.json"
data = json.loads(manifest.read_text())
layouts = [i for i in range(30) if i not in set(data["abandoned_layout_ids"])]
assert len(layouts) == 1, layouts
if fate == "unstable":
    print("Success nums: 0, Fail nums: 0, Unstable nums: 1"); sys.exit(0)
if fate == "crash":
    print("boom"); sys.exit(1)
save = Path(data["save_dir"]); save.mkdir(parents=True, exist_ok=True)
(save / "_result.json").write_text(json.dumps({"details": {"0": {"layout_id": layouts[0], "success": fate == "success", "score": 1.0 if fate == "success" else 0.4}}}))
print("done")
PY
"""


@pytest.fixture()
def fake_root(tmp_path, monkeypatch):
    root = tmp_path / "roots" / "fake"
    shell = root / "XPolicyLab" / "policy" / "Fake"
    shell.mkdir(parents=True)
    (shell / "setup_eval_policy_server.sh").write_text(SERVER)
    (shell / "setup_eval_env_client.sh").write_text(CLIENT)
    for name in ("deploy.yml", "deploy.py", "model.py"):
        (shell / name).write_text("")
    (root / "scripts").mkdir()
    (root / "scripts" / "eval_policy.sh").write_text("")
    for seed in (0, 1, 2):
        layouts = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(seed)
        layouts.mkdir(parents=True)
        for task in ("deposit_coin", "insert_key"):
            for i in range(30):
                (layouts / f"{task}_{i}.json").write_text("{}")
    book.write_json(tmp_path / "roots" / "fake.json", {"commit": "c0ffee" * 6 + "abcd"})
    monkeypatch.setenv("PYTHON_FOR_TEST", sys.executable)
    monkeypatch.setenv("FAKE_EVAL_ROOT", str(root))
    monkeypatch.setenv("FAKE_POLICY", "Fake")
    return root


def run(tmp_path, fake_root, *extra, task="deposit_coin", seed="0", layout="12"):
    return episode.main(["--root", str(tmp_path / "ws"), "--label", "r1", "--task", task, "--seed", seed,
                         "--layout", layout, "--gpu", "3", "--eval-root", str(fake_root), "--policy", "Fake",
                         "--policy-env", sys.executable, "--eval-env", sys.executable, "--no-host-env",
                         "--codex-home", "/mnt/sqh/.codex_homes/a", "--server-wait-s", "30",
                         "--client-attempts", "1", "--wrap-up-s", "5", *extra])


def cell_dir(tmp_path, cell):
    folder = book.find(tmp_path / "ws", "r1", cell)
    return book.runs_dir(tmp_path / "ws", "r1") / folder


def outcome_of(tmp_path, cell):
    return json.loads((cell_dir(tmp_path, cell) / "record" / "outcome.json").read_text())


def test_manifest_selects_one_layout(fake_root, tmp_path):
    cell = Cell("deposit_coin", 1, 17)
    path = episode.write_manifest(fake_root, cell, run_id="rid", save_dir=tmp_path / "save", policy="Fake")
    data = json.loads(path.read_text())
    assert path.name == "_resume_rid.json" and path.parent.name == "1_ckpt_name=no-checkpoint,action_type=joint"
    assert sorted(set(range(30)) - set(data["abandoned_layout_ids"])) == [17]
    assert data["save_dir"] == str(tmp_path / "save") and data["policy_name"] == "Fake"
    with pytest.raises(ValueError):
        episode.write_manifest(fake_root, Cell("deposit_coin", 1, 30), run_id="x", save_dir=tmp_path, policy="Fake")


def test_official_result_and_record_states(tmp_path):
    save = tmp_path / "save"
    assert episode.official_result(save) is None
    save.mkdir()
    (save / "_result.json").write_text(json.dumps({"details": {"0": {"layout_id": 12, "success": True, "score": 1.0}}}))
    assert episode.official_result(save, 12)["success"] is True
    assert episode.official_result(save, 13) is None
    cell = tmp_path / "cell"
    cell.mkdir()
    other = tmp_path / "other"
    assert not episode.episode_began(cell, other)
    (other / "_stream").mkdir(parents=True)
    (other / "_stream" / "x.tmp.mp4").write_text("")
    assert episode.episode_began(cell, other)
    assert episode.record_state(cell) == {"present": False, "complete": False, "episodes": 0}
    (cell / "record").mkdir()
    (cell / "record" / "episode.json").write_text(json.dumps({"started": "t", "status": "running"}))
    assert episode.record_state(cell) == {"present": True, "complete": False, "episodes": 1}
    assert episode.episode_began(cell, tmp_path / "nothing")
    (cell / "record" / "episode.json").write_text(json.dumps({"started": "t", "status": "ending", "end": "finish"}))
    assert not episode.record_state(cell)["complete"]  # the base still holds the arms until the client closes
    (cell / "record" / "episode.json").write_text(json.dumps({"started": "t", "status": "final", "end": "finish"}))
    assert episode.record_state(cell)["complete"]
    assert episode.record_complete({"ended_by": "budget"}) and not episode.record_complete({"started": "t"})


def test_settle_records(tmp_path):
    cell = tmp_path / "cell"
    for name in ("record", "record_2", "record_3"):
        (cell / name).mkdir(parents=True)
        (cell / name / "episode.json").write_text(json.dumps({"name": name}))
    (cell / "record_x").mkdir()  # not a record folder
    final = episode.settle_records(cell)
    assert json.loads((final / "episode.json").read_text())["name"] == "record_3"
    assert sorted(p.name for p in (cell / "attempts").iterdir()) == ["record_1", "record_2"]
    assert json.loads((cell / "attempts" / "record_2" / "episode.json").read_text())["name"] == "record_2"
    lone = tmp_path / "lone"
    lone.mkdir()
    assert episode.settle_records(lone) == lone / "record" and (lone / "record").is_dir()


def test_episode_env():
    env = episode.episode_env({"EVAL_ENV_TYPE": "debug", "WORLDRUA_STALE": "1", "NO_PROXY": "example.org",
                               "LD_LIBRARY_PATH": "/opt/x"}, run_id="rid", cell=Cell("deposit_coin", 0, 10),
                              cell_dir=Path("/w/runs/r1/ep-0123456789ab"), label="r1", folder="ep-0123456789ab",
                              role="practice", commit="abc", codex_home="/h/a")
    assert "EVAL_ENV_TYPE" not in env and "WORLDRUA_STALE" not in env
    assert env["WORLDRUA_EPISODE_DIR"] == "/w/runs/r1/ep-0123456789ab/record"
    assert env["WORLDRUA_CELL"] == "deposit_coin 0 10" and env["WORLDRUA_LAYOUT"] == "10"
    assert env["WORLDRUA_EPISODE_ID"] == "r1/ep-0123456789ab"
    assert not [k for k in env if k.startswith("WORLDRUA_EXPERIENCE")]
    assert env["CODEX_HOME"] == env["WORLDRUA_CODEX_HOME"] == "/h/a"
    assert env["EVAL_NUM"] == "1" and env["ROBODOJO_RUN_ID"] == "rid"
    assert env["NO_PROXY"].startswith("127.0.0.1,localhost") and "example.org" in env["NO_PROXY"]
    if Path(episode.NV580GL).is_dir():
        assert env["LD_LIBRARY_PATH"].split(":")[:3] == [episode.NV580GL, episode.CUDA_LIB, "/opt/x"]
        assert env["__EGL_VENDOR_LIBRARY_FILENAMES"] == episode.EGL_VENDOR
    with pytest.raises(SystemExit):
        episode.parse_env(["WORLDRUA_EPISODE_DIR=/x"])
    assert episode.parse_env(["WORLDRUA_MODEL=gpt"]) == [("WORLDRUA_MODEL", "gpt")]


def test_a_successful_episode_writes_its_outcome_after_the_record(tmp_path, fake_root):
    assert run(tmp_path, fake_root) == episode.EXIT_VERDICT
    folder = cell_dir(tmp_path, Cell("deposit_coin", 0, 12))
    outcome = json.loads((folder / "record" / "outcome.json").read_text())
    assert outcome["evaluated"] and outcome["success"] is True and outcome["score"] == 1.0
    assert outcome["official"]["layout_id"] == 12 and outcome["cell"] == {"task": "deposit_coin", "seed": 0, "layout": 12}
    assert outcome["record"] == {"present": True, "complete": True, "episodes": 1}
    assert outcome["commit"].startswith("c0ffee") and outcome["codex_home"] == "a" and outcome["problems"] == []
    record = json.loads((folder / "record" / "episode.json").read_text())
    assert record["cell_env"] == "deposit_coin 0 12"
    server_env = (folder / "record" / "server_env.txt").read_text()
    assert "WORLDRUA_ROLE=practice" in server_env and "CODEX_HOME=/mnt/sqh/.codex_homes/a" in server_env
    assert "WORLDRUA_CODEX_HOME=/mnt/sqh/.codex_homes/a" in server_env and "WORLDRUA_LAYOUT=12" in server_env
    assert f"WORLDRUA_EPISODE_DIR={folder / 'record'}" in server_env
    assert "EVAL_NUM=1" in server_env and "OMNI_KIT_ACCEPT_EULA=YES" in server_env
    assert (folder / "logs" / "policy_server.log").is_file() and (folder / "logs" / "client.log").is_file()
    assert not list(fake_root.glob("eval_result/**/_resume_*.json"))  # the manifest is removed
    entry = book.read(tmp_path / "ws", "r1", folder.name)
    assert entry["summary"]["success"] is True and entry["cell"] == "robodojo/deposit_coin/s0/l12"
    assert run(tmp_path, fake_root) == episode.EXIT_VERDICT  # done already: nothing runs
    assert json.loads((folder / "record" / "outcome.json").read_text())["run_id"] == outcome["run_id"]


def test_a_failed_episode_and_an_infrastructure_failure(tmp_path, fake_root, monkeypatch):
    monkeypatch.setenv("FAKE_FATE", "fail")
    assert run(tmp_path, fake_root, layout="13") == episode.EXIT_VERDICT
    outcome = outcome_of(tmp_path, Cell("deposit_coin", 0, 13))
    assert outcome["success"] is False and outcome["score"] == pytest.approx(0.4)
    monkeypatch.setenv("FAKE_FATE", "crash")
    assert run(tmp_path, fake_root, layout="14") == episode.EXIT_NO_VERDICT
    folder = cell_dir(tmp_path, Cell("deposit_coin", 0, 14))
    outcome = json.loads((folder / "record" / "outcome.json").read_text())
    assert not outcome["evaluated"] and outcome["success"] is None and not outcome["unstable"]
    assert any("no official verdict" in p for p in outcome["problems"])
    monkeypatch.setenv("FAKE_FATE", "success")  # the dispatcher's second attempt
    assert run(tmp_path, fake_root, layout="14") == episode.EXIT_VERDICT
    assert json.loads((folder / "record" / "outcome.json").read_text())["success"] is True
    assert len(list((tmp_path / "ws" / "aside" / "r1").iterdir())) == 1  # the failed attempt, moved aside


PLANNER_ERROR = "planner_error: model_not_found (the account does not offer gpt-6-astra)"


def test_a_planner_failure_gets_no_verdict_and_runs_again(tmp_path, fake_root, monkeypatch):
    monkeypatch.setenv("FAKE_END", "error")
    monkeypatch.setenv("FAKE_END_REASON", PLANNER_ERROR)
    assert run(tmp_path, fake_root, layout="17") == episode.EXIT_NO_VERDICT  # RoboDojo scored it a success
    folder = cell_dir(tmp_path, Cell("deposit_coin", 0, 17))
    outcome = json.loads((folder / "record" / "outcome.json").read_text())
    assert outcome["evaluated"] is False and outcome["success"] is None and outcome["official"] is None
    assert outcome["no_verdict"] == PLANNER_ERROR and outcome["end"] == "error" and outcome["end_reason"] == PLANNER_ERROR
    assert outcome["discarded_verdict"] == {"success": True, "score": 1.0}
    assert outcome["discarded_official"]["layout_id"] == 17
    assert any("planner or base failure" in problem for problem in outcome["problems"])
    assert book.read(tmp_path / "ws", "r1", folder.name)["summary"]["evaluated"] is False
    assert not episode.is_done(episode.read_outcome(folder))
    monkeypatch.setenv("FAKE_END", "budget")  # the dispatcher's second attempt, on a home that works
    monkeypatch.setenv("FAKE_END_REASON", "task_control_step_limit")
    assert run(tmp_path, fake_root, layout="17") == episode.EXIT_VERDICT
    again = json.loads((folder / "record" / "outcome.json").read_text())
    assert again["evaluated"] and again["success"] is True and "no_verdict" not in again
    assert again["end"] == "budget" and again["end_reason"] == "task_control_step_limit"
    assert len(list((tmp_path / "ws" / "aside" / "r1").iterdir())) == 1  # the failed attempt, moved aside


def test_an_older_verdict_of_a_planner_failure_is_run_again(tmp_path, fake_root, monkeypatch):
    monkeypatch.setenv("FAKE_END", "error")
    monkeypatch.setenv("FAKE_END_REASON", PLANNER_ERROR)
    assert run(tmp_path, fake_root, layout="18") == episode.EXIT_NO_VERDICT
    folder = cell_dir(tmp_path, Cell("deposit_coin", 0, 18))
    path = folder / "record" / "outcome.json"
    old = json.loads(path.read_text())  # as a runner before this rule wrote it: the score counted as a verdict
    for key in ("no_verdict", "discarded_official", "discarded_verdict"):
        old.pop(key)
    old.update(evaluated=True, success=False, score=0.15, official={"layout_id": 18, "success": False, "score": 0.15})
    path.write_text(json.dumps(old))
    seen = episode.read_outcome(folder)
    assert seen["evaluated"] is False and seen["no_verdict"] == PLANNER_ERROR and not episode.is_done(seen)
    monkeypatch.setenv("FAKE_END", "budget")
    monkeypatch.setenv("FAKE_END_REASON", "task_control_step_limit")
    assert run(tmp_path, fake_root, layout="18") == episode.EXIT_VERDICT  # run again, not "done already"
    assert json.loads(path.read_text())["success"] is True


def test_an_unstable_layout_is_recorded(tmp_path, fake_root, monkeypatch):
    monkeypatch.setenv("FAKE_FATE", "unstable")
    assert run(tmp_path, fake_root, layout="15") == episode.EXIT_UNSTABLE
    outcome = outcome_of(tmp_path, Cell("deposit_coin", 0, 15))
    assert outcome["unstable"] and not outcome["evaluated"]
    assert episode.is_rejected(tmp_path / "ws", Cell("deposit_coin", 0, 15))
    assert run(tmp_path, fake_root, layout="15") == episode.EXIT_UNSTABLE


def test_a_client_restart_leaves_the_last_episode_as_the_record(tmp_path, fake_root, monkeypatch):
    monkeypatch.setenv("FAKE_RESTART", "1")
    assert run(tmp_path, fake_root, layout="16") == episode.EXIT_VERDICT
    folder = cell_dir(tmp_path, Cell("deposit_coin", 0, 16))
    assert sorted(p.name for p in folder.iterdir()) == ["attempts", "logs", "record", "robodojo"]
    assert (folder / "attempts" / "record_1" / "server_env.txt").is_file()  # the first episode's folder
    outcome = json.loads((folder / "record" / "outcome.json").read_text())
    assert outcome["record"]["episodes"] == 2 and any("restarted" in p for p in outcome["problems"])
    assert not (folder / "attempts" / "record_1" / "outcome.json").exists()


def test_refusals_start_nothing(tmp_path, fake_root):
    assert run(tmp_path, fake_root, task="align_blocks", layout="10") == episode.EXIT_REFUSED  # Open, practice
    assert run(tmp_path, fake_root, task="deposit_coins", layout="10") == episode.EXIT_REFUSED  # unknown
    third = Path(HELDOUT_FILES["third"])
    if third.is_file():
        held = read_cells(third)[0]
        assert run(tmp_path, fake_root, task=held.task, seed=str(held.seed), layout=str(held.layout)) == \
            episode.EXIT_REFUSED
    assert episode.main(["--root", str(tmp_path / "ws"), "--label", "r1", "--task", "deposit_coin", "--seed", "0",
                         "--layout", "10", "--gpu", "7", "--eval-root", str(fake_root), "--policy", "Fake"]) == \
        episode.EXIT_REFUSED
    bad = fake_root.parent / "bad"
    (bad / "scripts").mkdir(parents=True)
    assert episode.main(["--root", str(tmp_path / "ws"), "--label", "r1", "--task", "deposit_coin", "--seed", "0",
                         "--layout", "10", "--gpu", "3", "--eval-root", str(bad), "--policy", "Fake"]) == \
        episode.EXIT_REFUSED
    assert not (tmp_path / "ws" / "runs").exists()


def test_planner_groups_left_behind_are_stopped(tmp_path):
    cell = tmp_path / "runs" / "r1" / "ep-0123456789ab"
    (cell / "record").mkdir(parents=True)
    sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
    planner = subprocess.Popen([*sleeper, "--episode-dir", str(cell / "record")], start_new_session=True)
    other = subprocess.Popen([*sleeper, "--episode-dir", str(tmp_path / "runs" / "r1" / "ep-0123456789ac")],
                             start_new_session=True)
    try:
        time.sleep(0.3)
        groups = episode.episode_groups(cell)
        assert groups == {planner.pid}  # its own session: the group id is its pid; the other cell is not touched
        episode.stop_groups(groups, wait_s=5)
        assert planner.wait(timeout=10) is not None and other.poll() is None
    finally:
        for proc in (planner, other):
            if proc.poll() is None:
                os.killpg(proc.pid, 9)
                proc.wait(timeout=10)
