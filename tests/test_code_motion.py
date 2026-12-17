"""Motion from code (capability level): the workspace's robot.execute / robot.check, the planner's bridge, the
episode's execution of the asked group with a snapshot observation, and the scripted provider."""

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from worldrua.base import calibration as calib
from worldrua.base.controller.executor import Replan, StopExecution
from worldrua.base.episode import Episode, answer_checks, encode_jpeg, publish_manifest
from worldrua.base.io_utils import atomic, read_json
from worldrua.planner import sandbox as sandbox_module
from worldrua.planner.agent import Agent
from worldrua.planner.sandbox import Sandbox
from tests.conftest import publish, synthetic_observation
from tests.test_codex_rounds import FakeCodex, wait_group
from tests.test_executor_reflexes import descent


def make_agent(root, **config):
    a = Agent(root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable, "sandbox_memory_mib": 2048,
                     "max_turn_retries": 1, "checkpoint_reviewer": "judge", "judge_url": None, **config})
    a.sandbox.execute("print('SANDBOX_READY')", root / "planner" / "preflight", time.time() + 60)
    a.mcp.start()
    return a


def write_snapshot(root: Path, obs_id: str, request: dict):
    """What the episode publishes after a group executed from code: an observation folder, no new request."""
    obs = synthetic_observation(obs_id)
    obs["last_execution"] = {"status": "complete", "executed_steps": 9}
    folder = root / "observations" / obs_id
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for camera in calib.CAMERAS:
        (folder / f"{camera}.jpg").write_bytes(encode_jpeg(rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)))
    atomic(folder / "observation.json", obs)
    snap = {"run_id": request["run_id"], "observation_id": obs_id, "request_id": request["request_id"], "kind": "snapshot"}
    publish_manifest(folder, snap, {"sim_time_s": 0.4})


class FakeEpisodeSide(threading.Thread):
    """Plays the policy process: answers checks and executes (records) the groups asked from code."""

    def __init__(self, root: Path, request: dict):
        super().__init__(daemon=True)
        self.root, self.request, self.executed, self.halt = root, request, [], threading.Event()

    def run(self):
        folder = self.root / "observations" / self.request["observation_id"]
        while not self.halt.is_set():
            answer_checks(folder, lambda plan: {"ok": True, "total_steps": 17})
            for query in sorted(folder.glob("exec_[0-9][0-9].json")):
                answer = query.with_name(query.stem + ".answer.json")
                if answer.exists() or read_json(query) is None:
                    continue
                self.executed.append(read_json(query))
                obs_id = f"obs_{len(self.executed):05d}"
                write_snapshot(self.root, obs_id, self.request)
                atomic(answer, {"ok": True, "outcome": "COMPLETE", "reason": None, "feedback": {"status": "complete"},
                                "observation_id": obs_id, "control_steps_used": 9 * len(self.executed)})
            time.sleep(0.02)


CODE = """
group = %s
print('check', robot.check(group)['total_steps'])
first = robot.execute(group)
print('first', first['ok'], first['observation_id'], obs.state()['observation_id'], obs.state()['last_execution']['executed_steps'])
group['duration_s'] = float(np.float64(0.25))   # numpy values are accepted
second = robot.execute(group)
print('second', second['outcome'], second['control_steps_used'], obs.image('cam_head').shape)
"""


def test_code_executes_groups_and_goes_on_from_the_new_observation(episode_root):
    agent = make_agent(episode_root, code_motion=True)
    req = publish(episode_root, synthetic_observation("obs_00000"))
    side = FakeEpisodeSide(episode_root, req)
    side.start()
    try:
        group = wait_group()["groups"][0]
        # a request left behind by an earlier call must never run
        (agent.sandbox.work / "robot").mkdir(exist_ok=True)
        atomic(agent.sandbox.work / "robot" / "req_00000000000000000001.json", {"kind": "execute", "groups": [group], "token": "old"})
        agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": CODE % json.dumps(group)}),
                                                 ("submit_trajectory", wait_group("did two moves from code"))]])
        assert agent.respond(req) is None
        text = agent.codex.seen[0]["results"][0]["content"][0]["text"]
        assert "check 17" in text and "first True obs_00001 obs_00001 9" in text
        assert "second COMPLETE 18 (480, 640, 3)" in text
        assert len(side.executed) == 2 and side.executed[1]["groups"][0]["duration_s"] == 0.25
        assert read_json(agent.sandbox.work / "robot" / "ans_00000000000000000001.json")["reason"].startswith("stale")
        record = read_json(episode_root / "rounds" / "001" / "round.json")
        assert [(e["index"], e["ok"], e["observation_id"]) for e in record["executions"]] == [(1, True, "obs_00001"),
                                                                                          (2, True, "obs_00002")]
        assert record["code_checks"] == 1 and record["status"] == "submitted"
        assert not (agent.sandbox.work / "robot" / "call.json").exists()  # robot access ends with the call
        assert "## Acting from code" in agent.instructions()
    finally:
        side.halt.set()
        side.join(timeout=2)
        agent.mcp.stop()
        agent.sandbox.close()


def test_without_the_switch_the_workspace_has_no_robot_access(episode_root):
    agent = make_agent(episode_root)
    try:
        agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": "robot.execute(%s)" % json.dumps(wait_group()["groups"][0])}),
                                                 ("submit_trajectory", wait_group())]])
        agent.respond(publish(episode_root, synthetic_observation("obs_00000")))
        result = agent.codex.seen[0]["results"][0]
        assert result["isError"] and "robot access is not available" in result["content"][0]["text"]
        assert "## Acting from code" not in agent.instructions()
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


def test_time_spent_on_robot_requests_does_not_count_as_calculation(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_module, "EXECUTION_LIMIT_S", 0.6)
    box = Sandbox(tmp_path / "box", sys.executable, memory_limit_mib=2048)
    try:
        out = box.execute("import time\ntime.sleep(1.5)\nprint('done')", tmp_path / "log1", time.time() + 30)
        assert "done" not in out and box.last_result["returncode"] == 124  # over the limit: stopped
        flag = box.work / "started.flag"

        def grant():  # the bridge served a robot request of the running call
            while not flag.exists():
                time.sleep(0.01)
            box.allowance_s = 3.0

        threading.Thread(target=grant, daemon=True).start()
        out = box.execute("import time\nopen('started.flag', 'w').close()\ntime.sleep(1.5)\nprint('done')",
                          tmp_path / "log2", time.time() + 30)
        assert "done" in out and box.last_result["returncode"] == 0
        assert box.allowance_s == 3.0
        out = box.execute("print('next call starts without the allowance')", tmp_path / "log3", time.time() + 30)
        assert box.allowance_s == 0.0 and "next call" in out
    finally:
        box.close()


class StubExecutor:
    def __init__(self, outcomes):
        self.outcomes, self.last_feedback, self.last_replan, self.seen = list(outcomes), None, None, []

    def execute(self, plan, checkpoint):
        assert checkpoint is None
        self.seen.append(plan)
        outcome = self.outcomes.pop(0)
        if outcome == "STOP":
            raise StopExecution("episode_wall_limit")
        self.last_feedback = {"status": "complete" if outcome == "COMPLETE" else "replan",
                              "plan_step_cost": {"executed": 30, "motion": 20, "gripper_and_settling": 10}}
        self.last_replan = None if outcome == "COMPLETE" else "arrival mismatch; after-arrival gripper commands cancelled"
        return outcome


def stub_episode(tmp_path, outcomes):
    records, published = [], []
    backend = SimpleNamespace(steps=100, held_width_mm={"left": None, "right": None},
                              gripper_commands=lambda: {"left": 1.0, "right": 1.0},
                              budget_state=lambda: {"control_steps_used": backend.steps})

    def publish_snapshot(kind, within=None):
        published.append((kind, within["request_id"]))
        return tmp_path, {"observation_id": f"obs_{len(published):05d}"}

    stub = SimpleNamespace(b=backend, executor=StubExecutor(outcomes), plan_no=4, notice="", trace=lambda event: None,
                           step_use={k: 0 for k in ("motion", "motion_added_by_duration_s", "waits", "convergence",
                                                    "gripper_and_settling", "in_interrupted_plans")},
                           record=SimpleNamespace(execution=lambda round_no, value: records.append((round_no, value))),
                           publish=publish_snapshot, _grippers_measured=lambda: None)
    stub._account = lambda outcome: Episode._account(stub, outcome)
    stub._execution_record = lambda *a, **k: Episode._execution_record(stub, *a, **k)
    return stub, records, published


def test_the_episode_executes_what_the_code_asked_and_publishes_a_snapshot(tmp_path):
    g, _, _ = descent(until_contact=False)
    atomic(tmp_path / "exec_01.json", {"groups": [g]})
    atomic(tmp_path / "exec_02.json", {"groups": [g, g]})  # two groups are not taken from code
    atomic(tmp_path / "exec_03.json", {"groups": [g]})
    stub, records, published = stub_episode(tmp_path, ["COMPLETE", "REPLAN"])
    req = {"request_id": "r-1", "deadline": time.time() + 60}
    assert Episode.answer_execs(stub, tmp_path, req) == 3
    first, second, third = (read_json(tmp_path / f"exec_0{i}.answer.json") for i in (1, 2, 3))
    assert first["ok"] and first["outcome"] == "COMPLETE" and first["observation_id"] == "obs_00001"
    assert not second["ok"] and second["outcome"] == "REJECTED" and "one group at a time" in second["reason"]
    assert not third["ok"] and third["outcome"] == "REPLAN" and "arrival mismatch" in third["reason"]
    assert len(stub.executor.seen) == 2 and published == [("snapshot", "r-1")] * 3
    assert [(r, v["source"], v["outcome"]) for r, v in records] == [(5, "code", "COMPLETE"), (5, "code", None), (5, "code", "REPLAN")]
    assert stub.step_use["motion"] == 40 and stub.step_use["in_interrupted_plans"] == 30
    assert Episode.answer_execs(stub, tmp_path, req) == 0  # nothing is executed twice


def test_an_execution_that_ends_the_episode_is_not_swallowed(tmp_path):
    g, _, _ = descent(until_contact=False)
    atomic(tmp_path / "exec_01.json", {"groups": [g]})
    stub, _, _ = stub_episode(tmp_path, ["STOP"])
    with pytest.raises(StopExecution):
        Episode.answer_execs(stub, tmp_path, {"request_id": "r-1", "deadline": time.time() + 60})


def test_the_scripted_provider_plays_tool_calls_and_then_stops_the_planning(episode_root):
    # The stand-in for the model is a development tool of the repository; the XPolicyLab submission leaves it out.
    ScriptedCodex = pytest.importorskip("worldrua.planner.scripted").ScriptedCodex
    agent = make_agent(episode_root)
    try:
        script = [[["run_python", {"code": "print(6 * 7)"}], ["submit_trajectory", wait_group("scripted")]]]
        (episode_root / "script.json").write_text(json.dumps(script))
        agent.codex = ScriptedCodex.from_file(agent.mcp.url, episode_root / "script.json")
        assert agent.respond(publish(episode_root, synthetic_observation("obs_00000"))) is None
        assert read_json(episode_root / "observations" / "obs_00000" / "reply.json")["payload"]["memory"] == "scripted"
        events = (episode_root / "rounds" / "001" / "codex_events.jsonl").read_text()
        assert "42" in events and "scripted/toolResult" in events
        second = agent.respond(publish(episode_root, synthetic_observation("obs_00001"), round_no=2))
        assert second["tool"] == "harness_stop" and "script is finished" in second["reason"]
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


DRAW = """
arm = obs.state()['state']['left']
t = geom.target_from_state(arm)
t = geom.translate_points(t, [0, 0, -0.02])
m = geom.draw('cam_head', 'marks/a.png', points=[('grasp', arm['grasp_point']), [0.0, 0.0, 50.0]], targets=[t],
              lines=[[arm['grasp_point'], [0.0, 0.0, 0.8]]])
print(m['path'], len(m['drawn']), m['behind_camera'], m['size_wh'])
u, v = m['drawn'][0]['pixel']
c = geom.draw('cam_head', 'marks/b.png', points=[arm['grasp_point']], box=[int(u) - 40, int(v) - 40, int(u) + 40, int(v) + 40])
print(c['size_wh'], c['original_pixel_offset_xy'] == [int(u) - 40, int(v) - 40])
from PIL import Image
import numpy as np
print('changed', int((np.asarray(Image.open('marks/a.png')) != obs.image('cam_head')).any()))
"""


def test_marks_are_drawn_where_the_camera_sees_the_world_points(episode_root):
    agent = make_agent(episode_root)
    try:
        agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": DRAW, "return_images": ["marks/a.png"]}),
                                                 ("submit_trajectory", wait_group())]])
        agent.respond(publish(episode_root, synthetic_observation("obs_00000")))
        result = agent.codex.seen[0]["results"][0]
        text = result["content"][0]["text"]
        assert not result["isError"], text
        assert "marks/a.png 3 1 [640, 480]" in text  # the grasp point and the target's two fingers; one point behind the camera
        assert "[80, 80] True" in text and "changed 1" in text
        assert any(block.get("type") == "image" for block in result["content"])
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


def test_code_calls_never_overlap_and_codex_waits_long_enough_for_motion(episode_root):
    from worldrua.planner import agent as agent_module
    from worldrua.planner.codex import config_overrides

    assert "mcp_servers.worldrua.tool_timeout_sec=180" in config_overrides("http://127.0.0.1:1/mcp", None)
    long_wait = config_overrides("http://127.0.0.1:1/mcp", None, tool_timeout_s=agent_module.CODE_MOTION_TOOL_TIMEOUT_S)
    assert "mcp_servers.worldrua.tool_timeout_sec=660" in long_wait
    assert agent_module.CODE_MOTION_CALL_LIMIT_S < agent_module.CODE_MOTION_TOOL_TIMEOUT_S
    agent = make_agent(episode_root, code_motion=True)
    try:
        agent.round = agent_module.RoundState(req=publish(episode_root, synthetic_observation("obs_00000")), number=1,
                                              folder=episode_root / "rounds" / "001")
        agent._python_lock.acquire()  # a call that is still executing motion
        blocks, failed = agent._tool_run_python({"code": "print('second call')"})
        assert failed and "still running" in blocks[0]["text"]
        agent._python_lock.release()
        blocks, failed = agent._tool_run_python({"code": "print('second call')"})
        assert not failed and "second call" in blocks[0]["text"]
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


def test_a_refused_execution_still_has_every_documented_field(episode_root):
    """Planner code read r['feedback'] and r['control_steps_used'] of a refused group and failed with KeyError
    when documented fields were missing."""
    agent = make_agent(episode_root, code_motion=True)
    req = publish(episode_root, synthetic_observation("obs_00000"))
    side = FakeEpisodeSide(episode_root, req)
    side.start()
    try:
        code = ("r = robot.execute({'active_arms': 'nonsense'})\n"
                "print('refused', r['ok'], r['outcome'], r['feedback'], r['observation_id'], r['control_steps_used'])\n"
                "print('why', r['reason'][:13])\n")
        agent.codex = FakeCodex(agent.mcp.url, [[("run_python", {"code": code}),
                                                 ("submit_trajectory", wait_group("a refused group from code"))]])
        assert agent.respond(req) is None
        text = agent.codex.seen[0]["results"][0]["content"][0]["text"]
        assert "refused False REJECTED {} obs_00000 0" in text and "why invalid group" in text
        assert side.executed == []
    finally:
        side.halt.set()
        side.join(timeout=2)
        agent.mcp.stop()
        agent.sandbox.close()


def test_the_planner_never_uses_the_machines_default_login(episode_root, monkeypatch):
    """No codex home and no script: the planner stops before any codex process exists."""
    started = []
    monkeypatch.setattr("worldrua.planner.agent.CodexPlanner", lambda **kwargs: started.append(kwargs))
    agent = Agent(episode_root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable,
                                 "sandbox_memory_mib": 2048, "codex_home": None, "codex_script": None})
    with pytest.raises(RuntimeError, match="never uses this machine's default login"):
        agent.run()
    assert started == []
