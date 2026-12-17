"""The dry run (capability level): the episode's answer and the executor's planning pass that moves nothing. The
planner asks for it from code (robot.check); the check_trajectory tool went in v1.2."""

import json
import threading
import time

import numpy as np

from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.episode import answer_checks
from worldrua.base.io_utils import read_json
from tests.conftest import publish, synthetic_observation
from tests.test_codex_rounds import FakeCodex, wait_group
from tests.test_conversations import make_agent
from tests.test_executor_reflexes import ArmBackend, descent


def test_a_dry_run_plans_and_moves_nothing():
    g, qs, goals = descent(steps=20, until_contact=False, after="close", held=30.0)
    b = ArmBackend()
    b.path_diagnostics = {"left": {"kept": True}}
    e = Executor(b)
    e.last_feedback = {"status": "complete", "executed_steps": 7}
    e.last_timing = {"kept": True}
    e._prepare = lambda group: (("left",), goals, qs)
    result = e.dry_run({"groups": [g]})
    close_steps = e._gripper_event_steps({"left": 1.0, "right": 1.0}, {"left": 0.0, "right": 1.0})
    assert result["ok"] and result["motion_steps"] == 20 and result["gripper_steps"] == close_steps
    assert result["total_steps"] == 20 + close_steps and "control_steps_remaining" not in result
    assert b.steps == 0 and b.commands == []  # no action was sent
    assert e.last_feedback == {"status": "complete", "executed_steps": 7} and e.last_timing == {"kept": True}
    assert b.path_diagnostics == {"left": {"kept": True}} and not hasattr(b, "_collision_ranges")


def test_a_dry_run_answers_with_the_refusal_a_submission_would_get():
    g, qs, goals = descent(steps=20, until_contact=False)
    e = Executor(ArmBackend())

    def refuse(group):
        raise Replan("left target [0.1, 0.2, 1.2] is not reachable with the requested orientation: no IK solution")

    e._prepare = refuse
    result = e.dry_run({"groups": [g]})
    assert not result["ok"] and "not reachable" in result["reason"] and "control_steps_remaining" not in result and e.last_feedback is None


def test_the_episode_answers_each_waiting_check_once(tmp_path):
    g, _, _ = descent()
    (tmp_path / "check_01.json").write_text(json.dumps({"groups": [g]}))
    (tmp_path / "check_02.json").write_text(json.dumps({"groups": "nonsense"}))
    calls = []

    def dry_run(plan):
        calls.append(plan)
        if not isinstance(plan["groups"], list):
            raise ValueError("groups must be a list")
        return {"ok": True, "total_steps": 33}

    assert answer_checks(tmp_path, dry_run) == 2
    assert read_json(tmp_path / "check_01.answer.json")["total_steps"] == 33
    assert "invalid plan" in read_json(tmp_path / "check_02.answer.json")["reason"]
    assert answer_checks(tmp_path, dry_run) == 0 and len(calls) == 2  # answered checks are left alone


def test_the_planner_is_offered_no_check_tool_and_no_plan_tool(episode_root):
    """v1.2: dry runs come from code (robot.check); the check_trajectory tool and plan first (submit_plan) went."""
    agent = make_agent(episode_root, 1)
    try:
        assert set(agent.mcp.tools) == {"submit_trajectory", "run_python", "view_image", "end_attempt"}
        prompt = agent.instructions()
        assert "check_trajectory" not in prompt and "submit_plan" not in prompt and "`speed`" not in prompt
        assert "robot.check" in prompt and "reachable_instead" in prompt
    finally:
        agent.mcp.stop()
        agent.sandbox.close()
