"""v1.2 (feat/lean): the three costs found in v1.1's trial episodes, removed.

1. No model request after the round's final tool call: the turn is ended before that call is answered.
2. An orientation out of reach comes back with the orientations that reach the same grasp point.
3. robot.execute takes a chain of groups and stops after the first that does not go as planned.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from worldrua.base.controller import reach
from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.protocol import frame
from worldrua.planner.codex import CodexPlanner
from tests.conftest import publish, synthetic_observation
from tests.test_codex_rounds import FakeCodex, wait_group
from tests.test_conversations import make_agent
from tests.test_executor_reflexes import ArmBackend, descent


# -- 1. the round ends without a closing request ------------------------------------------------------------------
class EndingCodex(FakeCodex):
    def __init__(self, url, script):
        super().__init__(url, script)
        self.ended = []

    def end_turn_now(self, reason="accepted_final_tool"):
        self.ended.append(len(self.seen[-1].get("results", [])) if self.seen else None)
        return True

    def run_round(self, **kwargs):
        self.seen.append({"thread": kwargs.get("thread")})
        results = []
        self.seen[-1]["results"] = results
        from tests.test_codex_rounds import mcp_call
        for name, args in self.script.pop(0):
            results.append(mcp_call(self.url, name, args))
        return super_result(self, results, kwargs.get("thread", "ephemeral"))


def super_result(codex, results, thread):
    from worldrua.planner.codex import RoundUsage, TurnResult
    return TurnResult(status="completed", usage=RoundUsage(1000, 400, 50, 20), final_message=None, tool_calls=len(results),
                      context_tokens=20000, context_window=258400, thread=thread, interrupted="accepted_final_tool")


def test_an_accepted_submission_ends_the_turn_before_it_is_answered(episode_root):
    agent = make_agent(episode_root, 1)
    try:
        bad = wait_group()
        bad["groups"][0]["duration_s"] = -1  # refused: the turn must go on so that the model can fix it
        agent.codex = EndingCodex(agent.mcp.url, [[("submit_trajectory", bad), ("submit_trajectory", wait_group())]])
        assert agent.respond(publish(episode_root, synthetic_observation("obs_00000"))) is None
        refused, accepted = agent.codex.seen[0]["results"]
        assert refused["isError"] and not accepted["isError"]
        assert agent.codex.ended == [1]  # once, while the accepted call (the second) was being answered
        text = accepted["content"][0]["text"]
        assert "The round is over." in text and "reply with one short line" not in text
        assert "reply with one short line" not in agent.instructions()
    finally:
        agent.mcp.stop()
        agent.sandbox.close()


def test_the_provider_interrupts_the_running_turn_once():
    class Turn:
        def __init__(self):
            self.interrupts = 0

        def interrupt(self):
            self.interrupts += 1

    provider = CodexPlanner.__new__(CodexPlanner)  # no codex process: only the turn bookkeeping is under test
    assert provider.end_turn_now() is False  # no turn running
    turn, state = Turn(), {"stop": None}
    provider._active = (turn, state)
    assert provider.end_turn_now() is True and state["stop"] == "accepted_final_tool" and turn.interrupts == 1
    assert provider.end_turn_now() is False and turn.interrupts == 1  # already ending: not twice


# -- 2. reachable orientations ----------------------------------------------------------------------------------
def target_for(p, r, half_jaw=0.02, behind=0.1):
    p = np.asarray(p, float)
    return {"target_points": [(p - half_jaw * r[:, 1]).tolist(), (p + half_jaw * r[:, 1]).tolist()],
            "orientation_point": (p - behind * r[:, 0]).tolist(), "contact_constraint": None}


class TiltOnly:
    """A backend whose arm reaches the point only with the tool axis tilted at least 30 degrees about the jaw axis
    from straight down."""

    def __init__(self):
        self.calls = 0

    def joints(self):
        return {"left": np.zeros(6), "right": np.zeros(6)}

    def ik_candidates(self, arm, seed, p, r):
        self.calls += 1
        down = np.array([0.0, 0.0, -1.0])
        tilt = np.degrees(np.arccos(np.clip(r[:, 0] @ down, -1, 1)))
        if tilt < 29.0:
            raise Replan(f"{arm} target {np.round(p, 3).tolist()} is not reachable with the requested orientation: no IK "
                         "solution (0.50 m from the left arm base at [-0.3, -0.45, 0.765]); change the pose")
        return [np.zeros(6)]


DOWN = np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # tool down, jaw along x


def test_an_unreachable_orientation_comes_back_with_reachable_ones():
    b = TiltOnly()
    p = [0.1, -0.1, 0.85]
    group = {"active_arms": "left", "left": target_for(p, DOWN), "right": None, "duration_s": 0,
             "grippers": {a: {"command": "keep", "width_mm": None, "when": "before"} for a in ("left", "right")}}
    reason = ("left target [0.1, -0.1, 0.85] is not reachable with the requested orientation: no IK solution "
              "(0.50 m from the left arm base at [-0.3, -0.45, 0.765]); change the pose")
    found = reach.reachable_instead(b, group, reason)
    assert 1 <= len(found) <= reach.WANTED
    for item in found:
        assert "tilt" in item["change"] and ("30" in item["change"] or "45" in item["change"])
        pts = np.asarray(item["target_points"])
        assert np.allclose(pts.mean(axis=0), p, atol=1e-3)  # the same grasp point
        center, rot = frame({"target_points": item["target_points"], "orientation_point": item["orientation_point"],
                             "contact_constraint": None})
        assert np.allclose(rot[:, 0], item["tool_axis"], atol=2e-3)
        assert np.degrees(np.arccos(np.clip(rot[:, 0] @ [0, 0, -1], -1, 1))) >= 29.0
    assert reach.reachable_instead(b, group, "inter-arm clearance 1.8 mm") == []  # other refusals: nothing searched
    assert "Reachable at the same grasp point" in reach.explain(found) and "no single turn" in reach.explain([]).lower()


def test_a_dry_run_refusal_carries_the_reachable_orientations():
    g, qs, goals = descent(steps=20, until_contact=False)
    b = ArmBackend()
    e = Executor(b)

    def refuse(group):
        raise Replan("left target [0.0, 0.0, 0.9] is not reachable with the requested orientation: no IK solution "
                     "(0.60 m from the left arm base at [-0.3, -0.45, 0.765]); change the pose, the approach or the arm")

    e._prepare = refuse
    calls = []
    b.ik_candidates = lambda arm, seed, p, r: calls.append(r) or [np.zeros(6)]  # every other orientation reaches
    result = e.dry_run({"groups": [g]})
    assert not result["ok"] and "Reachable at the same grasp point" in result["reason"]
    assert len(result["reachable_instead"]) == reach.WANTED and len(calls) == reach.WANTED
    assert "15" in result["reachable_instead"][0]["change"]  # smallest turn first


# -- 3. chains from code ----------------------------------------------------------------------------------------
@pytest.fixture
def workspace_robot(monkeypatch):
    folder = str(Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace")
    monkeypatch.syspath_prepend(folder)
    for name in ("robot", "geom", "observation_io"):
        sys.modules.pop(name, None)
    robot = importlib.import_module("robot")
    monkeypatch.setattr(robot._obs, "configure", lambda path: None)
    monkeypatch.setattr(robot._geom, "configure", lambda path: None)
    yield robot
    for name in ("robot", "geom", "observation_io"):
        sys.modules.pop(name, None)


def answers(*results):
    sent = []

    def ask(kind, group, wait_s):
        sent.append((kind, group))
        return dict(results[len(sent) - 1])
    return ask, sent


OK = {"ok": True, "outcome": "COMPLETE", "reason": None, "feedback": {}, "observation_id": "obs_1",
      "control_steps_used": 10}


def test_a_chain_runs_every_group_when_all_go_as_planned(workspace_robot):
    ask, sent = answers(OK, dict(OK, observation_id="obs_2"), dict(OK, observation_id="obs_3"))
    workspace_robot._ask = ask
    result = workspace_robot.execute([{"g": 1}, {"g": 2}, {"g": 3}])
    assert [s[1] for s in sent] == [{"g": 1}, {"g": 2}, {"g": 3}]  # one group at a time
    assert result["ok"] and result["executed"] == 3 and result["stopped_at"] is None
    assert result["observation_id"] == "obs_3" and [c["ok"] for c in result["chain"]] == [True, True, True]


def test_a_chain_stops_after_an_interruption_or_a_refusal(workspace_robot):
    interrupted = {"ok": False, "outcome": "REPLAN", "reason": "arrival mismatch",
                   "feedback": {"executed_steps": 10}, "observation_id": "obs_2"}
    ask, sent = answers(OK, interrupted, OK)
    workspace_robot._ask = ask
    result = workspace_robot.execute([{"g": 1}, {"g": 2}, {"g": 3}])
    assert len(sent) == 2 and not result["ok"] and result["stopped_at"] == 1 and "arrival mismatch" in result["reason"]
    refused = {"ok": False, "outcome": "REPLAN", "reason": "left link8 would come within 1 mm of 'box'",
               "feedback": {"executed_steps": 0, "phase": "group_precheck"}}  # refused before it moved
    ask, sent = answers(refused, OK)
    workspace_robot._ask = ask
    result = workspace_robot.execute({"groups": [{"g": 1}, {"g": 2}]})
    assert len(sent) == 1 and result["executed"] == 0 and result["stopped_at"] == 0 and "box" in result["reason"]
    ask, sent = answers(OK)
    workspace_robot._ask = ask
    single = workspace_robot.execute({"g": 1})  # one group: the plain result, as before
    assert single["ok"] and "chain" not in single
    ask, sent = answers({"ok": True, "total_steps": 9})
    workspace_robot._ask = ask
    assert workspace_robot.check([{"g": 1}, {"g": 2}])["total_steps"] == 9 and sent == [("check", [{"g": 1}])]
