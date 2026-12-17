"""How an episode's end is classified in the record (finish / end_attempt / budget / error)."""

import json

from worldrua.base.episode import Episode
from tests.conftest import LEFT_EE, RIGHT_EE


class FakeBackend:
    def __init__(self, steps, sent):
        self.steps, self.actions_sent = steps, sent
        self.raw = {"instruction": "Stack the three bowls together.",
                    "state": {"left_ee_pose": LEFT_EE, "right_ee_pose": RIGHT_EE}}
        self.step_phase, self.on_step_acknowledged = "initial", lambda: None
        self.held_width_mm = {"left": None, "right": None}

    def sim_time(self):
        return self.steps * 0.04

    def budget_state(self):
        return {"control_steps_used": self.steps}

    def ended(self):
        return False

    def gripper_commands(self):
        return {"left": 1.0, "right": 1.0}


def ended_as(tmp_path, name, reason, steps, sent):
    episode = Episode(FakeBackend(steps, sent), tmp_path / name, {"task_name": "stack_bowls", "seed": 0})
    episode.write_end(reason, final=True)
    episode.log.close()
    return json.loads((tmp_path / name / "episode.json").read_text())


def test_the_client_closing_is_always_a_finish_without_any_step_limit_on_the_policy_side(tmp_path):
    value = ended_as(tmp_path, "a", "client_closed", 499, 500)
    assert value["end"] == "finish" and value["control_actions_sent"] == 500 and value["status"] == "final"
    assert "control_step_limit" not in value["budgets"]


def test_other_stops_map_as_documented(tmp_path):
    assert ended_as(tmp_path, "b", "client_closed", 541, 542)["end"] == "finish"
    assert ended_as(tmp_path, "c", "abandoned", 100, 100)["end"] == "end_attempt"
    assert ended_as(tmp_path, "d", "planning_round_limit", 300, 300)["end"] == "budget"
    assert ended_as(tmp_path, "e", "planner_token_budget", 300, 300)["end"] == "budget"
    assert ended_as(tmp_path, "f", "planner_exited", 0, 0)["end"] == "error"


def test_the_hold_after_the_last_round_keeps_feeding_the_evaluator_when_the_limits_refuse_the_measured_joints(tmp_path):
    """If a measured joint slightly exceeds a URDF bound (e.g. joint6 past 3.14 rad), post-planning hold clips to
    the bound rather than raising and leaving the evaluator waiting."""
    import numpy as np

    from worldrua.base.controller.executor import Replan
    from worldrua.base.controller.joint_limits import JointLimits

    class Resting(FakeBackend):
        def __init__(self):
            super().__init__(steps=275, sent=275)
            self.joint_limits = {a: JointLimits.from_urdf([f"joint{i}" for i in range(1, 7)]) for a in ("left", "right")}
            self.commands = []

        def ended(self):
            return self.steps >= 300

        def joints(self):
            return {"left": np.zeros(6), "right": np.array([0.0063, 1.862, 0.2627, 1.85, -0.7507, 3.15])}

        def step(self, q, g):
            for a in q:
                self.joint_limits[a].validate(q[a])
            self.commands.append({a: np.asarray(q[a]).copy() for a in q})
            self.steps += 1

    b = Resting()
    episode = Episode(b, tmp_path / "hold", {"task_name": "some_task", "seed": 1})
    episode.hold_until_closed()
    episode.log.close()
    assert b.steps == 300 and len(b.commands) == 25  # held to the evaluator's last step
    assert all(c["right"][5] == 3.14 for c in b.commands)  # at the nearest legal position
    events = [json.loads(line)["event"] for line in (tmp_path / "hold" / "execution.jsonl").read_text().splitlines()]
    assert events.count("hold_refused") == 25
    try:
        b.joint_limits["right"].validate(b.joints()["right"])
    except Replan:
        pass
    else:
        raise AssertionError("the fixture must sit outside the limits")
