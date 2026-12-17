"""Executor execution invariants after reverting rollout-tuned reflexes (offline, on a scripted backend)."""

import numpy as np
import pytest

from worldrua.base.controller import executor as ex
from worldrua.base.controller import motion
from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.protocol import ContractError, validate_plan

ARMS = ("left", "right")
STEP_RAD = 0.003
REACH_M = 0.4


class ArmBackend:
    """Joints follow the command; from ``blocked_after`` steps on the left arm does not move any further."""

    def __init__(self, blocked_after=None, measured=None):
        self.control_dt = 0.04
        self.cmd = {"left": 1.0, "right": 1.0}
        self.q = {a: np.zeros(6) for a in ARMS}
        self.last = {a: np.zeros(6) for a in ARMS}
        self.steps = 0
        self.blocked_after = blocked_after
        self.measured = list(measured or [])
        self.commands = []
        self.step_phase = "initial"

    def gripper_commands(self):
        return dict(self.cmd)

    def joints(self):
        return {a: self.q[a].copy() for a in ARMS}

    def step(self, q, g):
        self.steps += 1
        for a in ARMS:
            target = np.asarray(q[a], float)
            if a == "left" and self.blocked_after is not None and self.steps > self.blocked_after:
                pass
            else:
                self.q[a] = target - 0.14 * (target - self.last[a])
            self.last[a] = target
        self.cmd = dict(g)
        self.commands.append((self.steps, dict(g)))

    def ended(self):
        return False

    def sim_time(self):
        return self.steps * self.control_dt

    def validate_pair(self, q):
        pass

    def hold_current(self):
        pass

    def fk(self, arm, q):
        return np.array([0.0, 0.0, 1.0 - REACH_M * float(np.asarray(q)[0])]), np.eye(3)

    def pose(self, arm):
        return self.fk(arm, self.q[arm])

    def measured_grippers(self):
        state = self.measured[min(self.steps, len(self.measured) - 1)] if self.measured else {}
        return {a: dict(state.get(a) or {"possession": "unknown", "measured_gap_mm": None, "fingers_at_command": None,
                                         "possession_basis": "scripted"}) for a in ARMS}


EMPTY = {"possession": "empty", "measured_gap_mm": 0.8, "fingers_at_command": True, "possession_basis": "scripted"}


def target():
    return {"target_points": [[0.0, -0.02, 0.9], [0.0, 0.02, 0.9]], "orientation_point": [0.0, 0.0, 1.0],
            "contact_constraint": None}


def descent(steps=30, until_contact=False, after="keep", held=None, active="left"):
    """A group that lowers the left arm by ``steps`` increments, and its executor inputs."""
    grip = {"command": after, "when": "after", "width_mm": None}
    if held is not None:
        grip["held_width_mm"] = held
    g = {"active_arms": active, "left": target(), "right": None, "duration_s": 0.0,
         "grippers": {"left": grip, "right": {"command": "keep", "when": "before", "width_mm": None}}}
    qs = [{"left": np.r_[STEP_RAD * k, np.zeros(5)], "right": np.zeros(6)} for k in range(1, steps + 1)]
    goals = {"left": (np.array([0.0, 0.0, 1.0 - REACH_M * STEP_RAD * steps]), np.eye(3))}
    return g, qs, goals


def executor(backend, qs, goals):
    e = Executor(backend)
    e.last_timing = {}
    e._prepare = lambda group: (("left",), goals, qs)
    return e


def test_an_arm_that_reaches_its_target_runs_its_after_motion_gripper():
    g, qs, goals = descent(after="close", held=30.0)
    b = ArmBackend()
    e = executor(b, qs, goals)
    e.execute_group(g)
    assert e.last_feedback["status"] == "complete"
    assert b.commands[-1][1]["left"] == 0.0


def test_an_arm_held_back_raises_arrival_mismatch_and_cancels_after_gripper():
    g, qs, goals = descent(after="close", held=30.0)
    b = ArmBackend(blocked_after=10)
    e = executor(b, qs, goals)
    with pytest.raises(Replan, match="arrival mismatch"):
        e.execute_group(g)
    assert b.commands[-1][1]["left"] == 1.0  # after-motion close cancelled
    assert b.steps == len(qs) + ex.CONVERGE_STALL_STEPS


def test_until_contact_is_not_in_the_protocol():
    bad = dict(target(), until_contact=True)
    with pytest.raises(ContractError, match="until_contact"):
        validate_plan({"groups": [{"active_arms": "left", "left": bad, "right": None, "duration_s": 0.0,
                                   "grippers": {a: {"command": "keep", "when": "before", "width_mm": None}
                                                for a in ARMS}}]})


def test_two_group_plans_are_gated_by_the_checkpoint_reviewer_only():
    first, qs, goals = descent(steps=10, after="close", held=30.0)
    first.update(checkpoint=True, expectation="the block is between the closed fingers")
    second = {"active_arms": "none", "left": None, "right": None, "duration_s": 0.2,
              "grippers": {a: {"command": "keep", "when": "before", "width_mm": None} for a in ARMS}}
    b = ArmBackend(measured=[{"left": EMPTY}] * 80)
    e = Executor(b)
    e.last_timing = {}
    e._prepare = (lambda group: (("left",), goals, qs)
                  if group["active_arms"] == "left" else ((), {}, [{a: b.joints()[a] for a in ARMS}] * 5))
    reviews = []
    outcome = e.execute({"groups": [first, second]},
                        lambda *a: reviews.append(a) or {"decision": "REPLAN", "reason": "hand closed empty"})
    assert outcome == "REPLAN" and len(reviews) == 1 and "checkpoint: hand closed empty" in e.last_replan


def test_the_joint_speed_cap_is_derived_from_the_actuator_velocity_limit():
    assert motion.ACTUATOR_VELOCITY_LIMIT_RAD_S == 5.0
    assert motion.JOINT_SPEED_RAD_S == 4.0
    assert ex.execution_limits()["joint_speed_rad_s"] == 4.0
