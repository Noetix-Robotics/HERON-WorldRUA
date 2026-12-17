"""Control-step use of the executor: gripper ramps and the convergence hold (offline, a scripted backend)."""

import math

import numpy as np

from worldrua.base.controller import executor as ex
from worldrua.base.controller.executor import Executor


class ScriptedBackend:
    """Joint/gripper commands are recorded; the end-effector pose follows a scripted error sequence."""

    def __init__(self, errors_mm=None, gripper=None):
        self.control_dt = 0.04
        self.cmd = dict(gripper or {"left": 1.0, "right": 1.0})
        self.held_width_mm = {"left": None, "right": None}
        self.steps = 0
        self.errors_mm = list(errors_mm or [0.0])
        self.commands = []
        self.step_phase = "initial"

    def gripper_commands(self):
        return dict(self.cmd)

    def joints(self):
        return {"left": np.zeros(6), "right": np.zeros(6)}

    def step(self, q, g):
        self.cmd = dict(g)
        self.commands.append(dict(g))
        self.steps += 1

    def ended(self):
        return False

    def sim_time(self):
        return self.steps * self.control_dt

    def validate_pair(self, q):
        pass

    def pose(self, arm):
        error = self.errors_mm[min(self.steps, len(self.errors_mm) - 1)] / 1000.0
        return np.array([error, 0.0, 0.0]), np.eye(3)


GOAL = {"left": (np.zeros(3), np.eye(3))}


def group(left="keep", right="keep", when="before", width=None, active="none"):
    return {"active_arms": active, "left": None, "right": None, "duration_s": 0.04,
            "grippers": {"left": {"command": left, "when": when, "width_mm": width},
                         "right": {"command": right, "when": when, "width_mm": None}}}


def run_event(start, g, when="before"):
    b = ScriptedBackend(gripper=start)
    e = Executor(b)
    e.last_feedback = {"gripper_events": [], "phase": "motion", "executed_steps": 0}
    budget = e._gripper_event_steps(dict(start), e._gripper_targets(g, when, dict(start)))
    e._grippers(g, when)
    return b, budget


def test_closing_keeps_its_ramp_and_settle():
    b, budget = run_event({"left": 1.0, "right": 1.0}, group(left="close"))
    assert b.steps == budget == math.ceil(1 / ex.GRIPPER_COMMAND_STEP) + ex.GRIPPER_CLOSE_SETTLE_STEPS == 13
    assert all(abs(c["left"] - (1 - k / 7)) < 1e-9 for k, c in enumerate(b.commands[:7], 1))


def test_opening_ramps_twice_as_fast_and_uses_open_settle():
    b, budget = run_event({"left": 0.0, "right": 1.0}, group(left="open"))
    assert b.steps == budget == math.ceil(1 / ex.GRIPPER_WIDEN_STEP) + ex.GRIPPER_SETTLE_STEPS == 6
    assert b.commands[-1]["left"] == 1.0 and b.commands[3]["left"] == 1.0


def test_a_mixed_event_ramps_widen_in_four_steps_and_narrow_in_seven():
    b, budget = run_event({"left": 0.0, "right": 1.0}, group(left="open", right="close"))
    assert b.steps == budget == 7 + ex.GRIPPER_CLOSE_SETTLE_STEPS
    assert abs(b.commands[3]["left"] - 1.0) < 1e-9 and abs(b.commands[3]["right"] - (1 - 4 / 7)) < 1e-9


def test_a_no_op_gripper_command_costs_nothing():
    b, budget = run_event({"left": 1.0, "right": 1.0}, group(left="open"))
    assert b.steps == budget == 0


def run_convergence(errors_mm):
    b = ScriptedBackend(errors_mm=errors_mm)
    e = Executor(b)
    g = {"active_arms": "left",
         "left": {"target_points": [[0.0, -0.02, 0.0], [0.0, 0.02, 0.0]], "orientation_point": [0.0, 0.0, 0.1],
                  "contact_constraint": None},
         "right": None, "duration_s": 0.0,
         "grippers": {a: {"command": "keep", "when": "before", "width_mm": None} for a in ("left", "right")}}
    e.last_timing = {}
    e._prepare = lambda grp: (("left",), GOAL, [{"left": np.zeros(6), "right": np.zeros(6)}])
    e.execute_group(g)
    return e._group_cost.get("convergence_steps", 0), b.steps


def test_an_arrived_arm_needs_no_hold():
    conv, total = run_convergence([1.0, 1.0])
    assert conv == 0 and total == 1


def test_an_approaching_arm_is_held_until_it_arrives_or_stalls():
    conv, total = run_convergence([10.0, 8.0, 6.0, 4.5, 3.4, 2.6])
    assert conv == 4 and total == 5
    conv_stall, total_stall = run_convergence([4.5] * 30)  # stationary at 4.5 mm stops after 2 stalled steps
    assert conv_stall == ex.CONVERGE_STALL_STEPS == 2 and total_stall == 3
    conv_cap, total_cap = run_convergence([7.0 - 0.25 * i for i in range(30)])  # steady 0.25 mm/step hits 12-step cap at 3.75 mm
    assert conv_cap == ex.CONVERGE_MAX_STEPS == 12 and total_cap == 13
