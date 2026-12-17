"""An arm whose position control trails the command (RoboLab's Franka: a soft PD, about 0.18 s): the tracking check
allows for the lag the commanded speed explains (the body's tracking_lag_s), so a fast free move is not a
"tracking deviation"; RoboDojo's ARX X5 has zero tracking_lag_s."""

import math

import numpy as np
import pytest

from worldrua.base.controller.executor import Replan
from robovolo.body import FRANKA_ROBOTIQ_BODY, TRACKING_LAG_S
from tests.test_executor_reflexes import ArmBackend, descent, executor

DT = 1.0 / 15


class LaggingBackend(ArmBackend):
    """First-order lag: each step the joints close 1 - exp(-dt / lag) of their distance to the command."""

    def __init__(self, lag_s=TRACKING_LAG_S, allowance_s=TRACKING_LAG_S, blocked_after=None):
        super().__init__(blocked_after=blocked_after)
        self.control_dt, self.tracking_lag_s = DT, allowance_s
        self.gain = 1.0 - math.exp(-DT / lag_s)

    def step(self, q, g):
        self.steps += 1
        for a in self.q:
            target = np.asarray(q[a], float)
            if not (a == "left" and self.blocked_after is not None and self.steps > self.blocked_after):
                self.q[a] = self.q[a] + self.gain * (target - self.q[a])
            self.last[a] = target
        self.cmd = dict(g)
        self.commands.append((self.steps, dict(g)))


def fast_move(step=0.12, steps=12):
    g, _, _ = descent(steps=steps)
    qs = [{"left": np.r_[step * k, np.zeros(5)], "right": np.zeros(6)} for k in range(1, steps + 1)]
    goals = {"left": (np.array([0.0, 0.0, 1.0 - 0.4 * step * steps]), np.eye(3))}
    return g, qs, goals


def test_the_body_declares_the_lag_and_robodojos_has_none():
    from worldrua.base import body

    assert FRANKA_ROBOTIQ_BODY.tracking_lag_s == pytest.approx(0.18) and body.ROBODOJO_X5.tracking_lag_s == 0.0


def test_a_fast_free_move_of_a_lagging_arm_is_not_a_tracking_deviation():
    g, qs, goals = fast_move()
    b = LaggingBackend()
    executor(b, qs, goals).execute_group(g)
    assert b.steps >= len(qs)
    # without the allowance the same arm trips the 0.2 rad rule
    g, qs, goals = fast_move()
    with pytest.raises(Replan, match="tracking deviation"):
        executor(LaggingBackend(allowance_s=0.0), qs, goals).execute_group(g)
