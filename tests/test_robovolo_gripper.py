"""The gap and possession from the gripper's own finger reading (RoboVoLo: RoboLab's measured Robotiq finger position;
worldrua.base.body.GripperReading), and the arrival tolerance per body: RoboDojo and RoboTwin keep the wrist-image
gap (or none) and 5 mm."""

import numpy as np
import pytest

from worldrua.base import body as robot_body
from worldrua.base import gripper_gap
from worldrua.base.controller.backend import Backend
from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.observation import clean_observation
from robovolo import body as volo
from tests.test_executor_reflexes import ArmBackend, descent, executor
from tests.test_robovolo_observation import payload

DIMS = {"arm_dim": [7], "ee_dim": [1]}


def test_the_reading_becomes_the_gap_between_the_pads():
    assert volo.robotiq_gap_mm(0.0) == pytest.approx(85.0, abs=0.05)
    assert volo.robotiq_gap_mm(1.0) == pytest.approx(1.8, abs=0.1)  # the simulated empty close: pads 1.8 mm apart
    gaps = [volo.robotiq_gap_mm(r) for r in np.linspace(0, 1, 21)]
    assert all(a > b for a, b in zip(gaps, gaps[1:]))


def test_reading_state_is_holding_empty_or_unknown_when_closed_and_empty_when_open():
    kw = dict(empty_mm=6.0, holding_mm=10.0)
    assert gripper_gap.reading_state(40.0, 0.0, **kw)["possession"] == "holding"
    assert gripper_gap.reading_state(3.0, 0.0, **kw)["possession"] == "empty"
    assert gripper_gap.reading_state(8.0, 0.0, **kw)["possession"] == "unknown"
    assert gripper_gap.reading_state(85.0, 85.0, **kw)["possession"] == "empty"
    assert gripper_gap.reading_state(None, 0.0, **kw)["possession"] == "unknown"
    assert gripper_gap.event_text(1.0, 0.0, 0.0, gripper_gap.reading_state(3.0, 0.0, **kw)).startswith("closed empty")


def backend(reading=0.0):
    clean = clean_observation(payload(reading=reading), DIMS, volo.CAMERAS, ("right",))
    return Backend(clean, body=volo.FRANKA_ROBOTIQ_BODY)


def feed(b, readings, echo):
    for value in readings:
        b.update(clean_observation(payload(reading=value, echo=echo), DIMS, volo.CAMERAS, ("right",)))


def test_the_backend_reads_possession_from_the_median_of_the_last_readings():
    previous = robot_body.use(volo.FRANKA_ROBOTIQ_BODY)
    try:
        b = backend()
        assert b.measured_grippers()["right"]["possession"] == "empty"  # open
        b.cmd_g = {"right": 0.0}  # commanded closed
        feed(b, [0.57, 0.58, 0.55, 0.62, 0.57], echo=0.0)  # closed on something about 40 mm wide
        held = b.measured_grippers()["right"]
        assert held["possession"] == "holding" and held["measured_gap_mm"] == pytest.approx(40.0, abs=1.5)
        feed(b, [1.0], echo=0.0)  # the thing leaves the fingers: one reading of three is not yet a majority
        assert b.measured_grippers()["right"]["possession"] == "holding"
        feed(b, [0.97], echo=0.0)
        assert b.measured_grippers()["right"]["possession"] == "empty"
        feed(b, [0.94, 1.0, 1.0, 0.96, 0.99], echo=0.0)  # a closed empty hand with the benchmark's noise
        assert b.measured_grippers()["right"]["possession"] == "empty"
    finally:
        robot_body.use(previous)


def test_robodojo_keeps_the_wrist_image_and_five_millimetres():
    assert robot_body.ROBODOJO_X5.gripper_reading is None and robot_body.ROBODOJO_X5.measures_gap
    assert robot_body.ROBODOJO_X5.arrival_tolerance_m == pytest.approx(0.005)
    assert volo.FRANKA_ROBOTIQ_BODY.arrival_tolerance_m == pytest.approx(0.010)
    from robotwin.body import ROBOTWIN_X5

    assert ROBOTWIN_X5.gripper_reading is None and ROBOTWIN_X5.arrival_tolerance_m == pytest.approx(0.005)


class ShortBackend(ArmBackend):
    """The left arm ends its move 7 mm short of the target (a hand that sags with its load)."""

    def __init__(self, tolerance_m):
        super().__init__()
        self.arrival_tolerance_m = tolerance_m

    def fk(self, arm, q):
        p, r = super().fk(arm, q)
        return p + np.array([0.0, 0.0, 0.007]), r


def test_the_arrival_tolerance_is_the_bodys():
    g, qs, goals = descent(until_contact=False, after="close", held=30.0)
    with pytest.raises(Replan, match="arrival mismatch"):
        executor(ShortBackend(0.005), qs, goals).execute_group(g)
    g, qs, goals = descent(until_contact=False, after="close", held=30.0)
    b = ShortBackend(0.010)
    e = executor(b, qs, goals)
    e.execute_group(g)
    assert e.last_feedback["status"] == "complete" and b.commands[-1][1]["left"] == 0.0  # the close ran
