"""The finger gap measured from a wrist image, and possession (worldrua.base.gripper_gap), on saved frames."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from worldrua.base import gripper_gap as gg
from worldrua.base.controller import executor as ex
from worldrua.base.controller.executor import Executor
from worldrua.base.controller.robot_geometry import jaw_gap_mm

FIXTURES = Path(__file__).parent / "fixtures" / "wrist"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
MESHES = Path("/mnt/sqh/workspace/RoboDojo/third_party/curobo/robot/x5_v2/meshes")


def frame(name):
    return np.asarray(Image.open(FIXTURES / f"{name}.jpg").convert("RGB"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_saved_frames_give_the_labelled_possession(name):
    expected = EXPECTED[name]
    state = gg.arm_state(frame(name), expected["commanded_gap_mm"])
    assert state["possession"] == expected["possession"], state["possession_basis"]
    if expected["gap_mm"] is None:
        assert state["measured_gap_mm"] is None
    else:
        assert state["measured_gap_mm"] == pytest.approx(expected["gap_mm"], abs=0.6)


@pytest.mark.parametrize("name,gap", [("free_open", 88.8), ("free_40mm", 40.0), ("free_5mm", 5.0), ("free_closed", 0.8)])
def test_free_space_frames_measure_the_commanded_width(name, gap):
    m = gg.measure(frame(name))
    assert m["status"] == "measured" and m["fingers_used"] == 2
    assert m["gap_mm"] == pytest.approx(gap, abs=0.6)
    assert m["confidence"] >= 3 * gg.MIN_CONFIDENCE


def test_an_empty_close_beside_an_object_is_reported_with_its_reason():
    state = gg.arm_state(frame("closed_beside_object"), 0.0)
    assert state["possession"] == "empty" and state["fingers_at_command"] is True
    assert "closed on nothing" in state["possession_basis"]
    assert gg.event_text(1.0, 0.0, 0.0, state).startswith("closed empty")


def test_a_squeezed_object_is_holding_and_the_event_names_its_width():
    state = gg.arm_state(frame("holding_cup"), 0.0)
    assert state["possession"] == "holding" and state["fingers_at_command"] is False
    assert gg.event_text(1.0, 0.0, 0.0, state) == f"closed on an object at {state['measured_gap_mm']:.0f} mm"


def test_disagreeing_fingers_report_unknown():
    for name, cmd in (("egg_off_centre", 0.0), ("egg_slipping", 0.0), ("one_finger_pushed", 49.0),
                      ("open_one_finger_misread", 88.8)):
        m = gg.measure(frame(name))
        assert m["status"] == "unknown" and m["gap_mm"] is None and m["reason"] == "the two fingers disagree"
        state = gg.arm_state(frame(name), cmd)
        assert state["possession"] == "unknown" and state["measured_gap_mm"] is None
        assert "off_centre_mm" not in state


def test_never_holding_without_a_squeeze():
    state = gg.arm_state(frame("width_matched"), 48.0)
    assert state["possession"] == "unknown" and "nothing squeezed" in state["possession_basis"]
    assert gg.event_text(1.0, 0.5, 48.0, state) == "reached the commanded 48 mm; nothing squeezed"


def test_after_an_open_the_gap_says_whether_the_fingers_got_there():
    opened = gg.arm_state(frame("free_open"), 88.8)
    assert opened["fingers_at_command"] is True and gg.event_text(0.0, 1.0, 88.8, opened) == "opened to 89 mm"
    lagging = gg.arm_state(frame("still_opening"), 88.8)
    assert lagging["fingers_at_command"] is False and lagging["possession"] == "empty"
    assert "still opening" in lagging["possession_basis"]
    assert gg.event_text(0.0, 1.0, 88.8, lagging).startswith("still opening: fingers at 84 mm")


@pytest.mark.parametrize("value", [0, 128, 255])
def test_a_uniform_image_has_no_finger_edges(value):
    state = gg.arm_state(np.full((480, 640, 3), value, np.uint8), 0.0)
    assert state["measured_gap_mm"] is None and state["possession"] == "unknown"


def test_no_image_or_a_wrong_shape_is_unknown():
    assert gg.arm_state(None, 0.0)["possession"] == "unknown"
    assert gg.measure(np.zeros((240, 320, 3), np.uint8))["status"] == "unknown"


def test_possession_rule_thresholds():
    measured = lambda g: {"status": "measured", "gap_mm": g}  # noqa: E731
    assert gg.possession(measured(0.8 + gg.GAP_TOLERANCE_MM + 0.1), 0.0)["possession"] == "holding"
    assert gg.possession(measured(0.8 + gg.GAP_TOLERANCE_MM - 0.1), 0.0)["possession"] == "empty"
    assert gg.possession(measured(30.0), 30.0)["possession"] == "unknown"
    assert gg.possession(measured(32.0), 30.0)["possession"] == "holding"
    assert gg.possession(measured(88.8), 88.8)["possession"] == "empty"
    assert gg.possession({"status": "unknown", "gap_mm": None, "reason": "x"}, 0.0) == {"possession": "unknown", "basis": "x"}


def test_the_table_moves_each_finger_one_way_with_the_gap():
    t = gg.table()
    assert np.all(np.diff(t["gaps_mm"]) > 0) and t["gaps_mm"][0] == gg.EMPTY_STOP_MM and t["gaps_mm"][-1] == gg.OPEN_GAP_MM
    a_inner, b_inner = t["a"][..., 1].astype(float), t["b"][..., 0].astype(float)
    rows = (t["a"][..., 0] >= 0).all(axis=0) & (t["b"][..., 0] >= 0).all(axis=0)
    assert rows.sum() > 100
    assert np.all(np.diff(a_inner[:, rows], axis=0) <= 1) and np.all(np.diff(b_inner[:, rows], axis=0) >= -1)
    assert a_inner[-1, rows].mean() < a_inner[0, rows].mean() - 100


@pytest.mark.skipif(not (MESHES / "link7.STL").is_file(), reason="robot meshes not on this host")
def test_the_table_is_the_rendered_robot_geometry():
    t = gg.table()
    i = int(np.argmin(abs(t["gaps_mm"] - 40.3)))
    masks = gg.render_silhouettes(float(t["gaps_mm"][i]), MESHES)
    left = masks["link7"]
    for j, r in enumerate(t["rows"][::20]):
        cols = np.flatnonzero(left[r])
        if cols.size:
            assert abs(int(cols.max()) - int(t["a"][i, j * 20, 1])) <= 1


class GapBackend:
    """A scripted backend whose wrist image after the event is a saved frame."""

    def __init__(self, start, image):
        self.control_dt, self.cmd, self.steps = 0.04, dict(start), 0
        self.held_width_mm = {"left": None, "right": None}
        self.image = image
        self.step_phase = "initial"

    def gripper_commands(self):
        return dict(self.cmd)

    def joints(self):
        return {"left": np.zeros(6), "right": np.zeros(6)}

    def step(self, q, g):
        self.cmd, self.steps = dict(g), self.steps + 1

    def ended(self):
        return False

    def sim_time(self):
        return self.steps * self.control_dt

    def validate_pair(self, q):
        pass

    def measured_grippers(self):
        return {a: gg.arm_state(self.image if a == "left" else None, jaw_gap_mm(self.cmd[a])) for a in ("left", "right")}


def gripper_group(command):
    return {"active_arms": "left", "left": None, "right": None, "duration_s": 0.0,
            "grippers": {"left": {"command": command, "when": "before", "width_mm": None},
                         "right": {"command": "keep", "when": "before", "width_mm": None}}}


@pytest.mark.parametrize("name,result", [("closed_beside_object", "closed empty"), ("holding_cup", "closed on an object at 59 mm")])
def test_gripper_events_report_the_measured_result(name, result):
    b = GapBackend({"left": 1.0, "right": 1.0}, frame(name))
    e = Executor(b)
    e.last_feedback = {"gripper_events": [], "phase": "motion", "executed_steps": 0}
    e._grippers(gripper_group("close"), "before")
    (event,) = e.last_feedback["gripper_events"]
    assert event["arm"] == "left" and event["result"].startswith(result)
    assert event["feedback_semantics"] == "measured from the wrist image after the settle steps"
    assert b.steps == math.ceil(1 / ex.GRIPPER_COMMAND_STEP) + ex.GRIPPER_CLOSE_SETTLE_STEPS
