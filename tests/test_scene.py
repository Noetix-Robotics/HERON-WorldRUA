"""The scene the planner registers: the geometry of obstacles and held things, the workspace's list, the fields
of the action protocol, and the backend's refusal of a move that would pass through a registered thing."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from worldrua.base import protocol
from worldrua.base.controller import scene_model as sm
from worldrua.base.controller.backend import Backend
from worldrua.base.controller.executor import Replan

WS = Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace"


# -- geometry ----------------------------------------------------------------------------------------------------
def test_distance_from_a_box_is_signed_and_follows_its_yaw():
    box = sm.obstacle("box", [0.0, 0.0, 0.8], [0.20, 0.10, 0.06])
    points = [[0.15, 0.0, 0.8], [0.0, 0.0, 0.8], [0.0, 0.08, 0.8], [0.13, 0.09, 0.8]]
    d = sm.distances(points, [0.0, 0.0, 0.01, 0.0], box)
    assert d[0] == pytest.approx(0.05) and d[1] == pytest.approx(-0.03)  # outside along x; inside, 3 cm from a face
    assert d[2] == pytest.approx(0.03 - 0.01)  # a sphere's radius comes off
    assert d[3] == pytest.approx(np.hypot(0.03, 0.04))  # off a corner
    turned = sm.obstacle("box", [0.0, 0.0, 0.8], [0.20, 0.10, 0.06], yaw_deg=90)
    assert sm.distances([[0.0, 0.15, 0.8]], 0.0, turned)[0] == pytest.approx(0.05)  # its long side now runs along y
    assert sm.distances([[0.15, 0.0, 0.8]], 0.0, turned)[0] == pytest.approx(0.10)


def test_a_cylinder_is_round_and_upright():
    can = sm.obstacle("can", [0.1, 0.0, 0.83], [0.08, 0.08, 0.12], shape="cylinder")
    d = sm.distances([[0.1 + 0.07, 0.0, 0.83], [0.1, 0.0, 0.83], [0.1, 0.0, 0.93], [0.1 + 0.05, 0.05, 0.83]], 0.0, can)
    assert d[0] == pytest.approx(0.03) and d[1] == pytest.approx(-0.04) and d[2] == pytest.approx(0.04)
    assert d[3] == pytest.approx(np.hypot(0.05, 0.05) - 0.04)  # nearer than a box of the same footprint would say


def test_a_held_thing_is_a_box_in_the_hands_frame():
    # a hand pointing straight down, jaw along world x: tool = -z, jaw = +x, their cross product = -y
    rotation = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    hammer = sm.held([0.04, 0.02, 0.30], offset=[0.0, 0.0, 0.10], name="hammer")
    points = sm.held_points((np.array([0.0, 0.0, 0.9]), rotation), hammer)
    assert len(points) == 27
    assert points[:, 2].min() == pytest.approx(0.88) and points[:, 2].max() == pytest.approx(0.92)
    assert points[:, 1].min() == pytest.approx(-0.25) and points[:, 1].max() == pytest.approx(0.05)  # it sticks out to -y


def test_a_scene_is_checked_and_a_move_inside_the_margin_may_only_leave():
    scene = sm.validate_scene({"obstacles": [{"name": "vase", "center": [0.27, -0.02, 0.84], "size": [0.09, 0.09, 0.15],
                                              "shape": "cylinder"}],
                               "held": {"left": {"size": [0.07, 0.07, 0.09], "name": "cup"}}})
    assert scene["obstacles"][0]["yaw_deg"] == 0.0 and scene["held"] == {
        "left": {"name": "cup", "size": [0.07, 0.07, 0.09], "offset": [0.0, 0.0, 0.0]}, "right": None}
    assert sm.validate_scene(None) == {"obstacles": [], "held": {"left": None, "right": None}}
    for bad in ({"obstacles": [{"name": "a", "center": [0, 0, 0.8], "size": [0.1, 0.1]}]},
                {"obstacles": [{"name": "a", "center": [0, 0, 0.8], "size": [0.1, 0.1, 0.1]}] * 2},
                {"obstacles": [{"name": "", "center": [0, 0, 0.8], "size": [0.1, 0.1, 0.1]}]},
                {"held": {"middle": {"size": [0.1, 0.1, 0.1]}}}, {"things": []}):
        with pytest.raises(sm.SceneError):
            sm.validate_scene(bad)
    assert sm.required_clearance(0.05) == sm.SCENE_CLEARANCE_M
    assert sm.required_clearance(0.001) == pytest.approx(0.001 - sm.SCENE_ESCAPE_SLACK_M)  # it may not come closer


# -- the action protocol ------------------------------------------------------------------------------------------
def wait(**extra):
    return {"active_arms": "none", "left": None, "right": None, "duration_s": 0.1,
            "grippers": {arm: {"command": "keep", "width_mm": None, "when": "before"} for arm in protocol.ARMS}, **extra}


def test_a_group_may_name_what_it_touches_and_a_plan_may_carry_the_scene():
    scene = {"obstacles": [{"name": "cup", "center": [0.0, 0.0, 0.8], "size": [0.07, 0.07, 0.1]}]}
    protocol.validate_plan({"groups": [wait(touch=["cup"])], "scene": scene})
    protocol.validate_plan({"groups": [wait()]})  # both are optional
    assert set(protocol.GROUP["required"]) == {"active_arms", "grippers", "duration_s"}
    assert "scene" not in protocol.PLAN_SCHEMA["properties"]  # the planner process attaches it, not the model
    assert "speed" not in protocol.GROUP["properties"]  # the speed gears were removed (2026-11-13)
    for bad in (wait(speed="careful"), wait(touch="cup"), wait(touch=["x"] * 9)):
        with pytest.raises(protocol.ContractError):
            protocol.validate_plan({"groups": [bad]})
    with pytest.raises(protocol.ContractError, match="scene"):
        protocol.validate_plan({"groups": [wait()], "scene": {"obstacles": [{"name": "a", "center": [0, 0], "size": [1, 1, 1]}]}})


# -- the backend's check ------------------------------------------------------------------------------------------
class Arm:
    """The backend's scene check over a hand that is one sphere of 2 cm radius at the height of ``q[0]``."""

    validate_scene, _scene_bodies, _scene_start, set_scene = (
        Backend.validate_scene, Backend._scene_bodies, Backend._scene_start, Backend.set_scene)
    collision_gap_range = staticmethod(Backend.collision_gap_range)

    def __init__(self, now=1.0):
        self.cmd_g, self.held_width_mm = {"left": 1.0, "right": 1.0}, {"left": None, "right": None}
        self._collision_ranges, self.collision_context, self.observation_index = None, {}, 0
        self.now = now
        self.set_scene(None)

    def joints(self):
        return {"left": np.array([self.now]), "right": np.array([2.0])}

    def _robot_geometry(self, arm, joints, finger):
        x = -0.2 if arm == "left" else 0.2
        pose = (np.array([x, 0.0, joints[0]]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))
        return pose, (np.array([[x, 0.0, joints[0]]]), np.array([0.02]), ["link6"])


BLOCK = {"name": "block", "center": [-0.2, 0.0, 0.80], "size": [0.04, 0.04, 0.04]}


def test_a_move_through_a_registered_thing_is_refused_with_its_name():
    arm = Arm()
    arm.set_scene({"obstacles": [BLOCK]})
    arm.validate_scene({"left": np.array([0.90]), "right": np.array([2.0])}, ("left",))  # 6 cm above its top
    with pytest.raises(Replan, match="'block'") as refused:
        arm.validate_scene({"left": np.array([0.83]), "right": np.array([2.0])}, ("left",))
    assert refused.value.collision["obstacle"] == "block" and refused.value.collision["arm"] == "left"
    assert refused.value.collision["clearance_mm"] == pytest.approx(-10.0)
    arm.validate_scene({"left": np.array([0.83]), "right": np.array([2.0])}, ("left",), ("block",))  # meant to touch it
    arm.validate_scene({"left": np.array([0.83]), "right": np.array([2.0])}, ("right",))  # only moving arms are checked
    arm.set_scene(None)
    arm.validate_scene({"left": np.array([0.83]), "right": np.array([2.0])}, ("left",))  # nothing registered


def test_a_hand_that_stands_at_a_thing_may_leave_it_and_the_held_thing_counts():
    arm = Arm(now=0.84)  # the sphere touches the block's top: it has just let the block go
    arm.set_scene({"obstacles": [BLOCK]})
    arm.validate_scene({"left": np.array([0.90]), "right": np.array([2.0])}, ("left",))  # leaving is free
    with pytest.raises(Replan):
        arm.validate_scene({"left": np.array([0.835]), "right": np.array([2.0])}, ("left",))  # pressing in is not
    arm = Arm()
    arm.set_scene({"obstacles": [BLOCK], "held": {"left": {"size": [0.12, 0.02, 0.02], "name": "pen"}}})
    arm.validate_scene({"left": np.array([0.95]), "right": np.array([2.0])}, ("left",))
    with pytest.raises(Replan, match="held pen"):  # the hand itself is 3 cm clear of the block; the pen hangs 6 cm below it
        arm.validate_scene({"left": np.array([0.87]), "right": np.array([2.0])}, ("left",))
    arm.set_scene({"obstacles": [dict(BLOCK, name="pen")], "held": {"left": {"size": [0.12, 0.02, 0.02], "name": "pen"}}})
    arm.validate_scene({"left": np.array([0.87]), "right": np.array([2.0])}, ("left",))  # a thing is no obstacle to itself


# -- the workspace's list -----------------------------------------------------------------------------------------
@pytest.fixture
def scene(tmp_path, monkeypatch):
    state = {"state": {"left": {"grasp_point": [0.1, -0.2, 0.9], "tool_axis": [0.0, 0.0, -1.0], "jaw_axis": [1.0, 0.0, 0.0]}}}
    stub = types.ModuleType("observation_io")
    stub.state = lambda observation_id=None: state
    monkeypatch.setitem(sys.modules, "observation_io", stub)
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("scene_under_test", WS / "scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_workspace_keeps_the_list_and_a_held_thing_moves_with_the_hand(scene, tmp_path):
    scene.add("box", [0.0, 0.1, 0.80], [0.30, 0.20, 0.07], yaw_deg=10)
    scene.add("hammer", [0.2, -0.2, 0.775], [0.25, 0.03, 0.02])
    scene.add("box", [0.0, 0.1, 0.80], [0.30, 0.20, 0.08])  # the same name replaces
    assert set(scene.things()) == {"box", "hammer"} and scene.things()["box"]["size"][2] == 0.08
    scene.hold("left", [0.04, 0.02, 0.25], offset=[0.01, 0.0, 0.05], name="hammer")
    assert set(scene.things()) == {"box"} and scene.held()["left"]["name"] == "hammer"
    stored = json.loads((tmp_path / "scene" / "scene.json").read_text())
    assert sm.validate_scene(stored)["held"]["left"]["size"] == [0.04, 0.02, 0.25]  # the motion layer reads this file
    released = scene.release("left")
    # hand down, jaw along x: the thing's own axes (tool, jaw, cross) lie along -z, +x, -y of the world
    assert released["name"] == "hammer" and released["size"] == pytest.approx([0.02, 0.25, 0.04])
    assert released["center"] == pytest.approx([0.1, -0.25, 0.89])
    assert set(scene.things()) == {"box", "hammer"} and scene.held()["left"] is None
    assert scene.remove("hammer") and not scene.remove("hammer")
    with pytest.raises(ValueError):
        scene.add("bad", [0, 0, 0.8], [0.1, 0.0, 0.1])
    with pytest.raises(ValueError):
        scene.hold("middle", [0.1, 0.1, 0.1])


class Hand(Arm):
    """Two bodies: the hand body (link6), and a finger (link8) 6 cm below it and 3 cm to its +x side."""

    def _robot_geometry(self, arm, joints, finger):
        x, z = float(joints[1]), float(joints[0])
        pose = (np.array([x, 0.0, z - 0.06]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))
        return pose, (np.array([[x, 0.0, z], [x + 0.03, 0.0, z - 0.06]]), np.array([0.02, 0.008]), ["link6", "link8"])


def test_naming_a_thing_in_touch_exempts_it_from_the_clearance_check():
    crate = {"name": "crate", "center": [0.0, 0.0, 0.855], "size": [0.30, 0.20, 0.18]}  # top at 0.945
    hand = Hand()
    hand.joints = lambda: {"left": np.array([1.2, 0.0]), "right": np.array([2.0, 0.5])}
    hand.set_scene({"obstacles": [crate]})
    at = lambda z, x: {"left": np.array([z, x]), "right": np.array([2.0, 0.5])}
    with pytest.raises(Replan, match="within"):  # not named: the finger reaching into it is refused
        hand.validate_scene(at(0.99, 0.0), ("left",))
    hand.validate_scene(at(0.99, 0.0), ("left",), ("crate",))  # named: exempted
    hand.validate_scene(at(0.90, -0.16), ("left",), ("crate",))
    assert not hasattr(sm, "inside_outline")
