"""Measuring in the images (worldrua/base/workspace/look.py) and the moves computed from pixels (geom.hand_shift_to,
geom.offset_on_plane), on a recorded wrist frame: the right hand hovering over three eggs in a basket of their
colour (fill_egg_holder, seed 1 layout 12, 2026-11-10)."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WS = Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace"
FIXTURES = Path(__file__).parent / "fixtures" / "look"
EGG_SEED = (320, 142)  # a pixel inside the nearest egg


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", WS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def eggs():
    return np.asarray(Image.open(FIXTURES / "eggs_in_basket.jpg").convert("RGB"))


@pytest.fixture(scope="module")
def observation():
    return json.loads((FIXTURES / "eggs_in_basket.observation.json").read_text())


@pytest.fixture
def workspace(monkeypatch, eggs, observation):
    """look and geom as the sandbox loads them, over an observation_io that serves the recorded frame."""
    stub = types.ModuleType("observation_io")
    stub.state = lambda observation_id=None: observation
    stub.image = lambda camera="cam_head", observation_id=None: eggs.copy()
    stub.manifest = lambda observation_id=None: (None, {"observation_id": "obs_00001"})
    monkeypatch.setitem(sys.modules, "observation_io", stub)
    geom = load("geom")
    geom._CALIBRATION = observation["calibration"]
    return load("look"), geom


def test_an_egg_is_measured_apart_from_the_basket_of_its_colour(eggs):
    look = load("look")
    egg = look.region_of(eggs, EGG_SEED)
    assert egg["ok"] and not egg["touches_border"]
    assert egg["centroid_uv"] == pytest.approx([318.5, 144.8], abs=3.0)
    assert 105 <= egg["length_px"] <= 130 and 80 <= egg["width_px"] <= 100
    assert egg["area_px"] < 12_000  # the basket around it is more than 60,000 pixels of nearly the same colour
    assert egg["mask"].shape == eggs.shape[:2] and egg["mask"][EGG_SEED[1], EGG_SEED[0]]
    assert "mask" not in repr(egg) and "centroid_uv" in repr(egg)


def test_the_measurement_does_not_depend_on_the_seed_or_much_on_the_tolerance(eggs):
    look = load("look")
    centres = [look.region_of(eggs, seed, tol)["centroid_uv"] for seed, tol in
               (((320, 142), 20), ((300, 150), 20), ((340, 160), 20), ((320, 125), 20), ((320, 142), 30))]
    assert np.ptp(np.asarray(centres), axis=0).max() <= 2.5
    other = look.region_of(eggs, (175, 65))  # the neighbouring egg is its own region
    assert other["ok"] and other["centroid_uv"] == pytest.approx([166, 71], abs=4.0)


def test_a_box_limits_the_region_and_bad_arguments_are_refused(eggs):
    look = load("look")
    boxed = look.region_of(eggs, EGG_SEED, box=[261, 101, 330, 190])
    assert boxed["ok"] and boxed["bbox_xyxy"][2] <= 330 and boxed["touches_border"]
    with pytest.raises(ValueError):
        look.region_of(eggs, (700, 10))
    with pytest.raises(ValueError):
        look.region_of(eggs, EGG_SEED, tol=0.5)
    with pytest.raises(ValueError):
        look.region_of(eggs, EGG_SEED, box=[0, 0, 100, 100])  # the seed is outside the box


def test_find_recovers_a_known_shift_to_a_fraction_of_a_pixel(eggs):
    import cv2

    look = load("look")
    x0, y0, x1, y1 = look.region_of(eggs, EGG_SEED)["bbox_xyxy"]
    was = [(x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2]
    moved = cv2.warpAffine(eggs, np.float32([[1, 0, 17.4], [0, 1, -9.6]]), (640, 480), borderMode=cv2.BORDER_REFLECT)
    found = look.find_in(moved, eggs[y0:y1, x0:x1], was)
    assert found["ok"] and found["score"] > 0.95
    assert found["center_uv"] == pytest.approx([was[0] + 17.4, was[1] - 9.6], abs=0.3)
    larger = cv2.resize(eggs, None, fx=1.25, fy=1.25)[:480, :640]
    scaled = look.find_in(larger, eggs[y0:y1, x0:x1], [1.25 * was[0], 1.25 * was[1]], scales=(0.8, 1.0, 1.25))
    assert scaled["ok"] and scaled["scale"] == 1.25


def test_find_says_when_the_patch_is_gone_or_fits_two_places(eggs):
    look = load("look")
    x0, y0, x1, y1 = look.region_of(eggs, EGG_SEED)["bbox_xyxy"]
    patch = eggs[y0:y1, x0:x1]
    noise = np.random.default_rng(0).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    gone = look.find_in(noise, patch, [320, 240], radius=200)
    assert not gone["ok"] and "no place matches" in gone["reason"]
    twice = noise.copy()
    h, w = patch.shape[:2]
    twice[100:100 + h, 100:100 + w] = patch
    twice[300:300 + h, 400:400 + w] = patch
    both = look.find_in(twice, patch, [320, 240], radius=320)
    assert not both["ok"] and "two places" in both["reason"]
    one = look.find_in(twice, patch, [100 + w / 2, 100 + h / 2], radius=40)
    assert one["ok"] and one["center_uv"] == pytest.approx([100 + (w - 1) / 2, 100 + (h - 1) / 2], abs=0.3)


def test_the_hand_shift_puts_the_tool_axis_through_the_thing_seen_in_its_own_wrist_image(workspace, observation):
    look, geom = workspace
    egg = look.region("cam_right_wrist", EGG_SEED)
    assert egg["ok"] and egg["camera"] == "cam_right_wrist" and egg["source_observation_id"] == "obs_00001"
    arm = observation["state"]["right"]
    grasp, tool = np.asarray(arm["grasp_point"]), np.asarray(arm["tool_axis"])
    move = geom.hand_shift_to("right", egg["centroid_uv"], z=0.815)
    # After the shift the tool axis passes through the point where the egg is taken to be.
    assert np.linalg.norm(np.cross(move["point"] - (grasp + move["shift"]), tool)) < 1e-9
    assert move["point"][2] == pytest.approx(0.815) and abs(move["shift"][2]) < 1e-9
    # The hand hovered over this egg: about a millimetre along the jaw (the recorded hold was 5 mm off-centre).
    assert abs(move["along_jaw_mm"]) < 3.0
    # The part along the jaw does not depend on the height given; the part across the jaw does.
    low, high = (geom.hand_shift_to("right", egg["centroid_uv"], z=z) for z in (0.80, 0.83))
    assert abs(low["along_jaw_mm"] - high["along_jaw_mm"]) < 0.3
    assert 0.25 < abs(low["across_jaw_mm"] - high["across_jaw_mm"]) / 30.0 < 0.6
    by_distance = geom.hand_shift_to("right", egg["centroid_uv"], distance_m=grasp[2] - 0.815)
    assert np.allclose(by_distance["shift"], move["shift"], atol=1e-3)
    with pytest.raises(ValueError):
        geom.hand_shift_to("right", egg["centroid_uv"])
    with pytest.raises(ValueError):
        geom.hand_shift_to("right", egg["centroid_uv"], z=0.8, distance_m=0.1)


def test_the_offset_on_a_plane_is_the_world_distance_between_two_pixels(workspace):
    _, geom = workspace
    a, b = np.array([0.05, -0.10, 0.80]), np.array([0.08, -0.14, 0.80])
    ua, ub = geom.project_camera("cam_head", a), geom.project_camera("cam_head", b)
    assert np.allclose(geom.offset_on_plane("cam_head", ua, ub, a, [0, 0, 1]), b - a, atol=1e-9)
    facing = geom.offset_on_plane("cam_head", ua, ub, a)  # the plane through a that faces the camera
    forward = np.asarray(geom._CALIBRATION["cam_head"]["camera_to_world"])[:3, :3] @ np.array([0.0, 0.0, -1.0])
    assert abs(facing @ forward) < 1e-9
    with pytest.raises(ValueError):
        geom.offset_on_plane("cam_head", [1, 2, 3], ub, a)


def test_the_sandbox_preloads_look():
    from worldrua.planner import agent

    assert {"look.py", "scene.py"} <= set(agent.WORKSPACE_FILES) and "robot, look, scene\n" in agent.BOOTSTRAP
    assert "look" in agent.TOOLS_SCHEMA["run_python"][0]


def test_a_measured_region_tells_how_the_thing_lies_under_the_hand(workspace, observation):
    from scipy.spatial.transform import Rotation

    look, geom = workspace
    arm = observation["state"]["right"]
    tool, jaw = np.asarray(arm["tool_axis"]), np.asarray(arm["jaw_axis"])
    egg = look.region("cam_right_wrist", EGG_SEED)
    lie = geom.hand_shift_to("right", egg, z=0.815)
    assert lie["length_mm"] == pytest.approx(52, abs=4) and lie["width_mm"] == pytest.approx(41, abs=4)
    # The jaw ran along the egg: the recorded grasp closed on its two ends (fingers 46 to 56 mm apart) and lost it.
    assert lie["long_axis_to_jaw_deg"] < 15 and 75 <= abs(lie["turn_deg"]) <= 90
    assert np.allclose(np.cross(lie["turn"], tool), 0, atol=1e-9)  # a turn about the tool axis
    assert abs(Rotation.from_rotvec(lie["turn"]).apply(jaw) @ lie["long_axis"]) < 0.05  # the jaw then spans the width
    assert np.allclose(lie["shift"], geom.hand_shift_to("right", egg["centroid_uv"], z=0.815)["shift"])
    assert "length_mm" not in geom.hand_shift_to("right", egg["centroid_uv"], z=0.815)
    with pytest.raises(ValueError):
        geom.hand_shift_to("left", egg, z=0.815)  # measured in the other arm's camera
    with pytest.raises(ValueError):
        geom.hand_shift_to("right", {"ok": False, "reason": "x"}, z=0.815)


def test_locate_gives_the_world_point_seen_in_two_cameras(workspace):
    look, geom = workspace
    point = np.array([0.199, -0.146, 0.815])
    in_wrist, in_head = geom.project_camera("cam_right_wrist", point), geom.project_camera("cam_head", point)
    found = geom.locate(["cam_right_wrist", in_wrist], ["cam_head", in_head])
    assert np.allclose(found["point"], point, atol=1e-6) and found["miss_mm"] < 1e-3
    assert found["height_above_table_mm"] == pytest.approx(50.0, abs=0.01)
    # a region stands for its centroid in its own camera
    egg = look.region("cam_right_wrist", EGG_SEED)
    via_region = geom.locate(egg, ["cam_head", geom.project_camera("cam_head", point)])
    assert via_region["miss_mm"] < 15 and abs(via_region["point"][0] - 0.199) < 0.02
    off = geom.locate(["cam_right_wrist", in_wrist + np.array([0.0, 40.0])], ["cam_head", in_head])
    assert off["miss_mm"] > 3  # two pixels that do not show the same feature: the rays miss each other
    with pytest.raises(ValueError, match="different cameras"):
        geom.locate(["cam_head", in_head], ["cam_head", in_head])
    with pytest.raises(ValueError):
        geom.locate(["cam_head", in_head], {"ok": False})
