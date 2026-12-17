"""Workspace geometry helpers (worldrua/base/workspace/geom.py, ported from Q0's vlm_geom.py)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from worldrua.base import calibration as calib
from tests.conftest import LEFT_EE, synthetic_observation

WS = Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace"


@pytest.fixture
def geom(tmp_path):
    spec = importlib.util.spec_from_file_location("geom_under_test", WS / "geom.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "observation.json"
    path.write_text(json.dumps(synthetic_observation()))
    module.configure(str(path))
    return module


def test_a_ray_through_a_projected_point_comes_back_through_it(geom):
    point = np.array([0.05, -0.05, 0.80])
    for camera in calib.CAMERAS:
        uv = geom.project_camera(camera, point)
        if uv is None:
            continue
        origin, direction = geom.camera_ray(camera, *uv)
        closest = origin + direction * ((point - origin) @ direction) / (direction @ direction)
        assert np.linalg.norm(closest - point) < 1e-9


def test_the_head_camera_looks_down_at_the_table_ahead_of_it(geom):
    origin, direction = geom.camera_ray("cam_head", 320, 240)
    hit = geom.at_height(origin, direction, 0.765)
    # Tilted 30 degrees from straight down, from 1.308 m: the axis meets the table (0.543 m below) 0.31 m ahead.
    assert hit[1] == pytest.approx(-0.41 + 0.543 * math.tan(math.radians(30)), abs=1e-3)
    assert hit[0] == pytest.approx(0.0, abs=1e-9)
    left_uv = geom.project_camera("cam_head", [-0.2, hit[1], 0.765])
    assert left_uv[0] < 320  # world -x is image left


def test_triangulation_recovers_a_point_seen_by_two_cameras(geom):
    point = np.array([-0.15, 0.05, 0.80])
    rays = []
    for camera in ("cam_head", "cam_left_wrist"):
        uv = geom.project_camera(camera, point)
        assert uv is not None
        rays += list(geom.camera_ray(camera, *uv))
    found, miss = geom.triangulate(*rays)
    assert miss < 1e-9 and np.allclose(found, point, atol=1e-9)


def test_pose_targets_translate_and_rotate_without_reordering_fingers(geom):
    state = synthetic_observation()["state"]["left"]
    t = geom.target_from_state(state)
    moved = geom.translate_points(t, [0, 0, 0.05])
    assert np.allclose(np.array(moved["target_points"]) - np.array(t["target_points"]), [[0, 0, 0.05]] * 2)
    turned = geom.rotate_points(t, np.mean(t["target_points"], axis=0), [0, 0, math.pi / 2])
    jaw0 = np.subtract(*t["target_points"][::-1])
    jaw1 = np.subtract(*turned["target_points"][::-1])
    assert np.allclose(jaw1, [-jaw0[1], jaw0[0], jaw0[2]], atol=1e-12)


def test_the_front_tip_reference_sits_behind_the_working_point(geom):
    point = np.array([0.0, 0.0, 0.8])
    ref = geom.grasp_reference_for(point, [0, 0, -1], [1, 0, 0], region="front_tip")
    assert ref[2] == pytest.approx(0.8 + 0.01257, abs=1e-6)


def test_the_wrist_camera_follows_its_link(geom):
    t = calib.extrinsics("cam_left_wrist", {"left": LEFT_EE, "right": LEFT_EE})
    k = calib.intrinsics("cam_left_wrist")
    # The wrist camera looks along the tool axis tilted 30 degrees; a point 20 cm along its optical axis is centred.
    ahead = t[:3, 3] - 0.2 * t[:3, 2]
    assert np.allclose(calib.project(k, t, ahead), [320, 240], atol=1e-9)
    assert np.allclose(geom.project_camera("cam_left_wrist", ahead), [320, 240], atol=1e-6)
