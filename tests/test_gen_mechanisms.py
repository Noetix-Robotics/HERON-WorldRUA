"""Unit tests for generalization primitives in look.py and geom.py:
- look.segment (GrabCut GMM foreground segmentation on patterned/textured scenes) & extremes_uv
- geom.hull_3d (multi-view 3D visual hull carving) & motion-stereo geom.locate / geom.ray_at_z
- geom.pose_target (wrist-flip-safe target construction) & geom.move_feature (object-centric pivot kinematics)
- geom.visual_correction (single-view plane-constrained & multi-view 3D image-Jacobian servoing)
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

WS = Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace"
FIXTURES = Path(__file__).parent / "fixtures" / "look"


def load_ws(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_gen_test", WS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def observation():
    return json.loads((FIXTURES / "eggs_in_basket.observation.json").read_text())


@pytest.fixture
def env_ws(monkeypatch, observation):
    stub = types.ModuleType("observation_io")
    obs_map = {"obs_00001": observation}

    def state_fn(observation_id=None):
        return obs_map[observation_id or "obs_00001"]

    stub.state = state_fn
    stub.image = lambda camera, observation_id=None: np.full((480, 640, 3), 120, dtype=np.uint8)
    stub.manifest = lambda observation_id=None: (None, {"observation_id": observation_id or "obs_00001"})
    monkeypatch.setitem(sys.modules, "observation_io", stub)
    geom = load_ws("geom")
    geom._CALIBRATION = observation["calibration"]
    look = load_ws("look")
    return look, geom, obs_map, stub


def test_segment_handles_multicolour_object_on_textured_background():
    look = load_ws("look")
    rng = np.random.default_rng(42)
    # Textured wood-like striped background
    yy, xx = np.mgrid[0:240, 0:320]
    grain = (25 * np.sin(xx / 6.0 + 0.4 * np.cos(yy / 11.0))).astype(np.int16)
    bg = np.clip(np.dstack([150 + grain, 115 + grain // 2, 80 + grain // 3]) + rng.integers(-8, 9, (240, 320, 3)), 0, 255).astype(np.uint8)
    img = bg.copy()

    # Multi-coloured patterned object (half blue, half bright yellow-red checkerboard) rotated inside [100, 70, 210, 160]
    mask_gt = np.zeros((240, 320), dtype=bool)
    cv2.ellipse(mask_gt.view(np.uint8), (155, 115), (42, 24), 25.0, 0, 360, 1, -1)
    checker = ((xx // 10 + yy // 10) % 2 == 0)
    obj_rgb = np.where(checker[..., None], np.array([30, 80, 230], np.uint8), np.array([240, 200, 35], np.uint8))
    img[mask_gt] = obj_rgb[mask_gt]

    # Single-colour region_of only captures one stripe/checker, whereas segment_of recovers the whole object
    single = look.region_of(img, (155, 115), tol=20.0)
    seg = look.segment_of(img, [98, 72, 212, 158], seed_uv=(155, 115))
    assert seg["ok"]
    gt_area = int(mask_gt.sum())
    assert single["area_px"] < 0.65 * gt_area
    intersection = int((seg["mask"] & mask_gt).sum())
    union = int((seg["mask"] | mask_gt).sum())
    assert intersection / union > 0.85
    assert seg["centroid_uv"] == pytest.approx([155.0, 115.0], abs=3.0)
    assert set(seg["extremes_uv"]) == {"top", "bottom", "left", "right", "major_ends", "minor_ends"}
    p_lo, p_hi = seg["extremes_uv"]["major_ends"]
    assert np.hypot(p_hi[0] - p_lo[0], p_hi[1] - p_lo[1]) == pytest.approx(80.0, abs=10.0)


def test_hull_3d_reconstructs_box_height_size_and_yaw(env_ws):
    look, geom, _, _ = env_ws
    # Place a 3D box at [0.195, -0.145, 0.805] (inside both cam_head and cam_right_wrist FoVs in this fixture)
    center = np.array([0.195, -0.145, 0.805])
    size = np.array([0.06, 0.036, 0.08])
    yaw = np.radians(30.0)
    R_z = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()

    us = np.linspace(-0.5, 0.5, 25)
    gx, gy, gz = np.meshgrid(us * size[0], us * size[1], us * size[2], indexing="ij")
    pts_world = (np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) @ R_z.T) + center

    views = []
    for cam in ("cam_head", "cam_right_wrist"):
        mask = np.zeros((480, 640), dtype=bool)
        for p in pts_world:
            uv = geom.project_camera(cam, p)
            if uv is not None:
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 0 <= u < 640 and 0 <= v < 480:
                    mask[max(0, v - 1):min(480, v + 2), max(0, u - 1):min(640, u + 2)] = True
        dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        reg = look._region_from_mask(dummy_rgb, mask, (0, 0, 640, 480), camera=cam, source_observation_id="obs_00001")
        assert not reg["touches_border"], f"{cam} unexpectedly clipped"
        views.append(reg)

    hull = geom.hull_3d(views, grid_mm=3.0)
    assert hull["ok"]
    assert np.allclose(hull["center"][:2], center[:2], atol=0.006)
    assert hull["top_z"] == pytest.approx(center[2] + 0.5 * size[2], abs=0.022)
    assert hull["clearance_z"] >= center[2] + 0.5 * size[2] - 0.003
    assert hull["size"][0] == pytest.approx(size[0], abs=0.015)
    assert hull["size"][1] == pytest.approx(size[1], abs=0.015)
    assert hull["yaw_deg"] == pytest.approx(30.0, abs=10.0)


def test_locate_supports_single_camera_motion_stereo_across_observations(env_ws, observation):
    _, geom, obs_map, _ = env_ws
    import copy
    obs2 = copy.deepcopy(observation)
    T = np.asarray(obs2["calibration"]["cam_right_wrist"]["camera_to_world"], float)
    T[:3, 3] = T[:3, 3] + np.array([-0.08, 0.05, 0.02])  # wrist moved ~9.6 cm
    obs2["calibration"]["cam_right_wrist"]["camera_to_world"] = T.tolist()
    obs_map["obs_00002"] = obs2

    target_pt = np.array([0.16, -0.12, 0.82])
    uv1 = geom.project_camera("cam_right_wrist", target_pt, observation_id="obs_00001")
    uv2 = geom.project_camera("cam_right_wrist", target_pt, observation_id="obs_00002")
    res = geom.locate(["cam_right_wrist", uv1, "obs_00001"], ["cam_right_wrist", uv2, "obs_00002"])
    assert np.allclose(res["point"], target_pt, atol=1e-6)
    assert res["miss_mm"] < 1e-3 and res["ray_angle_deg"] > 5.0 and res["reproj_error_px"] < 1e-3
    assert np.allclose(geom.ray_at_z("cam_head", geom.project_camera("cam_head", [0.1, 0.05, geom.TABLE_Z])),
                       [0.1, 0.05, geom.TABLE_Z], atol=1e-6)

    # Single-view vertical-axis height recovery via geom.at_xy
    elevated = np.array([0.12, -0.04, 0.915])
    uv_top = geom.project_camera("cam_head", elevated)
    vert = geom.at_xy("cam_head", uv_top, elevated[:2])
    assert np.allclose(vert["point"], elevated, atol=1e-6)
    assert abs(vert["z"] - 0.915) < 1e-6 and vert["miss_mm"] < 1e-3
    assert abs(vert["height_above_table_mm"] - 1000.0 * (0.915 - geom.TABLE_Z)) < 1e-3


def test_pose_target_preserves_signed_jaw_by_default_and_opts_in_to_symmetry(env_ws, observation):
    _, geom, _, _ = env_ws
    arm_state = observation["state"]["right"]
    cur_jaw = np.asarray(arm_state["jaw_axis"], float)
    # Default (match_arm_jaw=False) preserves exact signed jaw_axis even when arm="right" is passed!
    tgt_default = geom.pose_target([0.15, -0.15, 0.82], [0, 0, -1], -cur_jaw, arm="right")
    q0, q1 = np.asarray(tgt_default["target_points"][0]), np.asarray(tgt_default["target_points"][1])
    assert float((q1 - q0) @ cur_jaw) < 0.0
    # Explicit match_arm_jaw=True folds ±jaw_axis to the smaller wrist turn for 180°-symmetric grasps
    tgt_sym = geom.pose_target([0.15, -0.15, 0.82], [0, 0, -1], -cur_jaw, arm="right", match_arm_jaw=True)
    p0, p1 = np.asarray(tgt_sym["target_points"][0]), np.asarray(tgt_sym["target_points"][1])
    assert float((p1 - p0) @ cur_jaw) > 0.0


def test_draw_epipolar_rays_and_pixel_grid(env_ws, tmp_path, monkeypatch):
    _, geom, _, _ = env_ws
    monkeypatch.chdir(tmp_path)
    uv_h = geom.project_camera("cam_head", [0.08, -0.05, 0.86])
    out = geom.draw(
        "cam_right_wrist", "marks/epi_grid.png",
        points=[("goal", [0.08, -0.05, 0.86])],
        rays=[("peg", "cam_head", uv_h)],
        grid=50,
    )
    assert (tmp_path / out["path"]).is_file()
    assert out["size_wh"] == [640, 480]

    # Zoomed crop with original-pixel grid & auto-clamp <= 1000 px
    zoom = geom.draw(
        "cam_head", "marks/zoom_slot.png",
        points=[("slot", [0.08, -0.05, 0.80])],
        box=[330, 170, 390, 220],
        grid=True,
        scale=4,
    )
    assert (tmp_path / zoom["path"]).is_file()
    assert zoom["size_wh"] == [240, 200]
    assert zoom["scale_xy"] == [4.0, 4.0]
    assert zoom["original_pixel_offset_xy"] == [330, 170]


def test_preshape_width_uses_open_settle_while_close_keeps_close_settle():
    from worldrua.base.controller import executor as ex
    # Narrowing to an intermediate pre-shape width (e.g. 0.45) uses GRIPPER_SETTLE_STEPS (2), saving 4 idle steps
    assert ex.Executor._settle_steps({"left": 1.0, "right": 1.0}, {"left": 0.45, "right": 1.0}) == ex.GRIPPER_SETTLE_STEPS
    # Clamping close (goal 0.0) retains full GRIPPER_CLOSE_SETTLE_STEPS (6)
    assert ex.Executor._settle_steps({"left": 1.0, "right": 1.0}, {"left": 0.0, "right": 1.0}) == ex.GRIPPER_CLOSE_SETTLE_STEPS


def test_move_feature_locks_spout_or_tip_at_pivot_under_alignment_and_tilt(env_ws, observation):
    _, geom, _, _ = env_ws
    arm_state = observation["state"]["right"]
    base = geom.target_from_state(arm_state)
    p0_init, p1_init = np.asarray(base["target_points"][0]), np.asarray(base["target_points"][1])
    o_init = np.asarray(base["orientation_point"])
    mid_init = 0.5 * (p0_init + p1_init)

    # Suppose a held container's pouring lip sits at an arbitrary rigid offset from the gripper
    lip_init = mid_init + np.array([-0.045, 0.032, 0.095])
    shaft_init = np.array([0.2, 0.1, 0.97])
    shaft_init /= np.linalg.norm(shaft_init)
    dest_lip = np.array([-0.05, -0.02, 0.88])

    def recover_rigid_transform(tgt):
        q0, q1 = np.asarray(tgt["target_points"][0]), np.asarray(tgt["target_points"][1])
        qo = np.asarray(tgt["orientation_point"])
        q_mid = 0.5 * (q0 + q1)
        # Build orthonormal gripper frames before & after
        def frame(a0, a1, ao):
            m = 0.5 * (a0 + a1)
            t = (m - ao) / np.linalg.norm(m - ao)
            j = (a1 - a0) - t * float(t @ (a1 - a0))
            j /= np.linalg.norm(j)
            return m, np.column_stack([t, j, np.cross(t, j)])
        m0, F0 = frame(p0_init, p1_init, o_init)
        m1, F1 = frame(q0, q1, qo)
        R = F1 @ F0.T
        return m1 + R @ (lip_init - m0), R @ shaft_init

    for deg in (0.0, 45.0, 95.0, 125.0):
        tgt = geom.move_feature(
            "right", lip_init, dest_lip,
            feature_axis=shaft_init, to_axis=[0.0, 0.0, 1.0],
            tilt_axis=[1.0, 0.0, 0.0], tilt_deg=deg,
        )
        lip_after, axis_after = recover_rigid_transform(tgt)
        # Zero millimeter drift of the pouring lip across ALL tilt angles!
        assert np.allclose(lip_after, dest_lip, atol=1e-7)
        if deg == 0.0:
            assert np.allclose(axis_after, [0.0, 0.0, 1.0], atol=1e-7)
        else:
            expected_ax = Rotation.from_rotvec(np.radians(deg) * np.array([1.0, 0.0, 0.0])).apply([0.0, 0.0, 1.0])
            assert np.allclose(axis_after, expected_ax, atol=1e-7)


def test_visual_correction_converges_in_3d_and_on_plane(env_ws):
    _, geom, _, _ = env_ws
    cur_pt = np.array([0.14, -0.11, 0.82])
    goal_pt = np.array([0.162, -0.093, 0.838])  # true 3D delta = [+22, +17, +18] mm

    # 2-view closed-loop convergence without any plane assumption
    est = cur_pt.copy()
    for _ in range(3):
        matches = [
            ("cam_head", geom.project_camera("cam_head", est), geom.project_camera("cam_head", goal_pt)),
            ("cam_right_wrist", geom.project_camera("cam_right_wrist", est), geom.project_camera("cam_right_wrist", goal_pt)),
        ]
        step = geom.visual_correction(matches, cur_pt)  # even with approximate world_ref = cur_pt!
        est = est + step["shift"]
    assert np.linalg.norm(est - goal_pt) < 1e-4  # < 0.1 mm!

    # 1-view horizontal plane correction
    goal_flat = np.array([0.165, -0.095, cur_pt[2]])
    step1 = geom.visual_correction(
        ("cam_head", geom.project_camera("cam_head", cur_pt), geom.project_camera("cam_head", goal_flat)),
        cur_pt,
    )
    assert abs(step1["shift"][2]) < 1e-9
    assert np.linalg.norm((cur_pt + step1["shift"]) - goal_flat) < 5e-4
