"""RoboTwin 2.0's body (robotwin/body.py): its constants against the simulator's own matrices, and RoboDojo's body
staying the default (worldrua/base/body.py)."""

import json
from pathlib import Path

import numpy as np
import pytest

from worldrua.base import body as robot_body
from worldrua.base import calibration as calib
from worldrua.base.controller import robot_geometry as rg
from worldrua.base.controller.collision import RobotGeometry
from robotwin import body as twin

FIXTURE = json.loads((Path(__file__).with_name("fixtures") / "robotwin_calibration.json").read_text())


@pytest.fixture
def robotwin_body():
    previous = robot_body.use(twin.ROBOTWIN_X5)
    yield twin.ROBOTWIN_X5
    robot_body.use(previous)


def test_robodojo_is_the_default_body_and_its_constants_are_unchanged():
    assert robot_body.active() is robot_body.ROBODOJO_X5
    assert robot_body.ROBODOJO_X5.table_surface_z == rg.TABLE_SURFACE_Z == 0.765
    assert robot_body.ROBODOJO_X5.platform is None and robot_body.ROBODOJO_X5.measures_gap
    assert rg.jaw_gap_mm(1.0) == pytest.approx(88.8) and rg.jaw_gap_mm(0.0) == 0.0
    for gap in (0.8, 20.0, 47.5, 88.8):  # the RoboDojo formula: finger = -0.010 + 0.054 g
        assert rg.gripper_for_gap(gap) == pytest.approx(np.clip((gap / 2000 - 0.0004 + 0.01) / 0.054, 0, 1))
    np.testing.assert_allclose(calib.intrinsics("cam_head"), calib.HEAD_K)
    np.testing.assert_allclose(calib.extrinsics("cam_head", {}), calib.HEAD_POSE)


def test_robotwins_gripper_scale_while_its_body_is_driven(robotwin_body):
    # gripper_scale -0.010..0.045 m, the finger stopping at 0.044 m: the open hand is 88.8 mm as on RoboDojo.
    assert rg.jaw_gap_mm(1.0) == pytest.approx(88.8)
    assert rg.jaw_gap_mm(0.5) == pytest.approx(2 * (-0.01 + 0.5 * 0.055 + 0.0004) * 1000)
    assert rg.gripper_for_gap(88.8) == pytest.approx((0.0444 - 0.0004 + 0.01) / 0.055)
    for command in (0.3, 0.6, 0.9):
        assert rg.gripper_for_gap(rg.jaw_gap_mm(command)) == pytest.approx(command)


def test_use_restores_the_previous_gripper_scale():
    previous = robot_body.use(twin.ROBOTWIN_X5)
    try:
        assert rg.jaw_gap_mm(0.5) != pytest.approx(2 * (-0.01 + 0.5 * 0.054 + 0.0004) * 1000)
    finally:
        robot_body.use(previous)
    assert rg.jaw_gap_mm(0.5) == pytest.approx(2 * (-0.01 + 0.5 * 0.054 + 0.0004) * 1000)


@pytest.mark.parametrize("sample", range(len(FIXTURE["samples"])))
def test_robotwins_camera_model_reproduces_the_simulators_matrices(sample):
    s = FIXTURE["samples"][sample]
    cams = s["cameras"]
    np.testing.assert_allclose(twin.CAMERAS.head_pose, cams["head_camera"]["cam2world_gl"], atol=1e-6)
    for name in ("head_camera", "left_camera", "right_camera"):
        np.testing.assert_allclose(twin.CAMERAS.head_k, cams[name]["intrinsic_cv"], atol=1e-3)
        # the 3x4 OpenCV world-to-camera extrinsic of RoboTwin's official client is the same calibration
        world_to_cv = np.vstack([cams[name]["extrinsic_cv"], [0, 0, 0, 1]])
        np.testing.assert_allclose(np.linalg.inv(world_to_cv) @ np.diag([1, -1, -1, 1]), cams[name]["cam2world_gl"],
                                   atol=1e-5)
    for arm, name in (("left", "left_camera"), ("right", "right_camera")):
        derived = calib.extrinsics(f"cam_{arm}_wrist", {arm: s[f"{arm}_endpose"]}, twin.CAMERAS)
        np.testing.assert_allclose(derived, cams[name]["cam2world_gl"], atol=2e-5)


def test_the_policy_side_calibration_of_robotwin_agrees_with_the_simulator_to_a_fraction_of_a_pixel():
    s = FIXTURE["samples"][1]
    state = {"left_ee_pose": s["left_endpose"], "right_ee_pose": s["right_endpose"]}
    ours = calib.policy_calibration(state, {c: (240, 320, 3) for c in calib.CAMERAS}, twin.CAMERAS)
    names = {"cam_head": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
    sim = {c: {"intrinsic_matrix": np.array(s["cameras"][n]["intrinsic_cv"]),
               "extrinsic_matrix": np.array(s["cameras"][n]["cam2world_gl"])} for c, n in names.items()}
    for camera, px in calib.reprojection_disagreement(sim, ours).items():
        assert px < 0.05, (camera, px)


def test_the_measured_joints_and_link6_pose_give_robotwins_arm_bases():
    """The controller infers each base from the observed joints and link6 pose (the same arm, the same URDF): with the
    measured joints it finds RoboTwin's bases at every sample; with the drive targets of an arm that was held back
    it does not, which is why the environment side sends measured joints."""
    geometry = RobotGeometry()
    worst_drive = 0.0
    for s in FIXTURE["samples"]:
        for arm in ("left", "right"):
            link6 = calib.pose_matrix(s[f"{arm}_endpose"])
            base = link6 @ np.linalg.inv(geometry.frames(s[f"{arm}_real"])["link6"])
            truth = calib.pose_matrix(np.r_[FIXTURE[f"{arm}_base"][:3], np.array(FIXTURE[f"{arm}_base"][3:]) /
                                            np.linalg.norm(FIXTURE[f"{arm}_base"][3:])])
            np.testing.assert_allclose(base, truth, atol=2e-4)
            drive = link6 @ np.linalg.inv(geometry.frames(s[f"{arm}_drive"])["link6"])
            worst_drive = max(worst_drive, float(np.linalg.norm(drive[:3, 3] - truth[:3, 3])))
    assert worst_drive > 0.05


def test_the_wrist_mount_comes_from_the_urdfs_camera_link():
    mount = twin.wrist_mount()
    np.testing.assert_allclose(mount[:3, 3], [0.0845, 0.0, 0.05], atol=1e-6)
    # 0.3491 rad below the tool axis (URDF camera_joint rpy), looking along -z of the OpenGL camera
    looking = -mount[:3, 2]
    assert np.degrees(np.arctan2(-looking[2], looking[0])) == pytest.approx(np.degrees(0.3491), abs=1e-3)
    assert twin.ROBOTWIN_X5.table_surface_z == 0.74 and not twin.ROBOTWIN_X5.measures_gap
    assert twin.ROBOTWIN_X5.platform["table_surface_z_m"] == 0.74
