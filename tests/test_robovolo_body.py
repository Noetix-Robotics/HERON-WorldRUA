"""RoboVoLo's robot as a WorldRUA body (robovolo.body): the bundled description against the simulated robot, the
gripper and camera constants against RoboLab's configuration and the simulator's own readings (probe 2026-11-13)."""

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from worldrua.base import body as robot_body
from worldrua.base.calibration import intrinsics, extrinsics, policy_calibration
from worldrua.base.controller.collision import RobotGeometry
from worldrua.base.controller.joint_limits import JointLimits
from robovolo import body as volo

#: Simulated arm joints and the Robotiq base link's world pose (x, y, z, qw, qx, qy, qz) at the home pose and at two
#: random configurations (RoboLab DROID robot, root at the origin; /mnt/sqh/rsi/robovolo/probe/probe.json).
SIM = [
    ([0.0, -0.6283185, 0.0, -2.5132742, 0.0, 1.8849556, 0.0], None),
    ([0.0959, -0.7894, -0.3213, -2.8516, 0.2193, 2.1738, 0.0746], [0.3118, -0.0423, 0.3852, 0.7114, 0.2596, 0.6525, 0.0275]),
]
#: The simulator's camera sensors (pos_w, quat_w_opengl wxyz) at the home pose of the probe.
SIM_CAMERAS = {"cam_head": ((0.05, 0.57, 0.66), (-0.393, -0.195, 0.3991, 0.8051)),
               "cam_front": ((1.5, 0.0, 1.0), (0.653, 0.2711, 0.2711, 0.6532))}
SIM_K = {"cam_head": 500.0, "cam_front": 989.549, "cam_right_wrist": 666.667}


def quat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def geometry():
    arm = volo.FRANKA_ROBOTIQ
    return RobotGeometry(arm.urdf, arm.collision_spheres, arm.joint_names, arm.finger_joints)


def test_the_description_reports_the_robotiq_base_where_the_simulator_does():
    frames = geometry().frames(SIM[1][0], volo.FINGER_SLIDE_RANGE[1])
    pose = frames[volo.FRANKA_ROBOTIQ.flange_link]
    expected = SIM[1][1]
    assert np.linalg.norm(pose[:3, 3] - expected[:3]) < 2e-4
    assert np.degrees(np.arccos(np.clip((np.trace(pose[:3, :3].T @ quat(expected[3:])) - 1) / 2, -1, 1))) < 0.05
    # The home pose: the hand points straight down, the grasp point is 13.1 cm below the Robotiq base.
    home = geometry().frames(SIM[0][0], 0.04)[volo.FRANKA_ROBOTIQ.flange_link]
    assert home[:3, 0] @ np.array([0, 0, -1.0]) > 0.999


def test_the_fingers_sit_on_the_jaw_axis_sides_and_open_to_85_mm():
    frames = geometry().frames(SIM[0][0], volo.FINGER_SLIDE_RANGE[1])
    base = frames["robotiq_base_link"]
    p0, p1 = ((np.linalg.inv(base) @ frames[name])[:3, 3] for name in volo.FRANKA_ROBOTIQ.finger_links)
    assert p0[1] < 0 < p1[1]  # p0 on -y, p1 on +y of the reported link
    assert abs((p1[1] - p0[1]) - 0.085) < 1e-6
    robot_body.use(volo.FRANKA_ROBOTIQ_BODY)
    try:
        from worldrua.base.controller.robot_geometry import grasp_offset, gripper_for_gap, jaw_gap_mm

        assert jaw_gap_mm(1.0) == pytest.approx(85.0) and jaw_gap_mm(0.0) == pytest.approx(0.0)
        assert gripper_for_gap(85.0) == pytest.approx(1.0)
        assert grasp_offset() == pytest.approx(0.1311)
    finally:
        robot_body.use(robot_body.ROBODOJO_X5)
    from worldrua.base.controller.robot_geometry import grasp_offset, jaw_gap_mm

    assert grasp_offset() == pytest.approx(0.145) and jaw_gap_mm(1.0) == pytest.approx(88.8)


def test_the_joint_limits_are_the_simulated_arms():
    sim = [[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973],
           [-0.0175, 3.7525], [-2.8973, 2.8973]]
    limits = JointLimits.from_urdf(list(volo.FRANKA_ROBOTIQ.joint_names), urdf=volo.FRANKA_ROBOTIQ.urdf)
    assert np.allclose(limits.bounds, sim)
    limits.validate(np.array(SIM[0][0]))


def test_the_motion_planner_configuration_uses_the_same_description():
    cfg = yaml.safe_load(volo.FRANKA_ROBOTIQ.curobo_yml.read_text())
    kin = cfg["robot_cfg"]["kinematics"]
    assert kin["urdf_path"] == volo.FRANKA_ROBOTIQ.urdf.name and kin["base_link"] == "base_link"
    assert kin["tool_frames"] == [volo.FRANKA_ROBOTIQ.flange_link]
    assert kin["cspace"]["joint_names"] == list(volo.FRANKA_ROBOTIQ.joint_names)
    assert kin["collision_spheres"] == json.loads(volo.FRANKA_ROBOTIQ.collision_spheres.read_text())
    assert "base_link" in kin["collision_spheres"]  # the table-mount exemption names base_link
    links = {link.get("name") for link in ET.parse(volo.FRANKA_ROBOTIQ.urdf).getroot().findall("link")}
    assert set(kin["collision_link_names"]) <= links and cfg["planner"]["frame_bias"] == [0.0, 0.0, 0.0]


def test_the_cameras_are_robolabs():
    model = volo.CAMERAS
    assert model.names == ("cam_head", "cam_front", "cam_right_wrist")
    for camera, f in SIM_K.items():
        width, height = volo.SIM_SIZES[camera]
        k = intrinsics(camera, width, height, model)
        assert k[0, 0] == pytest.approx(f, rel=1e-4) and k[1, 1] == pytest.approx(f, rel=1e-4)
        assert (k[0, 2], k[1, 2]) == pytest.approx((width / 2, height / 2))
        assert model.size(camera)[1] == volo.SENT_ROWS
    for camera, (position, q) in SIM_CAMERAS.items():
        pose = extrinsics(camera, {}, model)
        assert np.allclose(pose[:3, 3], position) and np.allclose(pose[:3, :3], quat(q), atol=5e-4)


def test_the_wrist_camera_rides_on_the_robotiq_base():
    """The probe's wrist sensor pose in the Robotiq base link frame (OpenGL axes)."""
    measured = np.array([[0.00245, 0.31292, -0.94978, 0.011], [0.99984, 0.01603, 0.00786, -0.03101],
                         [0.01768, -0.94965, -0.31283, -0.07399], [0, 0, 0, 1]])
    assert np.allclose(volo.WRIST_MOUNT, measured, atol=6e-4)
    ee = [0.3118, -0.0423, 0.3852, 0.7114, 0.2596, 0.6525, 0.0275]
    cal = policy_calibration({"right_ee_pose": ee}, None, volo.CAMERAS)
    assert set(cal) == set(volo.CAMERAS.names)
    expected = np.eye(4)
    expected[:3, :3], expected[:3, 3] = quat(ee[3:]), ee[:3]
    assert np.allclose(cal["cam_right_wrist"]["extrinsic_matrix"], expected @ volo.WRIST_MOUNT)


def test_the_body_has_one_arm_a_binary_gripper_and_the_platform_block():
    b = volo.FRANKA_ROBOTIQ_BODY
    assert b.arms == ("right",) and b.absent_arms == ("left",) and b.gripper_binary and not b.measures_gap
    assert b.platform["table_surface_z_m"] == b.table_surface_z == pytest.approx(0.003)
    assert b.platform["arms"] == ["right"] and "no left arm" in b.platform["note"]
    assert volo.gripper_action(1.0) == 0.0 and volo.gripper_action(0.0) == 1.0  # RoboLab: above 0.5 closes
    with pytest.raises(ValueError):
        volo.gripper_action(1.5)
    with pytest.raises(ValueError):
        robot_body.use(robot_body.Body(name="x", table_surface_z=0.0, cameras=volo.CAMERAS, arms=("middle",)))
    assert robot_body.ROBODOJO_X5.arms == ("left", "right") and not robot_body.ROBODOJO_X5.gripper_binary
    assert math.isclose(robot_body.ROBODOJO_X5.arm.grasp_offset_m, 0.145)
