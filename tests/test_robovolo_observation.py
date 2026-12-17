"""What crosses from RoboLab to WorldRUA and back (robovolo.env.convert), and how the policy side takes it: one arm,
three calibrated cameras, the gripper inverted to RoboLab's convention, the absent arm and widths refused."""

import numpy as np
import pytest

from worldrua.base import body as robot_body
from worldrua.base.controller.backend import Backend
from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.observation import clean_observation
from robovolo import body as volo
from robovolo.env import convert

HOME_JOINTS = [0.0, -0.6283185, 0.0, -2.5132742, 0.0, 1.8849556, 0.0]
#: The Robotiq base link at the home pose (robot root = world origin), from the description itself.
SENSORS = {"cam_head": ((1280, 720), 500.0, (0.05, 0.57, 0.66), (-0.393, -0.195, 0.399, 0.805)),
           "cam_front": ((864, 480), 989.549, (1.5, 0.0, 1.0), (0.653, 0.271, 0.271, 0.653))}


def home_ee():
    from worldrua.base.controller.collision import RobotGeometry

    arm = volo.FRANKA_ROBOTIQ
    pose = RobotGeometry(arm.urdf, arm.collision_spheres, arm.joint_names, arm.finger_joints).frames(HOME_JOINTS)[arm.flange_link]
    return pose[:3, 3], convert.matrix_quat(pose[:3, :3])


def robolab_frame():
    """Images, sensor calibration, proprioception and root pose as the driver reads them from RoboLab."""
    position, q = home_ee()
    rng = np.random.default_rng(0)
    images, calibration = {}, {}
    wrist = np.eye(4)
    wrist[:3, :3], wrist[:3, 3] = convert.quat_matrix(q), position
    wrist = wrist @ volo.WRIST_MOUNT
    for camera in convert.CAMERAS:
        if camera == "cam_right_wrist":
            size, f, pos, quat = (1280, 720), 666.667, wrist[:3, 3], convert.matrix_quat(wrist[:3, :3])
        else:
            size, f, pos, quat = SENSORS[camera]
        images[camera] = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
        calibration[camera] = {"K": [[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], "pos_w": list(pos),
                               "quat_w_opengl": list(quat)}
    proprio = {"arm_joint_pos": HOME_JOINTS, "gripper_pos": [0.0], "ee_pos": position, "ee_quat": q}
    return images, calibration, proprio, [0, 0, 0, 1, 0, 0, 0]


def payload(step=0, limit=750, echo=1.0, reading=0.0):
    images, calibration, proprio, root = robolab_frame()
    proprio["gripper_pos"] = [reading]
    return convert.observation(images, calibration, proprio, root, instruction="Put the banana in the bowl.",
                               gripper_echo=echo, step=step, step_limit=limit)


def test_the_environment_sends_an_allow_list_and_nothing_else():
    obs = payload()
    assert set(obs) == {"data_format_version", "instruction", "instructions", "env_idx", "vision", "state", "additional_info"}
    assert set(obs["vision"]) == {"cam_head", "cam_front", "cam_right_wrist"}
    assert set(obs["state"]) == {"right_arm_joint_state", "right_ee_joint_state", "right_ee_pose", "right_gripper_reading"}
    assert obs["state"]["right_gripper_reading"].tolist() == [0.0]
    assert obs["additional_info"] == {"frequency": 15, "worldrua": {"step": 0, "step_limit": 750}}
    for camera, item in obs["vision"].items():
        assert set(item) == {"color", "intrinsic_matrix", "extrinsic_matrix"}
        assert item["color"].shape[0] == 360 and item["color"].dtype == np.uint8
    assert obs["vision"]["cam_head"]["color"].shape == (360, 640, 3)
    assert obs["vision"]["cam_front"]["color"].shape == (360, 648, 3)
    assert obs["vision"]["cam_head"]["intrinsic_matrix"][0, 0] == pytest.approx(250.0)
    assert obs["vision"]["cam_front"]["intrinsic_matrix"][0, 0] == pytest.approx(989.549 * 0.75)


def test_the_policy_side_takes_one_arm_and_its_cameras_and_agrees_with_the_body():
    previous = robot_body.use(volo.FRANKA_ROBOTIQ_BODY)
    try:
        clean = clean_observation(payload(), {"arm_dim": [7], "ee_dim": [1]}, volo.CAMERAS, ("right",))
        assert set(clean["state"]) == {"right_arm_joint_state", "right_ee_joint_state", "right_ee_pose",
                                       "right_gripper_reading"}
        assert clean["calibration_source"] == {c: "observation" for c in volo.CAMERAS.names}
        assert max(clean["calibration_check_px"].values()) < 0.6  # the env's matrices = the body's camera model
        b = Backend(clean, body=volo.FRANKA_ROBOTIQ_BODY)
        assert b.arms == ("right",) and np.allclose(b.robots["right"].entity_origin_pose[:3], 0.0, atol=1e-6)
        view, vision = b.observation()
        assert view["state"]["left"]["absent"] is True and "right" in view["state"]
        right = view["state"]["right"]
        assert right["gripper_pose_finger_links"] == ["robotiq_p0_finger", "robotiq_p1_finger"]
        assert right["commanded_gap_mm"] == pytest.approx(85.0) and right["possession"] == "empty"  # hand open
        assert right["measured_gap_mm"] == pytest.approx(85.0) and "finger position" in right["gripper_state_semantics"]
        assert view["execution_limits"]["convergence"]["cancel_beyond_mm"] == pytest.approx(10.0)
        assert view["platform"]["table_surface_z_m"] == pytest.approx(0.003)
        assert list(vision) == ["cam_head", "cam_front", "cam_right_wrist"]
        p, r = b.pose("right")
        assert np.allclose(p, np.asarray(view["state"]["right"]["grasp_point"]))
        assert r[:, 0] @ np.array([0, 0, -1.0]) > 0.999  # home: the tool points down
        # a hold answers this arm only
        assert set(b.hold_action()) == {"right_arm_joint_state", "right_ee_joint_state"}
    finally:
        robot_body.use(previous)


def group(**extra):
    keep = {"command": "keep", "width_mm": None, "when": "after"}
    out = {"active_arms": "none", "left": None, "right": None, "grippers": {"left": dict(keep), "right": dict(keep)},
           "duration_s": 0.2}
    out.update(extra)
    return out


def test_the_absent_arm_and_widths_are_refused_and_one_arm_grippers_work():
    previous = robot_body.use(volo.FRANKA_ROBOTIQ_BODY)
    try:
        clean = clean_observation(payload(), {"arm_dim": [7], "ee_dim": [1]}, volo.CAMERAS, ("right",))
        b = Backend(clean, body=volo.FRANKA_ROBOTIQ_BODY)
        target = {"target_points": [[0.4, -0.02, 0.2], [0.4, 0.02, 0.2]], "orientation_point": [0.4, 0.0, 0.3],
                  "contact_constraint": None}
        for bad, words in ((group(active_arms="left", left=target), "no left arm"),
                           (group(grippers={"left": {"command": "close", "width_mm": None, "when": "after"},
                                            "right": {"command": "keep", "width_mm": None, "when": "after"}}), "no left arm"),
                           (group(grippers={"left": {"command": "keep", "width_mm": None, "when": "after"},
                                            "right": {"command": "width", "width_mm": 40.0, "when": "after"}}), "only opens")):
            with pytest.raises(Replan, match=words):
                b.refuse_unsupported(bad)
        b.refuse_unsupported(group())
        e = Executor(b)
        close = group(grippers={"left": {"command": "keep", "width_mm": None, "when": "after"},
                                "right": {"command": "close", "width_mm": None, "when": "after"}})
        assert e._gripper_targets(close, "after", b.gripper_commands()) == {"right": 0.0}
        assert e._gripper_step_budget(close) > 0
        dry = e.dry_run({"groups": [group(active_arms="left", left=target)]})
        assert dry["ok"] is False and "no left arm" in dry["reason"]
    finally:
        robot_body.use(previous)


def test_an_action_becomes_robolabs_eight_values_with_the_gripper_inverted():
    vector, echo = convert.joint_action({"right_arm_joint_state": HOME_JOINTS, "right_ee_joint_state": [1.0]})
    assert vector.shape == (8,) and np.allclose(vector[:7], HOME_JOINTS) and vector[7] == 0.0 and echo == 1.0
    vector, echo = convert.joint_action({"right_arm_joint_state": HOME_JOINTS, "right_ee_joint_state": [0.0]})
    assert vector[7] == 1.0 and echo == 0.0  # closed: RoboLab's command above 0.5
    for bad in ({"right_arm_joint_state": HOME_JOINTS[:6], "right_ee_joint_state": [1.0]},
                {"right_arm_joint_state": HOME_JOINTS, "right_ee_joint_state": [1.2]},
                {"right_arm_joint_state": HOME_JOINTS, "right_ee_joint_state": [1.0], "left_arm_joint_state": HOME_JOINTS},
                {"right_arm_joint_state": [np.nan] * 7, "right_ee_joint_state": [1.0]}):
        with pytest.raises(ValueError):
            convert.joint_action(bad)
    assert convert.waiting([{"worldrua": "wait"}]) and not convert.waiting([{"right_arm_joint_state": HOME_JOINTS}])


def test_the_ee_pose_is_composed_with_the_robot_root():
    root = [1.0, 2.0, 0.5, np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]  # turned 90 degrees about z
    pose = convert.ee_world_pose([0.3, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0], root)
    assert np.allclose(pose[:3], [1.0, 2.3, 0.9]) and np.allclose(pose[3:], root[3:])
