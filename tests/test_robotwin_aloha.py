"""RoboTwin 2.0's Aloha-AgileX as a WorldRUA body (robotwin/aloha.py, robotwin/robot/*): the bundled description,
cameras, gripper and fixed parts against the simulator's own readings (tests/fixtures/robotwin_aloha.json, probes of
2026-11-14), and the controller driving it; the other bodies stay as they were."""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from worldrua.base import body as robot_body
from worldrua.base import calibration as calib
from worldrua.base import gripper_gap
from worldrua.base.controller import robot_geometry as rg
from worldrua.base.controller import scene_model
from worldrua.base.controller.backend import Backend
from worldrua.base.controller.collision import RobotGeometry
from worldrua.base.controller.executor import Replan
from worldrua.base.controller.joint_limits import JointLimits
from worldrua.base.observation import clean_observation
from robotwin import aloha
from robotwin import body as twin
from robotwin.env import convert

FIXTURE = json.loads((Path(__file__).with_name("fixtures") / "robotwin_aloha.json").read_text())
DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
SOURCE_URDF = Path("/mnt/sqh/workspace/RPent/data/RoboTwin2/assets/embodiments/aloha-agilex/urdf/"
                   "arx5_description_isaac.urdf")
ARM = aloha.ALOHA_ARM


@pytest.fixture
def aloha_body():
    previous = robot_body.use(aloha.ALOHA_BODY)
    yield aloha.ALOHA_BODY
    robot_body.use(previous)


def geometry():
    return RobotGeometry(ARM.urdf, ARM.collision_spheres, ARM.joint_names, ARM.finger_joints)


def pose(p7):
    return calib.pose_matrix(p7)


def angle_deg(a, b):
    return math.degrees(math.acos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))


# -- the arm's description --------------------------------------------------------------------------------------

@pytest.mark.parametrize("sample", range(len(FIXTURE["fk_samples"])))
def test_the_description_puts_link6_the_camera_and_the_fingers_where_the_simulator_does(sample):
    s = FIXTURE["fk_samples"][sample]
    g = geometry()
    for side, camera in (("fl", "left_camera"), ("fr", "right_camera")):
        base = pose(s[f"{side}_base_link"])
        for link, name, finger in (("link6", f"{side}_link6", 0), ("camera", camera, 0), ("link7", f"{side}_link7", 0),
                                   ("link8", f"{side}_link8", 1)):
            frame = base @ g.frames(s["q"][side], finger=s["fingers"][side][finger])[link]
            truth = pose(s[name])
            assert np.linalg.norm(frame[:3, 3] - truth[:3, 3]) < 1e-5 and angle_deg(frame, truth) < 1e-3, (side, link)


def test_the_measured_joints_and_link6_pose_give_the_robots_bases_with_their_yaw():
    g = geometry()
    for s in FIXTURE["samples"]:
        for arm in ("left", "right"):
            base = pose(s["endpose"][arm]) @ np.linalg.inv(g.frames(s["real"][arm])["link6"])
            truth = pose(FIXTURE["bases"][arm])
            np.testing.assert_allclose(base, truth, atol=2e-6)
    yaw = {a: math.degrees(math.atan2(pose(FIXTURE["bases"][a])[1, 0], pose(FIXTURE["bases"][a])[0, 0])) - 90
           for a in ("left", "right")}
    assert yaw["left"] == pytest.approx(math.degrees(0.02), abs=1e-3) and yaw["right"] == pytest.approx(math.degrees(0.01), abs=1e-3)


def test_robotwins_endpose_is_link6s_world_pose():
    for s in FIXTURE["samples"]:
        for arm in ("left", "right"):
            np.testing.assert_allclose(pose(s["endpose"][arm]), pose(s["link6"][arm]), atol=1e-6)


def test_the_joint_limits_are_the_descriptions_and_the_fingers_travel_47_65_mm():
    limits = JointLimits.from_urdf(list(ARM.joint_names), urdf=ARM.urdf)
    np.testing.assert_allclose(limits.bounds, [[-10, 10]] * 5 + [[-3.14, 3.14]])
    joints = {j.get("name"): j for j in ET.parse(ARM.urdf).getroot().findall("joint")}
    for name in ("joint7", "joint8"):
        assert joints[name].get("type") == "prismatic"
        assert float(joints[name].find("limit").get("upper")) == pytest.approx(aloha.FINGER_TRAVEL_M)
    for s in FIXTURE["samples"]:  # every probed configuration is legal
        for arm in ("left", "right"):
            limits.validate(np.array(s["real"][arm]))


@pytest.mark.skipif(not SOURCE_URDF.is_file(), reason="RoboTwin checkout not on this machine")
def test_the_two_front_chains_are_the_same_arm_and_the_extraction_is_reproducible():
    from robotwin.robot import make_aloha_arm

    make_aloha_arm.check_chains_match(ET.parse(SOURCE_URDF).getroot())
    fresh = ET.tostring(make_aloha_arm.extract_arm(SOURCE_URDF).getroot())
    assert fresh == ET.tostring(ET.parse(ARM.urdf).getroot())


def test_the_spheres_cover_every_links_collision_hull():
    from robotwin.robot.make_aloha_arm import LINKS, hull_vertices

    hulls = json.loads((aloha.ROBOT / "aloha_hulls.json").read_text())["links"]
    spheres = json.loads(ARM.collision_spheres.read_text())
    assert set(spheres) == set(LINKS.values())
    for source, link in LINKS.items():
        points = hull_vertices(hulls[source])
        centres = np.array([s["center"] for s in spheres[link]])
        radii = np.array([s["radius"] for s in spheres[link]])
        outside = np.min(np.linalg.norm(points[:, None] - centres[None], axis=2) - radii[None], axis=1)
        assert outside.max() <= 0.0, (link, outside.max())


def test_the_motion_planner_configuration_uses_the_same_description():
    cfg = yaml.safe_load(ARM.curobo_yml.read_text())
    kin = cfg["robot_cfg"]["kinematics"]
    assert kin["urdf_path"] == ARM.urdf.name and kin["base_link"] == "base_link" and kin["tool_frames"] == ["link6"]
    assert kin["cspace"]["joint_names"] == list(ARM.joint_names)
    assert kin["collision_spheres"] == json.loads(ARM.collision_spheres.read_text())
    assert kin["lock_joints"] == {"joint7": 0.045, "joint8": 0.045}
    assert set(kin["self_collision_buffer"].values()) == {-0.01}
    links = {link.get("name") for link in ET.parse(ARM.urdf).getroot().findall("link")}
    assert set(kin["collision_link_names"]) <= links and "base_link" in kin["collision_spheres"]
    assert cfg["planner"]["frame_bias"] == [0.0, 0.0, 0.0]


def test_the_folded_rest_pose_is_free_of_self_collision_in_the_planners_model():
    import itertools

    cfg = yaml.safe_load(ARM.curobo_yml.read_text())["robot_cfg"]["kinematics"]
    ignore, buffer = cfg["self_collision_ignore"], cfg["self_collision_buffer"]
    centres, radii, names = geometry().world_spheres([0.0] * 6, np.array([0, 0, 0, 1, 0, 0, 0.0]), 0.045)
    names = np.array(names)
    for a, b in itertools.combinations(dict.fromkeys(names), 2):
        if b in ignore.get(a, []) or a in ignore.get(b, []):
            continue
        ra, rb = radii[names == a] + buffer[a], radii[names == b] + buffer[b]
        gap = np.linalg.norm(centres[names == a][:, None] - centres[names == b][None], axis=2) - ra[:, None] - rb[None]
        assert gap.min() > 0, (a, b, gap.min())


# -- gripper, grasp point, cameras -------------------------------------------------------------------------------

def test_the_gripper_scale_opens_to_90_mm_and_closes_to_nothing(aloha_body):
    assert rg.jaw_gap_mm(1.0) == pytest.approx(90.0) and rg.jaw_gap_mm(0.0) == 0.0
    for command in (0.25, 0.5, 0.9):
        assert rg.gripper_for_gap(rg.jaw_gap_mm(command)) == pytest.approx(command)
    assert rg.finger_face_offset() == 0.0 and rg.grasp_offset() == pytest.approx(0.143)


def test_the_x5_bodies_keep_their_gripper_scale_and_face_offset():
    assert robot_body.active() is robot_body.ROBODOJO_X5
    assert rg.finger_face_offset() == pytest.approx(0.0004) and rg.jaw_gap_mm(1.0) == pytest.approx(88.8)
    previous = robot_body.use(twin.ROBOTWIN_X5)
    try:
        assert rg.jaw_gap_mm(1.0) == pytest.approx(88.8) and rg.finger_face_offset() == pytest.approx(0.0004)
    finally:
        robot_body.use(previous)
    assert twin.ROBOTWIN_X5.fixed_obstacles == () and twin.ROBOTWIN_X5.gripper_reading is None


def test_the_grasp_point_is_the_x5s_point_on_the_same_fingers():
    """The fingers are the X5A's meshes on slides 2 mm nearer link6: the grasp point moves with them, so the fingertips
    are 12.57 mm past it and the distal pad's middle 5.07 mm past it on both arms."""
    joints = {j.get("name"): j for j in ET.parse(ARM.urdf).getroot().findall("joint")}
    finger_x = float(joints["joint7"].find("origin").get("xyz").split()[0])
    x5 = {j.get("name"): j for j in ET.parse(robot_body.X5_ARM.urdf).getroot().findall("joint")}
    x5_finger_x = float(x5["joint7"].find("origin").get("xyz").split()[0])
    assert ARM.grasp_offset_m == pytest.approx(robot_body.X5_ARM.grasp_offset_m - (x5_finger_x - finger_x))
    assert ARM.grasp_offset_m + ARM.fingertip_reach_m == pytest.approx(finger_x + 0.071)  # the finger mesh's tip
    assert ARM.fingertip_center_local[0] == pytest.approx(0.01257) and ARM.distal_pad_center_local[0] == pytest.approx(0.00507)


def test_the_finger_reading_becomes_the_gap_between_the_pads():
    assert aloha.finger_gap_mm(1.0) == pytest.approx(95.3) and aloha.finger_gap_mm(0.0) == 0.0
    rest = FIXTURE["samples"][0]
    for arm, side in (("left", "fl"), ("right", "fr")):
        assert aloha.finger_gap_mm(rest["readings"][arm]) == pytest.approx(1000 * sum(rest["fingers"][side]), abs=0.01)
    closed = [g["readings"]["left"] for g in FIXTURE["gripper"] if g["command"] == 0.0]
    opened = [g["readings"]["left"] for g in FIXTURE["gripper"] if g["command"] == 1.0]
    assert aloha.finger_gap_mm(closed[-1]) < 0.5 and aloha.finger_gap_mm(opened[-1]) > 88.0


@pytest.mark.parametrize("sample", range(len(FIXTURE["samples"])))
def test_the_camera_model_reproduces_the_simulators_matrices(sample):
    s = FIXTURE["samples"][sample]
    np.testing.assert_allclose(aloha.CAMERAS.head_pose, s["cameras"]["head_camera"]["cam2world_gl"], atol=1e-6)
    for name in ("head_camera", "left_camera", "right_camera"):
        np.testing.assert_allclose(aloha.CAMERAS.head_k, s["cameras"][name]["intrinsic_cv"], atol=1e-3)
    for arm, name in (("left", "left_camera"), ("right", "right_camera")):
        derived = calib.extrinsics(f"cam_{arm}_wrist", {arm: s["endpose"][arm]}, aloha.CAMERAS)
        np.testing.assert_allclose(derived, s["cameras"][name]["cam2world_gl"], atol=2e-6)
    state = {f"{a}_ee_pose": s["endpose"][a] for a in ("left", "right")}
    ours = calib.policy_calibration(state, {c: (240, 320, 3) for c in calib.CAMERAS}, aloha.CAMERAS)
    names = {"cam_head": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
    sim = {c: {"intrinsic_matrix": np.array(s["cameras"][n]["intrinsic_cv"]),
               "extrinsic_matrix": np.array(s["cameras"][n]["cam2world_gl"])} for c, n in names.items()}
    assert max(calib.reprojection_disagreement(sim, ours).values()) < 0.01


def test_the_wrist_camera_sits_on_its_own_mount():
    mount = aloha.CAMERAS.wrist_mount
    np.testing.assert_allclose(mount[:3, 3], [0.07, 0.032, 0.065], atol=1e-9)
    looking = -mount[:3, 2]  # OpenGL cameras look along -z
    assert math.degrees(math.atan2(-looking[2], looking[0])) == pytest.approx(math.degrees(0.4), abs=1e-3)


# -- the controller with this body -------------------------------------------------------------------------------

def observation(sample=0, readings=None, step=0, limit=500):
    s = FIXTURE["samples"][sample]
    rng = np.random.default_rng(sample)
    raw = {"observation": {n: {"rgb": rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), **s["cameras"][n]}
                           for n in ("head_camera", "left_camera", "right_camera")},
           "joint_action": {"left_gripper": 1.0, "right_gripper": 1.0},
           "endpose": {f"{a}_endpose": s["endpose"][a] for a in ("left", "right")}}
    return convert.observation(raw, instruction="Click the bell.", measured_joints=s["real"], step=step, step_limit=limit,
                               gripper_readings=readings or s["readings"], embodiment=aloha.EMBODIMENT)


def backend(sample=0, readings=None):
    return Backend(clean_observation(observation(sample, readings), DIMS, aloha.CAMERAS), body=aloha.ALOHA_BODY)


def test_the_backend_finds_the_bases_the_table_guard_and_the_platform_block(aloha_body):
    b = backend()
    for arm in ("left", "right"):
        np.testing.assert_allclose(b.robots[arm].entity_origin_pose[:3], FIXTURE["bases"][arm][:3], atol=1e-5)
    assert b.table_guard_z == pytest.approx(0.71)
    state, _ = b.observation()
    platform = state["platform"]
    assert platform["table_surface_z_m"] == 0.74 and platform["table_surface_z_range_m"] == [0.71, 0.74]
    assert platform["table_guard_z_m"] == 0.71 and platform["open_gap_mm"] == 90.0 and platform["image_size_px"] == [320, 240]
    assert "measure it in the images" in platform["note"] and "rear arms" in platform["note"]
    left = state["state"]["left"]
    assert left["measured_gap_mm"] == pytest.approx(aloha.finger_gap_mm(FIXTURE["samples"][0]["readings"]["left"]), abs=0.05)
    assert left["possession"] == "empty" and "fingers' own measured joint positions" in left["gripper_state_semantics"]


def test_possession_from_the_exact_gap_follows_the_wrist_image_rules(aloha_body):
    b = backend()
    travel = aloha.FINGER_TRAVEL_M * 2000  # mm of gap per unit of reading
    b.cmd_g = {"left": 0.0, "right": 0.0}  # both commanded closed
    for gap, expected in ((40.0, "holding"), (0.3, "empty"), (1.2, "empty"), (3.0, "holding")):
        b.update(clean_observation(observation(readings={"left": gap / travel, "right": 0.0}), DIMS, aloha.CAMERAS))
        assert b.measured_grippers()["left"]["possession"] == expected, gap
    b.cmd_g = {"left": rg.gripper_for_gap(40.0), "right": 0.0}  # a commanded width of 40 mm, nothing squeezed
    b.update(clean_observation(observation(readings={"left": 40.0 / travel, "right": 0.0}), DIMS, aloha.CAMERAS))
    resting = b.measured_grippers()["left"]
    assert resting["possession"] == "unknown" and resting["fingers_at_command"] and "nothing squeezed" in resting["possession_basis"]
    b.update(clean_observation(observation(readings={"left": 55.0 / travel, "right": 0.0}), DIMS, aloha.CAMERAS))
    assert b.measured_grippers()["left"]["possession"] == "holding"  # stopped wider than the 40 mm commanded


def test_measured_state_reads_opening_and_the_open_hand():
    kw = dict(empty_mm=1.5, tolerance_mm=1.5, open_gap_mm=90.0)
    holding = gripper_gap.measured_state(30.0, 0.0, **kw)
    assert holding["possession"] == "holding" and holding["measured_gap_mm"] == pytest.approx(30.0)
    assert gripper_gap.measured_state(60.0, 90.0, **kw)["possession"] == "empty"  # still opening
    assert gripper_gap.measured_state(89.0, 90.0, **kw)["possession"] == "empty"  # open
    assert gripper_gap.measured_state(None, 0.0, **kw)["possession"] == "unknown"
    assert "thinner than 1.5 mm" in gripper_gap.event_text(1.0, 0.0, 0.0, gripper_gap.measured_state(0.4, 0.0, **kw))


def test_the_rear_arms_are_fixed_parts_and_the_front_arms_rest_clear_of_them(aloha_body):
    parts = aloha.FIXED_PARTS
    assert len(parts) == 16 and all(p["shape"] == "box" for p in parts)
    assert sum("rear left arm" in p["name"] for p in parts) == sum("rear right arm" in p["name"] for p in parts) == 8
    for p in parts:  # behind the front arms' bases, above the table
        assert p["center"][1] + p["size"][1] / 2 < -0.70 and p["center"][2] - p["size"][2] / 2 > 0.89
    b = backend()
    for arm in ("left", "right"):
        assert min(b._body_start(arm).values()) > scene_model.SCENE_CLEARANCE_M
    b.validate_pair(b.joints())  # the rest pose is legal


def test_an_elbow_folded_into_the_rear_arm_is_refused(aloha_body):
    """The simulator reported a contact between the left front forearm and the rear left fingers at these joints."""
    b = backend()
    q = b.joints()
    q["left"] = np.array([0.0, 0.5, 2.5, 0.0, 0.0, 0.0])
    with pytest.raises(Replan, match="rear left arm"):
        b.validate_pair(q)
    assert b.last_collision["geometry_source"].startswith("the robot's own description")


def test_the_tool_may_go_down_to_the_lowest_table_and_no_further(aloha_body):
    """The guard does not know the episode's table: it lets the fingertips down to the lowest top (0.71), never below."""
    b = backend()
    assert b.table_guard_z == pytest.approx(aloha.TABLE_SURFACE_Z - aloha.TABLE_LOWERING_M)
    assert aloha.ALOHA_BODY.table_surface_z == pytest.approx(0.71) and aloha.PLATFORM["table_surface_z_m"] == 0.74
    pointing_down = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])  # tool -z, jaw -x

    def grasp_at(z):
        def fk(arm, q):
            return (np.array([0.25, 0.0, z]), pointing_down) if arm == "right" else Backend.fk(b, arm, q)
        return fk

    rest = b.joints()
    b.fk = grasp_at(0.725)  # fingertips at 0.7124: below the nominal table, above the lowest
    b.validate_pair(rest)
    b.fk = grasp_at(0.715)  # fingertips at 0.7024
    with pytest.raises(Replan, match="penetrate the table"):
        b.validate_pair(rest)


def test_the_motion_planner_gets_the_rear_arms_as_boxes_in_each_arms_base_frame(aloha_body):
    b = backend()
    for arm in ("left", "right"):
        boxes = b.planner_obstacles(arm)
        assert len(boxes) == 16 and all(set(v) == {"dims", "pose"} for v in boxes.values())
        origin = np.asarray(b.robots[arm].entity_origin_pose, float)
        base = calib.pose_matrix(origin)
        for part, (name, box) in zip(aloha.FIXED_PARTS, boxes.items()):
            world = base @ np.r_[box["pose"][:3], 1.0]
            np.testing.assert_allclose(world[:3], part["center"], atol=1e-9)
    from worldrua.base.controller.curobo_mount import allow_fixed_table_mount

    with pytest.raises(ValueError):
        allow_fixed_table_mount(None, None, {"cuboid": {"body_x": {}}})  # the table must be there


def test_the_body_is_the_aloha_and_the_others_are_untouched():
    b = aloha.ALOHA_BODY
    assert b.arms == ("left", "right") and not b.gripper_binary and not b.measures_gap
    assert b.gripper_reading.continuous and b.gripper_reading.window == 1
    assert b.arm is aloha.ALOHA_ARM and b.cameras.image_size == (320, 240)
    assert robot_body.ROBODOJO_X5.fixed_obstacles == () and robot_body.ROBODOJO_X5.finger_face_offset_m == pytest.approx(0.0004)
    from robovolo import body as volo

    assert not volo.FRANKA_ROBOTIQ_BODY.gripper_reading.continuous and volo.FRANKA_ROBOTIQ_BODY.fixed_obstacles == ()


# -- the policy shell picks the body by the robot's name ----------------------------------------------------------

def test_the_policy_shell_picks_the_body_by_name_and_refuses_another_robots_observation():
    from robotwin.policy import model

    assert model.body_for("aloha-agilex") == ("aloha-agilex", aloha.ALOHA_BODY)
    assert model.body_for(None) == ("ARX-X5,ARX-X5,0.6", twin.ROBOTWIN_X5)
    assert model.body_for("ARX-X5, ARX-X5, 0.6")[1] is twin.ROBOTWIN_X5
    with pytest.raises(ValueError):
        model.body_for("franka-panda")
    shell = object.__new__(model.Model)
    shell.embodiment, shell.body, shell.backend = "aloha-agilex", aloha.ALOHA_BODY, None
    other = observation()
    other["additional_info"]["worldrua"]["embodiment"] = "ARX-X5,ARX-X5,0.6"
    with pytest.raises(ValueError, match="drives aloha-agilex"):
        model.Model.update_obs(shell, other)
    unnamed = observation()
    del unnamed["additional_info"]["worldrua"]["embodiment"]
    with pytest.raises(ValueError, match="names no robot"):
        model.Model.update_obs(shell, unnamed)
    previous = robot_body.use(aloha.ALOHA_BODY)
    try:
        model.Model.update_obs(shell, observation())
        assert shell.backend.body is aloha.ALOHA_BODY
        shell.backend.close()
    finally:
        robot_body.use(previous)
