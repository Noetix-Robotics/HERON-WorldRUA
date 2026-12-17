"""RoboTwin 2.0's Aloha-AgileX, the leaderboard's robot, as a WorldRUA body (worldrua.base.body): the platform's constants.

The robot (``assets/embodiments/aloha-agilex`` of RoboTwin 2.0 at ea8b211; the shadow root
/mnt/sqh/rsi/robotwin/RoboTwin2) is a mobile base with four ARX5 arms, a camera mast and a head camera. The policy
drives the two front arms (``fl_`` = left, ``fr_`` = right); the two rear arms stay at rest. RoboTwin loads it as one
articulation (``dual_arm_embodied``) at ``robot_pose`` (0, -0.65, 0), turned 90 degrees about z.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robotwin.body import IMAGE_SIZE, SAPIEN_TO_GL, head_pose, pinhole
from worldrua.base.body import ARMS, ArmModel, Body, GripperReading
from worldrua.base.calibration import CameraModel
from worldrua.base.controller.collision import RobotGeometry

ROBOT = Path(__file__).with_name("robot")
EMBODIMENT = "aloha-agilex"
TABLE_SURFACE_Z = 0.74
TABLE_LOWERING_M = 0.03
TABLE_GUARD_Z = round(TABLE_SURFACE_Z - TABLE_LOWERING_M, 4)
GRIPPER_SCALE = (-0.01, 0.045)
FINGER_TRAVEL_M = 0.04765
FINGER_FACE_OFFSET_M = 0.0
GRASP_OFFSET_M = 0.143
FINGERTIP_REACH_M = 0.01257

ALOHA_ARM = ArmModel(
    name="aloha_agilex-arx5_front", urdf=ROBOT / "aloha_arm.urdf", collision_spheres=ROBOT / "aloha_collision_spheres.json",
    curobo_yml=ROBOT / "aloha_curobo.yml", joint_names=tuple(f"joint{i}" for i in range(1, 7)), flange_link="link6",
    finger_links=("link8", "link7"), finger_joints=("joint7", "joint8"), grasp_offset_m=GRASP_OFFSET_M,
    fingertip_reach_m=FINGERTIP_REACH_M, finger_open_m=GRIPPER_SCALE[1],
    fingertip_center_local=(0.01257, -0.0000015, 0.0), distal_pad_center_local=(0.00507, -0.0000015, -0.0013003))


def finger_gap_mm(reading: float) -> float:
    """The gap between the pads (mm) for a reading (the mean finger slide position over its travel, 0..1)."""
    return 2000.0 * (float(np.clip(reading, 0.0, 1.0)) * FINGER_TRAVEL_M + FINGER_FACE_OFFSET_M)


GRIPPER_READING = GripperReading(to_gap_mm=finger_gap_mm, empty_mm=1.5, holding_mm=1.5, window=1,
                                 source="the fingers' measured joint positions", continuous=True)


def wrist_mount() -> np.ndarray:
    """The wrist camera's pose in its arm's link6 frame (OpenGL axes), from the arm's description."""
    frames = RobotGeometry(ALOHA_ARM.urdf, ALOHA_ARM.collision_spheres, ALOHA_ARM.joint_names,
                           ALOHA_ARM.finger_joints).frames([0.0] * 6)
    mount = np.linalg.inv(frames["link6"]) @ frames["camera"]
    mount[:3, :3] = mount[:3, :3] @ SAPIEN_TO_GL
    return mount


CAMERAS = CameraModel(IMAGE_SIZE, pinhole(), head_pose(), pinhole(), wrist_mount())

REAR_PARTS = {"lr": "rear left arm", "rr": "rear right arm"}
REAR_LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7")


def rear_arm_parts(path: Path = ROBOT / "aloha_hulls.json") -> tuple:
    """One box per rear-arm link: the world bounds of its collision hull at rest (all joints 0)."""
    links = json.loads(Path(path).read_text())["links"]
    parts = []
    for prefix, arm in REAR_PARTS.items():
        for link in REAR_LINKS:
            entry = links[f"{prefix}_{link}"]
            pose = np.asarray(entry["pose_at_rest"], float)
            world = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
            points = []
            for shape in entry["shapes"]:
                local = np.asarray(shape["local_pose"], float)
                rotation = Rotation.from_quat(local[3:], scalar_first=True).as_matrix()
                vertices = np.asarray(shape["vertices"], float) @ rotation.T + local[:3]
                points.append(vertices @ world.T + pose[:3])
            points = np.vstack(points)
            lo, hi = points.min(0), points.max(0)
            parts.append({"name": f"{arm} {link}", "center": [round(float(v), 4) for v in (lo + hi) / 2],
                          "size": [round(float(v), 4) for v in (hi - lo)], "yaw_deg": 0.0, "shape": "box"})
    return tuple(parts)


FIXED_PARTS = rear_arm_parts()

PLATFORM = {
    "name": "RoboTwin 2.0, Aloha-AgileX (its two front ARX5 arms)",
    "table_surface_z_m": TABLE_SURFACE_Z,
    "table_surface_z_range_m": [TABLE_GUARD_Z, TABLE_SURFACE_Z],
    "table_guard_z_m": TABLE_GUARD_Z,
    "image_size_px": list(IMAGE_SIZE),
    "open_gap_mm": round(2000.0 * (GRIPPER_SCALE[1] + FINGER_FACE_OFFSET_M), 1),
    "grasp_regions": {"front_tip": list(ALOHA_ARM.fingertip_center_local),
                      "distal_pad_bbox_center": list(ALOHA_ARM.distal_pad_center_local)},
    "note": ("These constants of this platform replace the RoboDojo values named in your instructions and in the "
             "workspace's reference files. The robot is an Aloha-AgileX: you drive its two front ARX5 arms; its camera "
             "mast and its two rear arms (behind the front arms' bases; they never move) are part of it, and the motion "
             "layer keeps the arms clear of the rear arms. The table's top plane is at world z = 0.74 m, but in some "
             "scenes the table is lower, by up to 3 cm (its top anywhere from z = 0.71 to 0.74): measure it in the "
             "images (triangulate a mark on the table top, or where an object meets it) instead of assuming 0.74. geom "
             "uses 0.74; the motion layer's table guard lets the tool go down to z = 0.71, so a move aimed below the "
             "real table top presses on it. The three cameras give 320x240 images (their calibration is in every "
             "observation). The fingers are the same as in your instructions (front tip 12.6 mm past the grasp point); "
             "the hand opens to 90 mm. measured_gap_mm and possession come from the fingers' own measured joint "
             "positions at every control step, not from the wrist image: exact to a fraction of a millimetre; a thing "
             "thinner than about 1.5 mm reads as empty."),
}

ALOHA_BODY = Body(name="robotwin2-aloha_agilex", table_surface_z=TABLE_GUARD_Z, cameras=CAMERAS,
                  finger_joint_range=GRIPPER_SCALE, finger_joint_max=FINGER_TRAVEL_M, gap_table=None, platform=PLATFORM,
                  arm=ALOHA_ARM, arms=ARMS, gripper_reading=GRIPPER_READING, finger_face_offset_m=FINGER_FACE_OFFSET_M,
                  fixed_obstacles=FIXED_PARTS)
