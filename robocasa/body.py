"""RoboCasa 365 robot body: mobile 7-DoF Franka Panda manipulator (wheeled SE(2) base + vertical torso + PandaGripper)."""
from __future__ import annotations

import numpy as np

from libero_pro.body import (
    ARM,
    FINGER_FACE_OFFSET_M,
    FINGER_SLIDE_RANGE,
    FINGERTIP_REACH_M,
    FRANKA_PANDA_GRIPPER,
    PAD_CENTER_OFFSET_M,
    PANDA_GRIPPER_READING,
    TRACKING_LAG_S,
    WRIST_MOUNT,
    pinhole_from_fovy,
)
from worldrua.base.body import Body, MobileBaseModel
from worldrua.base.calibration import CameraModel

IMAGE_SIZE = (512, 512)
#: Floor guard (kitchen counters sit near z ~ 0.92 m, sink basins ~ 0.75 m, lower racks/drawers ~ 0.30-0.60 m).
FLOOR_GUARD_Z = 0.00
ARRIVAL_TOLERANCE_M = 0.010

#: Canonical pinhole matrices (60 deg agentview left/right, 75 deg eye_in_hand); every observation supplies live MuJoCo
#: intrinsics and extrinsics for the current kitchen layout and mobile-base spawn pose.
HEAD_K = pinhole_from_fovy(*IMAGE_SIZE, 60.0)
FRONT_K = pinhole_from_fovy(*IMAGE_SIZE, 60.0)
WRIST_K = pinhole_from_fovy(*IMAGE_SIZE, 75.0)
_EYE4 = np.eye(4, dtype=float)

CAMERAS = CameraModel(
    IMAGE_SIZE,
    HEAD_K,
    _EYE4,
    WRIST_K,
    WRIST_MOUNT,
    names=("cam_head", "cam_front", "cam_right_wrist"),
    fixed={"cam_front": (FRONT_K, _EYE4)},
    wrists={"cam_right_wrist": ARM},
)

MOBILE_BASE = MobileBaseModel(
    arm_mount_base_z_m=0.70,
    torso_range_m=(0.0, 0.34),
    footprint_x_range_m=(-0.55, 0.15),
    footprint_y_range_m=(-0.25, 0.25),
    footprint_height_m=0.38,
    yaw_pivot_x_m=-0.21,
    max_linear_speed_m_s=0.50,
    max_yaw_speed_rad_s=1.00,
    max_torso_speed_m_s=0.25,
    xy_tolerance_m=0.025,
    yaw_tolerance_deg=2.0,
    torso_tolerance_m=0.010,
    max_base_seconds=20.0,
)

PLATFORM = {
    "name": "RoboCasa 365 (MuJoCo kitchen, mobile 7-DoF Franka Panda with wheeled base, vertical torso and PandaGripper)",
    "arms": [ARM],
    "table_surface_z_m": FLOOR_GUARD_Z,
    "image_size_px": list(IMAGE_SIZE),
    "grasp_regions": {
        "front_tip": [FINGERTIP_REACH_M, 0.0, 0.0],
        "distal_pad_bbox_center": [PAD_CENTER_OFFSET_M, 0.0, 0.0],
        "grasp_reference": [0.0, 0.0, 0.0],
    },
    "cameras": {
        "cam_head": "left over-shoulder kitchen view (robot0_agentview_left, 512x512, calibrated per observation)",
        "cam_front": "right over-shoulder kitchen view (robot0_agentview_right, 512x512, calibrated per observation)",
        "cam_right_wrist": "on the right (only) hand, 50 mm forward of the palm axis looking along the fingers",
    },
    "note": (
        "This platform has ONE arm only, 'right' (a 7-DoF Franka Panda with a parallel-jaw PandaGripper mounted on a "
        "holonomic wheeled mobile base with a 0.00..0.34 m vertical torso elevator, reported in state.base); there is "
        "no left arm, so every group must have active_arms 'right' or 'none', left null and the left gripper 'keep'. "
        "Drive the mobile base or adjust the vertical torso in an action group with active_arms 'none' and duration_s 0 "
        "using group['base'] (relative {'forward_m', 'left_m', 'turn_deg'} or world {'target_xy_m', 'target_yaw_deg', "
        "'waypoints_xy_m'} from geom.dock_pose) and/or group['torso'] ({'height_m': 0.0..0.34}); always re-observe and "
        "triangulate from the new station before moving the arm, and retract the arm to its body-relative home pose "
        "(state.right.home_grasp_point) before room-scale driving. When a target station is outside the current view, "
        "back out ~0.28 m from the nearby counter before rotating 90 deg (or ~0.42 m before rotating 180 deg) so the "
        "[-0.55..+0.15] x [-0.25..+0.25] m base clears counter toe-kicks. The gripper only opens (79 mm) or closes "
        "until it clamps (width commands are refused; possession is holding at >= 9 mm gap when closed, empty at <= 6 mm). "
        "Triangulate 3D surfaces and handles directly from cam_head + cam_front via geom.locate."
    ),
}

ROBOCASA_PANDA = Body(
    name="robocasa365-franka_panda",
    table_surface_z=FLOOR_GUARD_Z,
    cameras=CAMERAS,
    finger_joint_range=FINGER_SLIDE_RANGE,
    finger_joint_max=FINGER_SLIDE_RANGE[1],
    gap_table=None,
    platform=PLATFORM,
    arm=FRANKA_PANDA_GRIPPER,
    arms=(ARM,),
    gripper_binary=True,
    tracking_lag_s=TRACKING_LAG_S,
    arrival_tolerance_m=ARRIVAL_TOLERANCE_M,
    gripper_reading=PANDA_GRIPPER_READING,
    finger_face_offset_m=FINGER_FACE_OFFSET_M,
    mobile_base=MOBILE_BASE,
)
