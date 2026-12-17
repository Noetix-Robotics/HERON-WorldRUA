"""LIBERO-Pro robot body: single 7-DoF Franka Emika Panda with native PandaGripper in MuJoCo.

Provenance (measured directly in MuJoCo 3.3.0 / robosuite 1.5.2 on 2026-12-10; see ``libero_pro/robot/provenance.json``):

* Arm kinematics: ``libero_pro/robot/franka_panda_gripper.urdf`` (Franka Panda joints ``panda_joint1..7`` with
  robosuite's ``right_hand`` mount at ``z = 0.1065 m``, ``quat = (0.924, 0, 0, -0.383)``). Forward kinematics agree
  with MuJoCo to ``0.0007 mm`` and ``0.0000 deg``.
* Reported link (``flange_link``): ``panda_hand_link``, sitting at ``right_hand`` / ``right_gripper`` origin and
  oriented to WorldRUA's flange convention (``+X`` tool axis toward fingertips, ``+Y`` jaw axis from ``leftfinger`` /
  ``p0`` toward ``rightfinger`` / ``p1``, ``+Z`` toward the ``eye_in_hand`` wrist camera).
* Grasp point: ``grip_site`` (``robot0_eef_pos``), ``0.0970 m`` along ``+X`` from ``panda_hand_link``. The rubber
  contact pads (16 mm x 16 mm) are centred ``3.6 mm`` behind ``grip_site`` (``[-0.0036, 0, 0]``); the fingertips reach
  ``9.3 mm`` past ``grip_site`` (``[0.0093, 0, 0]``). Because the fingers slide on a linear rail (``0..0.040 m`` each),
  closing produces zero forward advance along the tool axis.
* Gripper opening & reading: inner pad faces sit at ``y = +-(s - 0.0005)`` m for per-finger slide ``s`` in
  ``[0.0005, 0.0400]`` m (``79.0 mm`` open gap; closed on nothing settles near ``s = 0.00135 m``, ``1.7 mm`` gap).
* Support planes: LIBERO-Pro scenes place the table top at different world heights across domains (``z ~ 0.00 m``,
  ``0.43 m`` or ``0.90 m``, about ``1.2 cm`` below the arm's ``base_position[2]``), so the global controller floor
  guard is set at ``-0.02 m`` and the planner triangulates the live support plane from calibrated camera views.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from worldrua.base.body import ArmModel, Body, GripperReading
from worldrua.base.calibration import CameraModel

ROBOT = Path(__file__).with_name("robot")
ARM = "right"
IMAGE_SIZE = (256, 256)
#: Floor guard below the lowest LIBERO-Pro scene frame (low floor-table at z ~ 0.00 m).
TABLE_SURFACE_Z = -0.02
FINGER_SLIDE_RANGE = (0.0005, 0.0400)
FINGER_FACE_OFFSET_M = -0.0005
GRASP_OFFSET_M = 0.0970
FINGERTIP_REACH_M = 0.0093
PAD_CENTER_OFFSET_M = -0.0036
TRACKING_LAG_S = 0.15
ARRIVAL_TOLERANCE_M = 0.008

FRANKA_PANDA_GRIPPER = ArmModel(
    name="franka_panda-panda_gripper",
    urdf=ROBOT / "franka_panda_gripper.urdf",
    collision_spheres=ROBOT / "collision_spheres.json",
    curobo_yml=ROBOT / "curobo.yml",
    joint_names=tuple(f"panda_joint{i}" for i in range(1, 8)),
    flange_link="panda_hand_link",
    finger_links=("panda_p0_finger", "panda_p1_finger"),
    finger_joints=("panda_p0_slide", "panda_p1_slide"),
    grasp_offset_m=GRASP_OFFSET_M,
    fingertip_reach_m=FINGERTIP_REACH_M,
    finger_open_m=FINGER_SLIDE_RANGE[1],
    fingertip_center_local=(FINGERTIP_REACH_M, 0.0, 0.0),
    distal_pad_center_local=(PAD_CENTER_OFFSET_M, 0.0, 0.0),
    joint_speed_rad_s=2.0,
)


def panda_gap_mm(slide_m: float) -> float:
    """Gap between the inner finger pads (mm) from mean finger slide position (m)."""
    return float(max(0.0, 2000.0 * (float(slide_m) + FINGER_FACE_OFFSET_M)))


#: Closed on nothing stops at ~1.7 mm steady-state gap (~4.8 mm 3-step median right after closing); <= 6.0 mm is empty, >= 9.0 mm is holding.
PANDA_GRIPPER_READING = GripperReading(
    to_gap_mm=panda_gap_mm,
    empty_mm=6.0,
    holding_mm=9.0,
    window=3,
    source="the gripper's measured finger slide position",
)


def pinhole_from_fovy(width: int, height: int, fovy_deg: float) -> np.ndarray:
    f = 0.5 * float(height) / math.tan(math.radians(float(fovy_deg)) * 0.5)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=float)


#: Canonical LIBERO agentview (fovy=45 deg) and eye_in_hand (fovy=75 deg) in OpenGL camera axes (+X right, +Y up, -Z view).
#: Every observation also supplies live camera matrices directly from MuJoCo, overriding canonical head pose when perturbed.
HEAD_K = pinhole_from_fovy(*IMAGE_SIZE, 45.0)
HEAD_POSE = np.array(
    [
        [0.0, -0.6282658, 0.7779988, 0.6586132],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.7779988, 0.6282658, 1.6103500],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
WRIST_K = pinhole_from_fovy(*IMAGE_SIZE, 75.0)
WRIST_MOUNT = np.array(
    [
        [0.0, 0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.05],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

CAMERAS = CameraModel(
    IMAGE_SIZE,
    HEAD_K,
    HEAD_POSE,
    WRIST_K,
    WRIST_MOUNT,
    names=("cam_head", "cam_right_wrist"),
    wrists={"cam_right_wrist": ARM},
)

PLATFORM = {
    "name": "LIBERO-Pro (MuJoCo, single 7-DoF Franka Panda with PandaGripper)",
    "arms": [ARM],
    "table_surface_z_m": TABLE_SURFACE_Z,
    "image_size_px": list(IMAGE_SIZE),
    "grasp_regions": {
        "front_tip": [FINGERTIP_REACH_M, 0.0, 0.0],
        "distal_pad_bbox_center": [PAD_CENTER_OFFSET_M, 0.0, 0.0],
        "grasp_reference": [0.0, 0.0, 0.0],
    },
    "cameras": {
        "cam_head": "exterior view facing the workspace (calibrated per observation)",
        "cam_right_wrist": "on the right (only) hand, 50 mm forward of the palm axis looking along the fingers",
    },
    "note": (
        "This platform has ONE arm only, 'right' (a 7-DoF Franka Panda with a parallel-jaw PandaGripper); there is no "
        "left arm, so every group must have active_arms 'right' or 'none', left null and the left gripper 'keep'. The "
        "gripper only opens (79 mm between the inner pads) or closes until it meets resistance: width commands are "
        "refused. Because the fingers slide linearly on a rail (no linkage swing), closing produces zero forward "
        "advance along the tool axis; the fingertips sit 9.3 mm past the grasp point and the 16x16 mm rubber pads are "
        "centred 3.6 mm behind the grasp point. Support plane height varies across LIBERO-Pro domains (roughly "
        "z ~ 0.00 m, 0.43 m or 0.90 m, typically 1-2 cm below state.right.base_position[2]); always determine actual "
        "3D surface and target coordinates from the calibrated cam_head and cam_right_wrist observations (geom.locate) "
        "and register the measured tabletop plane in scene if needed, because geom.TABLE_Z (-0.02 m) is only a "
        "low floor guard. Possession comes from the gripper's measured finger slide position: holding at >= 9 mm gap "
        "when closed, empty at <= 6 mm."
    ),
}

LIBERO_PRO_PANDA = Body(
    name="libero_pro-franka_panda",
    table_surface_z=TABLE_SURFACE_Z,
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
)
