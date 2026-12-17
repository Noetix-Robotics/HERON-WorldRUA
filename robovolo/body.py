"""RoboVoLo's robot (RoboLab's DROID setup) as a WorldRUA body (worldrua.base.body): one Franka arm with a Robotiq
2F-85 gripper, three cameras, the platform's table.

Provenance (RoboLab v0.3.0 at /mnt/sqh/workspace/RPent/data/RoboLab, the robot and camera configuration in
``robolab/robots/droid.py`` and ``robolab/variations/camera.py``; the robot's own geometry and the table fixture
measured in the simulator on 2026-11-13, see ``robovolo/robot/provenance.json``):

* the arm: a Franka Panda (joint names ``panda_joint1..7``, the Panda's joint limits), its root at the world origin
  with identity rotation (the controller infers the base all the same); its description is
  ``robovolo/robot/franka_robotiq.urdf`` (cuRobo's Panda kinematics; forward kinematics agree with the simulated
  arm to 0.005 mm at nine configurations);
* the reported link is the Robotiq base link (RoboLab's proprioceptive ``ee_pos`` / ``ee_quat``), 18.2 mm past the
  Franka flange; its x axis points to the fingertips and its y axis from the right inner finger (p0) to the left
  inner finger (p1), the convention of WorldRUA's reported link;
* the grasp point is the centre of the finger pads, 131.1 mm along the tool axis from that link; the pads are 38 mm
  long and 22 mm wide, their inner faces 85.0 mm apart when open; the fingertips reach 19.2 mm past the grasp point
  when open and move up to 13.6 mm further toward the tips as the fingers close (the Robotiq linkage);
* the gripper only opens or closes: RoboLab's action closes the fingers for a command above 0.5 (finger joint to
  pi/4) and opens them otherwise; WorldRUA's command (1 open, 0 closed) is sent as ``1 - command``;
* the finger reading: RoboLab gives every policy the measured Robotiq finger joint over pi/4 (``gripper_pos``, noise
  0.05); the pads move on the linkage's 57.15 mm arc, inward 41.6 mm and toward the tips 13.6 mm from open (85.0 mm
  apart) to closed (1.8 mm apart), so the reading gives the gap between the pads (:func:`robotiq_gap_mm`) and with it
  possession, which the wrist images cannot give here;
* the arrival tolerance: 10 mm (the soft PD lets a hand that carries something sag 5-7 mm below its target);
* the table: the same fixture at the same height in every RoboVoLo scene, its top plane at world z = 0.003 m;
* the cameras (their calibration is also in every observation): ``cam_head`` is RoboLab's over-the-left-shoulder
  camera (the DROID exterior camera every RoboVoLo policy is given), ``cam_front`` the front camera facing the robot
  (VoLo's orchestrator is given it as its front view), ``cam_right_wrist`` the wrist camera on the Robotiq base;
  1280x720 (front 864x480) in the simulator, sent at 360 rows (640x360, front 648x360).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from worldrua.base.body import ArmModel, Body, GripperReading
from worldrua.base.calibration import CameraModel

ROBOT = Path(__file__).with_name("robot")
TABLE_SURFACE_Z = 0.003
ARM = "right"
#: WorldRUA's command scale for the Robotiq: finger slide -0.0004 .. 0.0421 m, so 0 .. 85.0 mm between the pads.
FINGER_SLIDE_RANGE = (-0.0004, 0.0421)
GRASP_OFFSET_M = 0.1311
FINGERTIP_REACH_M = 0.0192
CLOSING_ADVANCE_M = 0.0136

FRANKA_ROBOTIQ = ArmModel(
    name="franka_panda-robotiq_2f_85", urdf=ROBOT / "franka_robotiq.urdf",
    collision_spheres=ROBOT / "collision_spheres.json", curobo_yml=ROBOT / "curobo.yml",
    joint_names=tuple(f"panda_joint{i}" for i in range(1, 8)), flange_link="robotiq_base_link",
    finger_links=("robotiq_p0_finger", "robotiq_p1_finger"), finger_joints=("robotiq_p0_slide", "robotiq_p1_slide"),
    grasp_offset_m=GRASP_OFFSET_M, fingertip_reach_m=FINGERTIP_REACH_M, finger_open_m=FINGER_SLIDE_RANGE[1],
    fingertip_center_local=(FINGERTIP_REACH_M, 0.0, 0.0), distal_pad_center_local=(0.0, 0.0, 0.0),
    joint_speed_rad_s=2.0)

#: The Robotiq linkage (pads parallel, on an arc): radius, the arc's angle at open, the open pad face's distance from the
#: tool axis, and the finger joint's travel. Fitted to the simulated gripper's open and closed pad positions (probe
#: 2026-11-13: closed 41.6 mm inward and 13.6 mm forward; the 2F-85's linkage is 57.15 mm).
LINK_M, ARC_START_RAD, OPEN_FACE_M, FINGER_TRAVEL_RAD = 0.05715, 0.7079, 0.0425, math.pi / 4


def robotiq_gap_mm(reading: float) -> float:
    """The gap between the pads (mm) for RoboLab's finger reading (finger joint over pi/4: 0 open, 1 closed)."""
    theta = float(np.clip(reading, 0.0, 1.0)) * FINGER_TRAVEL_RAD
    face = OPEN_FACE_M - LINK_M * (math.sin(ARC_START_RAD) - math.sin(ARC_START_RAD - theta))
    return 2000.0 * face


#: Possession from the reading (median of three control steps; one reading is noisy by about 0.05 of the travel, 3 to
#: 5 mm of gap): a closed hand whose pads stopped at least 10 mm apart holds something, at most 6 mm apart holds
#: nothing (a closed empty hand reads 2 to 4 mm), unknown between.
GRIPPER_READING = GripperReading(to_gap_mm=robotiq_gap_mm, empty_mm=6.0, holding_mm=10.0, window=3,
                                 source="the gripper's measured finger position")
ARRIVAL_TOLERANCE_M = 0.010

#: Image sizes as sent (the environment driver scales each image to 360 rows) and the simulator's own.
SENT_ROWS = 360
SIM_SIZES = {"cam_head": (1280, 720), "cam_front": (864, 480), "cam_right_wrist": (1280, 720)}
SIZES = {name: (int(round(w * SENT_ROWS / h)), SENT_ROWS) for name, (w, h) in SIM_SIZES.items()}
#: Focal length and horizontal aperture (mm) of each camera's pinhole model.
LENSES = {"cam_head": (2.1, 5.376), "cam_front": (24.0, 20.955), "cam_right_wrist": (2.8, 5.376)}


def pinhole(camera: str) -> np.ndarray:
    """The pinhole matrix of ``camera`` for its sent image size (square pixels, principal point at the centre)."""
    width, height = SIZES[camera]
    focal, aperture = LENSES[camera]
    f = width * focal / aperture
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def pose(position, quaternion_wxyz) -> np.ndarray:
    q = np.asarray(quaternion_wxyz, float)
    w, x, y, z = q / np.linalg.norm(q)
    out = np.eye(4)
    out[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    out[:3, 3] = position
    return out


#: Camera-to-world (OpenGL axes) of the fixed cameras, and the wrist camera's pose in the Robotiq base link frame.
HEAD_POSE = pose((0.05, 0.57, 0.66), (-0.393, -0.195, 0.399, 0.805))
FRONT_POSE = pose((1.5, 0.0, 1.0), (0.653, 0.271, 0.271, 0.653))
WRIST_MOUNT = pose((0.011, -0.031, -0.074), (-0.420, 0.570, 0.576, -0.409))

CAMERAS = CameraModel(SIZES["cam_head"], pinhole("cam_head"), HEAD_POSE, pinhole("cam_right_wrist"), WRIST_MOUNT,
                      names=("cam_head", "cam_front", "cam_right_wrist"),
                      fixed={"cam_front": (pinhole("cam_front"), FRONT_POSE)},
                      wrists={"cam_right_wrist": ARM}, sizes=dict(SIZES))

PLATFORM = {
    "name": "RoboVoLo (RoboLab), one Franka arm with a Robotiq 2F-85 gripper",
    "arms": [ARM],
    "table_surface_z_m": TABLE_SURFACE_Z,
    "grasp_regions": {"front_tip": [FINGERTIP_REACH_M, 0.0, 0.0], "distal_pad_bbox_center": [0.0, 0.0, 0.0],
                      "grasp_reference": [0.0, 0.0, 0.0]},
    "cameras": {"cam_head": "fixed, over the robot's left shoulder", "cam_front": "fixed, in front of the robot facing it",
                "cam_right_wrist": "on the gripper of the right (only) arm"},
    "note": ("This platform differs from the robot named in your instructions and reference files: one arm only, "
             "'right' (a Franka arm with a Robotiq 2F-85 gripper); there is no left arm, so every group has "
             "active_arms 'right' or 'none', left null and the left gripper 'keep'. The gripper only opens (85 mm "
             "between the pads) or closes until it meets something: width commands are refused. The grasp point is "
             "the centre of the 38 mm long, 22 mm wide pads; the fingertips are 19 mm beyond it when open and move up "
             "to 14 mm further out as the fingers close, so keep the tips clear of the table when closing low. The "
             "table's top plane is world z = 0.003 m (geom uses it). Cameras: cam_head (fixed, over the robot's left "
             "shoulder), cam_front (fixed, facing the robot) and cam_right_wrist (on the gripper); their calibration "
             "is in every observation. The finger gap and possession come from the gripper's own measured finger "
             "position, not from the wrist image: a closed hand reads holding when its pads stopped at least 10 mm "
             "apart and empty at 6 mm or less (a thinner thing reads as empty), unknown between."),
}

#: RoboLab's Franka is position-controlled by a soft PD (stiffness 400, damping 80, gravity off): commanded at
#: 0.114-0.120 rad a step (1.7-1.8 rad/s) its joints trailed by 0.21-0.23 rad and still rising after five steps
#: (scripted smoke, 2026-11-13): a first-order lag of at least 0.16 s; 0.18 s is used.
TRACKING_LAG_S = 0.18

FRANKA_ROBOTIQ_BODY = Body(name="robovolo-franka_robotiq", table_surface_z=TABLE_SURFACE_Z, cameras=CAMERAS,
                           finger_joint_range=FINGER_SLIDE_RANGE, finger_joint_max=FINGER_SLIDE_RANGE[1],
                           gap_table=None, platform=PLATFORM, arm=FRANKA_ROBOTIQ, arms=(ARM,), gripper_binary=True,
                           tracking_lag_s=TRACKING_LAG_S, arrival_tolerance_m=ARRIVAL_TOLERANCE_M,
                           gripper_reading=GRIPPER_READING)


def gripper_action(command: float) -> float:
    """RoboLab's gripper action (above 0.5 closes) for WorldRUA's command (1 open, 0 closed)."""
    value = float(command)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("gripper command outside [0, 1]")
    return 1.0 - value
