"""RoboTwin 2.0's two ARX X5 arms as a WorldRUA body (worldrua.base.body): the platform's constants.

The arm is RoboDojo's: RoboTwin's ``assets/embodiments/ARX-X5/X5A.urdf`` matches WorldRUA's
``controller/calibration/X5A.urdf`` (both keep the -10..10 rad placeholders on joints 1-5). Kinematics, collision
spheres, gripper and fingers stay Q0-Preview's; the arm bases (RoboTwin: x = -0.3 / +0.3, y = -0.35, z = 0.784, turned
90 degrees about z) are inferred by the controller from the observed joints and link6 pose, as on RoboDojo.

What is RoboTwin's (provenance: RoboTwin 2.0 at ea8b211, the shadow root /mnt/sqh/rsi/robotwin/RoboTwin2; checked
against the simulator's own matrices in tests/test_robotwin_body.py):

* table top plane z = 0.74 m (``Base_Task.create_table_and_wall(table_height=0.74)``; ``demo_randomized`` lowers it
  by up to 3 cm per episode, ``random_table_height: 0.03``);
* cameras: the D435 profile of ``env_cfg/task_config/_camera_config.yml`` (320x240, vertical field of view 37 deg)
  for all three; the head camera fixed at (-0.032, -0.45, 1.35) looking along (0, 0.6, -0.8) with its left along
  (-1, 0, 0) (``ARX-X5/config.yml`` static_camera_list); each wrist camera on its arm's ``camera`` link (URDF joint
  ``camera_joint``: 20 deg below the tool axis), in SAPIEN's camera axes (x forward, y left, z up);
* gripper command scale: command 0..1 maps onto the finger joint -0.010..0.045 m (``gripper_scale``), the finger
  joint stops at 0.044 m (URDF ``joint7`` / ``joint8``), so the open hand is 88.8 mm wide as on RoboDojo;
* no finger silhouette table for these wrist cameras: the gap is reported as not measured.

The observation's ``platform`` block tells the planner the constants that replace RoboDojo's named in its
instructions (the table height above all).
"""

from __future__ import annotations

import math

import numpy as np

from worldrua.base.body import Body
from worldrua.base.calibration import CameraModel
from worldrua.base.controller.collision import RobotGeometry

IMAGE_SIZE = (320, 240)
FOVY_DEG = 37.0
TABLE_SURFACE_Z = 0.74
GRIPPER_SCALE = (-0.01, 0.045)
FINGER_JOINT_MAX = 0.044
HEAD_POSITION = (-0.032, -0.45, 1.35)
HEAD_FORWARD = (0.0, 0.6, -0.8)
HEAD_LEFT = (-1.0, 0.0, 0.0)
#: SAPIEN's camera axes (x forward, y left, z up) -> OpenGL camera axes (x right, y up, z backward): the columns are
#: the OpenGL axes written in the camera link's axes.
SAPIEN_TO_GL = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def pinhole(width: int = IMAGE_SIZE[0], height: int = IMAGE_SIZE[1], fovy_deg: float = FOVY_DEG) -> np.ndarray:
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def head_pose() -> np.ndarray:
    """Camera-to-world (OpenGL axes) of the fixed head camera, from its position, forward and left directions."""
    forward = np.asarray(HEAD_FORWARD, float) / np.linalg.norm(HEAD_FORWARD)
    left = np.asarray(HEAD_LEFT, float) / np.linalg.norm(HEAD_LEFT)
    x, z = -left, -forward
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, y, z])
    pose[:3, 3] = HEAD_POSITION
    return pose


def wrist_mount() -> np.ndarray:
    """The wrist camera's pose in its arm's link6 frame (OpenGL axes), from the robot description: link6 to the
    URDF's ``camera`` link (fixed joints, so any joint values give the same), then SAPIEN's camera axes."""
    frames = RobotGeometry().frames([0.0] * 6)
    mount = np.linalg.inv(frames["link6"]) @ frames["camera"]
    mount[:3, :3] = mount[:3, :3] @ SAPIEN_TO_GL
    return mount


CAMERAS = CameraModel(IMAGE_SIZE, pinhole(), head_pose(), pinhole(), wrist_mount())

PLATFORM = {
    "name": "RoboTwin 2.0, two ARX X5 arms",
    "table_surface_z_m": TABLE_SURFACE_Z,
    "image_size_px": list(IMAGE_SIZE),
    "note": ("These constants of this platform replace the RoboDojo values named in your instructions and in the "
             "workspace's reference files: the table's top plane is at world z = 0.74 m (not 0.765; geom uses 0.74), "
             "and the three cameras give 320x240 images (their calibration is in every observation). The arms, "
             "grippers and fingers are the same robot. The finger gap is not measured from the wrist images here: "
             "measured_gap_mm is null and possession unknown, so judge a grasp from the wrist image."),
}

ROBOTWIN_X5 = Body(name="robotwin2-arx_x5", table_surface_z=TABLE_SURFACE_Z, cameras=CAMERAS,
                   finger_joint_range=GRIPPER_SCALE, finger_joint_max=FINGER_JOINT_MAX, gap_table=None,
                   platform=PLATFORM)
