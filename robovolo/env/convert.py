"""What the environment side sends to WorldRUA's policy server, and how its answer becomes a RoboLab action.

Pure NumPy and Pillow (no RoboLab or simulator import), so that it is tested without the simulator.

The observation is an allow-list, built field by field from RoboLab's observation groups and the camera sensors'
calibration, in XPolicyLab's standard fields (the ones RoboDojo's evaluator gives WorldRUA), for the platform's one
arm (``right``):

* ``vision.cam_head / cam_front / cam_right_wrist``: ``color`` (uint8 RGB, scaled to 360 rows), ``intrinsic_matrix``
  (the sensor's pinhole matrix, scaled with the image) and ``extrinsic_matrix`` (camera-to-world in OpenGL axes, from
  the sensor's world position and OpenGL orientation): RoboLab's over-the-left-shoulder camera (``image_obs``), its
  front camera (``viewport_cam``) and the wrist camera (``image_obs``);
* ``state.right_arm_joint_state``: the seven measured arm joints (``proprio_obs.arm_joint_pos``);
* ``state.right_ee_joint_state``: the echo of WorldRUA's last gripper command in [0, 1] (1 open), as on RoboDojo;
* ``state.right_gripper_reading``: RoboLab's own measured finger position (``proprio_obs.gripper_pos``: the Robotiq
  finger joint over pi/4, 0 open, 1 closed, with the benchmark's noise of 0.05), the robot's own state;
* ``state.right_ee_pose``: the Robotiq base link's world pose ``[x, y, z, qw, qx, qy, qz]`` (``proprio_obs.ee_pos`` /
  ``ee_quat`` in the robot-root frame, composed with the robot's root pose);
* ``instruction`` (and ``instructions``): the task's sentence;
* ``additional_info``: WorldRUA's step clock (``frequency``, RoboLab's 15 Hz) and the status block (step, limit).

Never: depth, segmentation, the ground-truth state, object poses, the task's name or category, the trial, the
success flag or the subtask progress.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

#: RoboLab's camera (observation group, key) -> WorldRUA's camera name, in the order the planner sees them.
CAMERAS = {"cam_head": ("image_obs", "over_shoulder_left_camera"),
           "cam_front": ("viewport_cam", "egocentric_mirrored_camera"),
           "cam_right_wrist": ("image_obs", "wrist_cam")}
ARM = "right"
STATUS_KEY = "worldrua"
#: RoboLab's control step: 1/120 s physics, decimation 8.
FREQUENCY_HZ = 15
#: Images are sent at this many rows (1280x720 -> 640x360, the front camera's 864x480 -> 648x360).
SENT_ROWS = 360


def _matrix(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"RoboLab observation: {name} must be a finite {shape} array")
    return array.copy()


def quat_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_quat(m) -> np.ndarray:
    m = np.asarray(m, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def camera_to_world(position, quat_wxyz_opengl) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = quat_matrix(quat_wxyz_opengl)
    pose[:3, 3] = np.asarray(position, float)
    return pose


def scaled(color: np.ndarray, k: np.ndarray, rows: int = SENT_ROWS) -> tuple[np.ndarray, np.ndarray]:
    """The image scaled to ``rows`` rows (area filter, aspect kept) and its pinhole matrix scaled with it."""
    image = np.asarray(color)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError("expected an HxWx3 colour image")
    image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image * (255.0 if float(image.max(initial=0.0)) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    if height == rows:
        return np.ascontiguousarray(image), np.asarray(k, float).copy()
    new_w = int(round(width * rows / height))
    out = np.asarray(Image.fromarray(image).resize((new_w, rows), Image.BOX))
    k = np.asarray(k, float).copy()
    k[0, :] *= new_w / width
    k[1, :] *= rows / height
    return np.ascontiguousarray(out), k


def ee_world_pose(ee_pos, ee_quat, root_pose) -> np.ndarray:
    """The Robotiq base link's world pose from its robot-root pose and the root's world pose (7 values each)."""
    root = np.asarray(root_pose, float).reshape(-1)
    r_root = quat_matrix(root[3:7])
    position = root[:3] + r_root @ np.asarray(ee_pos, float).reshape(3)
    rotation = r_root @ quat_matrix(np.asarray(ee_quat, float).reshape(4))
    return np.r_[position, matrix_quat(rotation)]


def observation(images: dict, calibration: dict, proprio: dict, root_pose, *, instruction: str, gripper_echo: float,
                step: int, step_limit: int, frequency: int = FREQUENCY_HZ, rows: int = SENT_ROWS) -> dict:
    """The observation for WorldRUA's policy server.

    ``images`` maps WorldRUA's camera names to HxWx3 colour arrays; ``calibration`` maps them to the sensor's
    ``{'K', 'pos_w', 'quat_w_opengl'}``; ``proprio`` holds RoboLab's ``arm_joint_pos``, ``gripper_pos``, ``ee_pos`` and
    ``ee_quat`` (one environment, unbatched); ``root_pose`` is the robot root's world pose; ``gripper_echo`` WorldRUA's
    last gripper command (1 open)."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("an episode needs its instruction sentence")
    vision = {}
    for camera in CAMERAS:
        cal = calibration[camera]
        color, k = scaled(images[camera], _matrix(cal["K"], (3, 3), camera + " K"), rows)
        vision[camera] = {"color": color, "intrinsic_matrix": k,
                          "extrinsic_matrix": camera_to_world(_matrix(cal["pos_w"], (3,), camera + " position"),
                                                              _matrix(cal["quat_w_opengl"], (4,), camera + " orientation"))}
    joints = _matrix(np.asarray(proprio["arm_joint_pos"], float).reshape(-1), (7,), "arm joints")
    echo = float(gripper_echo)
    if not 0.0 <= echo <= 1.0:
        raise ValueError("gripper echo outside [0, 1]")
    pose = ee_world_pose(_matrix(np.asarray(proprio["ee_pos"], float).reshape(-1), (3,), "ee_pos"),
                         _matrix(np.asarray(proprio["ee_quat"], float).reshape(-1), (4,), "ee_quat"),
                         _matrix(np.asarray(root_pose, float).reshape(-1), (7,), "root pose"))
    reading = float(np.clip(_matrix(np.asarray(proprio["gripper_pos"], float).reshape(-1), (1,), "gripper_pos")[0], 0.0, 1.0))
    state = {f"{ARM}_arm_joint_state": joints, f"{ARM}_ee_joint_state": np.array([echo]), f"{ARM}_ee_pose": pose,
             f"{ARM}_gripper_reading": np.array([reading])}
    return {"data_format_version": "v1.0", "instruction": instruction, "instructions": [instruction], "env_idx": 0,
            "vision": vision, "state": state,
            "additional_info": {"frequency": int(frequency), STATUS_KEY: {"step": int(step), "step_limit": int(step_limit)}}}


def waiting(actions) -> bool:
    """The policy's answer that no action is ready yet (no simulator step is taken)."""
    return (isinstance(actions, (list, tuple)) and len(actions) == 1 and isinstance(actions[0], dict)
            and actions[0].get(STATUS_KEY) == "wait")


def joint_action(action: dict) -> tuple[np.ndarray, float]:
    """RoboLab's 8-value joint-position action ``[seven arm joints, gripper]`` (gripper above 0.5 closes) from one
    WorldRUA action, and WorldRUA's gripper command it carries (1 open). Nothing is filled in from the state."""
    if not isinstance(action, dict):
        raise ValueError(f"expected a joint action dict, got {type(action).__name__}")
    unexpected = sorted(k for k in action if not k.startswith(f"{ARM}_"))
    if unexpected:
        raise ValueError(f"this platform has one arm ({ARM}); unexpected action fields {unexpected}")
    joints = np.asarray(action[f"{ARM}_arm_joint_state"], dtype=np.float64).reshape(-1)
    gripper = np.asarray(action[f"{ARM}_ee_joint_state"], dtype=np.float64).reshape(-1)
    if joints.shape != (7,) or gripper.shape != (1,) or not np.isfinite(joints).all() or not np.isfinite(gripper).all():
        raise ValueError("seven finite joint targets and one finite gripper command are required")
    if not 0.0 <= gripper[0] <= 1.0:
        raise ValueError("gripper command outside [0, 1]")
    return np.r_[joints, 1.0 - gripper[0]], float(gripper[0])
