"""Environment-to-WorldRUA observation and action conversion for LIBERO-Pro (pure NumPy, simulator-free testable).

Allowlisted fields sent to the policy server:
* ``vision.cam_head / cam_right_wrist``: upright top-down uint8 RGB (flipped vertically from robosuite's bottom-up
  OpenGL render buffer so pixels align to ``< 0.3 px`` with OpenGL ``cam_xpos`` / ``cam_xmat``), ``intrinsic_matrix``
  (3x3 pinhole from ``cam_fovy``) and ``extrinsic_matrix`` (4x4 camera-to-world in OpenGL axes ``+X right, +Y up, -Z view``);
* ``state.right_arm_joint_state``: 7 measured Panda joint angles (``robot0_joint_pos``);
* ``state.right_ee_joint_state``: echo of WorldRUA's last gripper command in ``[0, 1]`` (``1`` open, ``0`` closed);
* ``state.right_gripper_reading``: mean measured finger slide position in metres from ``robot0_gripper_qpos``;
* ``state.right_ee_pose``: ``panda_hand_link`` world pose ``[x, y, z, qw, qx, qy, qz]`` derived from ``robot0_eef_pos``
  (``grip_site``) and ``robot0_eef_quat`` (``right_hand`` xyzw quaternion);
* ``instruction`` / ``instructions``: the episode's natural-language instruction string;
* ``additional_info``: ``frequency`` (20 Hz) and ``worldrua`` step counter.

Never sent: object poses, BDDL predicates, depth, segmentation, suite/task names, seed, or success flags.
"""
from __future__ import annotations

import math

import numpy as np

from libero_pro.body import ARM, GRASP_OFFSET_M

CAMERAS = {
    "cam_head": ("agentview", "agentview_image"),
    "cam_right_wrist": ("robot0_eye_in_hand", "robot0_eye_in_hand_image"),
}
STATUS_KEY = "worldrua"
FREQUENCY_HZ = 20

#: Maps WorldRUA flange axes (+X tool, +Y jaw [leftfinger->rightfinger], +Z camera-side) into robosuite right_hand axes.
HAND_TO_WORLDRUA = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"LIBERO observation: {name} must be a finite {shape} array, got {arr.shape}")
    return arr.copy()


def quat_xyzw_to_matrix(quat_xyzw) -> np.ndarray:
    q = _array(np.asarray(quat_xyzw, dtype=np.float64).reshape(-1), (4,), "quat_xyzw")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    m = _array(mat, (3, 3), "rotation matrix")
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    out = np.asarray(q, dtype=np.float64)
    out /= np.linalg.norm(out)
    return out if out[0] >= 0.0 else -out


def flange_world_pose(eef_pos, eef_quat_xyzw, grasp_offset_m: float = GRASP_OFFSET_M) -> np.ndarray:
    """World pose ``[x, y, z, qw, qx, qy, qz]`` of ``panda_hand_link`` from robosuite ``eef_pos`` & ``eef_quat``."""
    grip_pos = _array(np.asarray(eef_pos, dtype=np.float64).reshape(-1), (3,), "eef_pos")
    r_hand = quat_xyzw_to_matrix(eef_quat_xyzw)
    r_flange = r_hand @ HAND_TO_WORLDRUA
    p_flange = grip_pos - float(grasp_offset_m) * r_flange[:, 0]
    return np.r_[p_flange, matrix_to_quat_wxyz(r_flange)]


def pinhole(width: int, height: int, fovy_deg: float) -> np.ndarray:
    f = 0.5 * float(height) / math.tan(math.radians(float(fovy_deg)) * 0.5)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def upright_rgb(opengl_image: np.ndarray) -> np.ndarray:
    """Flip robosuite's bottom-up OpenGL RGB image vertically to standard top-down pixel order (no horizontal mirror)."""
    img = np.asarray(opengl_image)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"expected HxWx3 RGB array, got {img.shape}")
    rgb = img[::-1, :, :3]
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(rgb.max(initial=0.0)) <= 1.0 else 1.0
        rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def gripper_slide_reading(gripper_qpos) -> float:
    """Mean per-finger slide distance (m) from ``robot0_gripper_qpos`` ``[q_left, q_right]``."""
    q = _array(np.asarray(gripper_qpos, dtype=np.float64).reshape(-1), (2,), "gripper_qpos")
    return float(np.clip(0.5 * (abs(q[0]) + abs(q[1])), 0.0, 0.045))


def observation(
    images_topdown: dict[str, np.ndarray],
    calibration: dict[str, dict[str, np.ndarray]],
    proprio: dict[str, np.ndarray],
    *,
    instruction: str,
    gripper_echo: float,
    step: int,
    step_limit: int,
    frequency: int = FREQUENCY_HZ,
    camera_names: tuple[str, ...] = ("cam_head", "cam_right_wrist"),
) -> dict:
    """Build allowlisted WorldRUA observation payload."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("an episode needs a non-empty instruction string")
    echo = float(gripper_echo)
    if not math.isfinite(echo) or not 0.0 <= echo <= 1.0:
        raise ValueError("gripper_echo outside [0, 1]")
    vision = {}
    for cam in camera_names:
        color = np.ascontiguousarray(np.asarray(images_topdown[cam], dtype=np.uint8)[..., :3])
        if color.ndim != 3 or color.shape[2] != 3:
            raise ValueError(f"{cam}: expected HxWx3 uint8 image")
        cal = calibration[cam]
        vision[cam] = {
            "color": color,
            "intrinsic_matrix": _array(cal["K"], (3, 3), f"{cam} K"),
            "extrinsic_matrix": _array(cal["cam2world_gl"], (4, 4), f"{cam} cam2world_gl"),
        }
    joints = _array(np.asarray(proprio["joint_pos"], dtype=np.float64).reshape(-1), (7,), "joint_pos")
    ee_pose = flange_world_pose(proprio["eef_pos"], proprio["eef_quat"])
    slide_m = gripper_slide_reading(proprio["gripper_qpos"])
    state = {
        f"{ARM}_arm_joint_state": joints,
        f"{ARM}_ee_joint_state": np.array([echo], dtype=np.float64),
        f"{ARM}_ee_pose": ee_pose,
        f"{ARM}_gripper_reading": np.array([slide_m], dtype=np.float64),
    }
    return {
        "data_format_version": "v1.0",
        "instruction": instruction.strip(),
        "instructions": [instruction.strip()],
        "env_idx": 0,
        "vision": vision,
        "state": state,
        "additional_info": {
            "frequency": int(frequency),
            STATUS_KEY: {"step": int(step), "step_limit": int(step_limit)},
        },
    }


def waiting(actions) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get(STATUS_KEY) == "wait"
    )


def robosuite_gripper_command(command: float, previous_command: float | None = None) -> float:
    """robosuite PandaGripper command (-1.0 opens, +1.0 closes) from WorldRUA's [0, 1] command (1 open, 0 closed)."""
    val = float(command)
    if not math.isfinite(val) or not 0.0 <= val <= 1.0:
        raise ValueError("gripper command outside [0, 1]")
    if previous_command is not None:
        prev = float(previous_command)
        if val > prev + 1e-6:
            return -1.0
        if val < prev - 1e-6:
            return 1.0
    return -1.0 if val >= 0.5 else 1.0


def joint_action(action: dict, previous_echo: float | None = None) -> tuple[np.ndarray, float]:
    """8D robosuite Panda action ``[q1..q7, grip]`` and updated gripper echo in ``[0, 1]``."""
    if not isinstance(action, dict):
        raise ValueError(f"expected action dict, got {type(action).__name__}")
    unexpected = sorted(k for k in action if not k.startswith(f"{ARM}_"))
    if unexpected:
        raise ValueError(f"single-arm platform ({ARM}); unexpected action fields {unexpected}")
    joints = _array(np.asarray(action[f"{ARM}_arm_joint_state"], dtype=np.float64).reshape(-1), (7,), "arm joints")
    grip_arr = _array(np.asarray(action[f"{ARM}_ee_joint_state"], dtype=np.float64).reshape(-1), (1,), "gripper")
    echo = float(grip_arr[0])
    grip_cmd = robosuite_gripper_command(echo, previous_echo)
    return np.r_[joints, grip_cmd], echo
