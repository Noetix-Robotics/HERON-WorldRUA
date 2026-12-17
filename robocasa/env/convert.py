"""Environment-to-WorldRUA observation and action conversion for RoboCasa 365 (pure NumPy, simulator-free testable)."""
from __future__ import annotations

import numpy as np

from libero_pro.body import FINGER_FACE_OFFSET_M, FINGER_SLIDE_RANGE
from libero_pro.env import convert as panda_convert

CAMERAS = {
    "cam_head": "robot0_agentview_left",
    "cam_front": "robot0_agentview_right",
    "cam_right_wrist": "robot0_eye_in_hand",
}
CAMERA_NAMES = ("cam_head", "cam_front", "cam_right_wrist")
STATUS_KEY = panda_convert.STATUS_KEY
FREQUENCY_HZ = 20
IMAGE_SIZE = 512
DEFAULT_SPLITS = {"right": (0, 7), "right_gripper": (7, 8), "base": (8, 11), "torso": (11, 12)}
BASE_LINEAR_DEADZONE = 0.25  # 250 N Coulomb dry friction / (1000 N/(m/s) * 1.0 m/s)
BASE_YAW_DEADZONE = 250.0 / 2250.0  # 250 N*m dry friction / (1500 * 1.5 rad/s)
BASE_MAX_YAW_CTRL = 1.5  # ctrlrange [-1.5, 1.5] rad/s on joint_mobile_yaw

flange_world_pose = panda_convert.flange_world_pose
gripper_slide_reading = panda_convert.gripper_slide_reading
pinhole = panda_convert.pinhole
robosuite_gripper_command = panda_convert.robosuite_gripper_command
upright_rgb = panda_convert.upright_rgb
waiting = panda_convert.waiting


def initial_gripper_echo(gripper_qpos) -> float:
    """Normalized WorldRUA gripper echo in [0, 1] matching PandaOmron's reset finger slide (~0.0205 m -> ~0.51)."""
    slide_m = gripper_slide_reading(gripper_qpos)
    lo, hi = FINGER_SLIDE_RANGE
    return float(np.clip((slide_m - lo) / (hi - lo), 0.0, 1.0))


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
) -> dict:
    return panda_convert.observation(
        images_topdown,
        calibration,
        proprio,
        instruction=instruction,
        gripper_echo=gripper_echo,
        step=step,
        step_limit=step_limit,
        frequency=frequency,
        camera_names=CAMERA_NAMES,
    )


def linearized_base_command(
    v_world_xy_yaw,
    *,
    xaxis_0,
    xaxis_1,
    legacy_theta_rad: float = 0.0,
    forward_reversed: bool = True,
) -> np.ndarray:
    """Map desired world base velocity ``[vx_m_s, vy_m_s, wz_rad_s]`` to normalized 3D ``PandaOmron`` base command.

    Compensates 250 N per-joint Coulomb dry-friction deadzones and analytically inverts
    ``LegacyMobileBaseJointVelocityController.set_goal`` (both its ``forward_reversed`` axis swap and its ``theta``
    rotation), uniformly scaling linear velocity magnitude when needed so ``[-1, 1]`` bounds never skew direction.
    """
    v = np.asarray(v_world_xy_yaw, dtype=np.float64).reshape(3)
    if not np.isfinite(v).all():
        raise ValueError(f"Expected finite 3D base_vel_world, got {v}")
    vx, vy, wz = float(v[0]), float(v[1]), float(v[2])
    a0_world = np.asarray(xaxis_0, dtype=np.float64).reshape(-1)[:2]
    a1_world = np.asarray(xaxis_1, dtype=np.float64).reshape(-1)[:2]
    q0 = float(a0_world[0] * vx + a0_world[1] * vy)
    q1 = float(a1_world[0] * vx + a1_world[1] * vy)

    d0 = 0.0 if abs(q0) < 1e-4 else float(np.sign(q0) * BASE_LINEAR_DEADZONE)
    d1 = 0.0 if abs(q1) < 1e-4 else float(np.sign(q1) * BASE_LINEAR_DEADZONE)
    q0_eff = 0.0 if abs(q0) < 1e-4 else q0
    q1_eff = 0.0 if abs(q1) < 1e-4 else q1

    c, s = float(np.cos(legacy_theta_rad)), float(np.sin(legacy_theta_rad))
    if forward_reversed:
        # set_goal swaps [a0, a1] -> [a1, a0] then applies R(-theta): inverse is [sin*u0 + cos*u1, cos*u0 - sin*u1].
        b0 = s * d0 + c * d1
        b1 = c * d0 - s * d1
        m0 = s * q0_eff + c * q1_eff
        m1 = c * q0_eff - s * q1_eff
    else:
        # set_goal applies R(+theta): inverse is R(-theta) = [cos*u0 + sin*u1, -sin*u0 + cos*u1].
        b0 = c * d0 + s * d1
        b1 = -s * d0 + c * d1
        m0 = c * q0_eff + s * q1_eff
        m1 = -s * q0_eff + c * q1_eff

    alpha = 1.0
    for q_comp in (abs(q0_eff), abs(q1_eff)):
        if q_comp > 1e-9:
            alpha = min(alpha, (1.0 - BASE_LINEAR_DEADZONE) / q_comp)
    for b_comp, m_comp in ((b0, m0), (b1, m1)):
        if m_comp > 1e-9:
            alpha = min(alpha, max(0.0, (1.0 - b_comp) / m_comp))
        elif m_comp < -1e-9:
            alpha = min(alpha, max(0.0, (-1.0 - b_comp) / m_comp))

    cmd_0 = float(np.clip(b0 + alpha * m0, -1.0, 1.0))
    cmd_1 = float(np.clip(b1 + alpha * m1, -1.0, 1.0))
    cmd_w = (
        0.0
        if abs(wz) < 1e-4
        else float(np.clip(np.sign(wz) * (BASE_YAW_DEADZONE + abs(wz) / BASE_MAX_YAW_CTRL), -1.0, 1.0))
    )
    return np.array([cmd_0, cmd_1, cmd_w], dtype=np.float64)


def torso_command(target_height_m: float, current_height_m: float) -> float:
    """Normalized ``[-1, 1]`` delta position command for ``PandaOmron``'s vertical torso joint (0.05 m/step scale)."""
    err = float(target_height_m) - float(current_height_m)
    if abs(err) < 0.001:
        return 0.0
    return float(np.clip(err / 0.025, -1.0, 1.0))


def panda_omron_action(
    action: dict,
    *,
    current_joints=None,
    base_kinematics: dict | None = None,
    previous_echo: float | None = None,
    action_dim: int = 13,
    split_indexes: dict[str, tuple[int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    """Assemble flat ``PandaOmron`` composite action (7-DoF arm + gripper + linearized SE(2) base + vertical torso).

    When ``current_joints`` is supplied (matching ``JOINT_POSITION`` with ``input_type="delta"`` so RoboCasa's
    10-step zero-action settling during ``env.reset()`` holds the official spawn pose), the arm slice carries
    ``target_joints - current_joints``.
    """
    arm_only = {k: v for k, v in action.items() if k not in ("base_vel_world", "torso_height_m")}
    arm_and_grip, echo = panda_convert.joint_action(arm_only, previous_echo=previous_echo)
    joints, grip_cmd = arm_and_grip[:7], float(arm_and_grip[7])
    if current_joints is not None:
        cur = np.asarray(current_joints, dtype=np.float64).reshape(-1)
        if cur.size != 7 or not np.isfinite(cur).all():
            raise ValueError(f"Expected 7 finite current arm joints, got shape {cur.shape}")
        joints = joints - cur
    splits = split_indexes or DEFAULT_SPLITS
    flat = np.zeros(int(action_dim), dtype=np.float64)
    s_arm, e_arm = splits["right"]
    if e_arm - s_arm == 8:
        flat[s_arm:e_arm] = np.r_[joints, grip_cmd]
    elif e_arm - s_arm == 7:
        flat[s_arm:e_arm] = joints
        if "right_gripper" in splits:
            sg, eg = splits["right_gripper"]
            flat[sg:eg] = grip_cmd
    else:
        raise ValueError(f"unexpected PandaOmron right arm action slice ({s_arm}, {e_arm})")

    kin = base_kinematics or {}
    base_active = False
    if "base_vel_world" in action and "base" in splits:
        v_world = np.asarray(action["base_vel_world"], dtype=np.float64).reshape(3)
        base_cmd = linearized_base_command(
            v_world,
            xaxis_0=kin.get("xaxis_0", (1.0, 0.0)),
            xaxis_1=kin.get("xaxis_1", (0.0, 1.0)),
            legacy_theta_rad=float(kin.get("legacy_theta_rad", 0.0)),
            forward_reversed=bool(kin.get("forward_reversed", True)),
        )
        sb, eb = splits["base"]
        flat[sb:eb] = base_cmd
        base_active = bool(np.any(np.abs(base_cmd) > 0.0))

    torso_active = False
    if "torso_height_m" in action and "torso" in splits:
        target_tz = float(np.asarray(action["torso_height_m"], dtype=np.float64).reshape(-1)[0])
        t_cmd = torso_command(target_tz, float(kin.get("torso_height_m", 0.0)))
        st, et = splits["torso"]
        flat[st:et] = t_cmd
        torso_active = abs(t_cmd) > 0.0

    max_end = max(end for _, end in splits.values())
    if int(action_dim) > max_end:
        flat[-1] = 1.0 if (base_active or torso_active) else -1.0
    return flat, echo
