"""What the environment side sends to WorldRUA's policy server, and how its answer becomes a RoboTwin action.

Pure NumPy (no RoboTwin import), so that it is tested without the simulator.

The observation is an allow-list, built field by field from RoboTwin's ``get_obs()`` and the robot's measured
joints, in XPolicyLab's standard fields (the ones RoboDojo's evaluator gives WorldRUA):

* ``vision.cam_head / cam_left_wrist / cam_right_wrist``: ``color`` (RoboTwin's ``rgb``, 240x320x3 uint8),
  ``intrinsic_matrix`` (``intrinsic_cv``) and ``extrinsic_matrix`` (``cam2world_gl``: camera-to-world in OpenGL
  axes, the convention WorldRUA's calibration uses; RoboTwin's official client sends the 3x4 ``extrinsic_cv``);
* ``state.<arm>_arm_joint_state``: the six MEASURED arm joints (RoboTwin's ``joint_action`` holds the drive targets,
  which stay where they were sent when the arm is held back; RoboDojo's joint state is measured);
* ``state.<arm>_ee_joint_state``: the gripper command echo in [0, 1] (as on RoboDojo);
* ``state.<arm>_ee_pose``: link6's world pose ``[x, y, z, qw, qx, qy, qz]`` (RoboTwin's ``endpose``);
* ``instruction`` (and ``instructions``): the episode's sentence;
* ``additional_info``: WorldRUA's step clock (``frequency``) and the status block (step count, step limit).

Never: depth, segmentation, point clouds, the third view, object or actor poses, the task's name, the seed, the
success flag.
"""

from __future__ import annotations

import numpy as np

#: RoboTwin's camera names -> XPolicyLab's.
CAMERAS = {"head_camera": "cam_head", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}
ARMS = ("left", "right")
STATUS_KEY = "worldrua"
#: WorldRUA's control-step clock on RoboTwin. RoboTwin has no fixed control period: a ``qpos`` action is a
#: rest-to-rest move (TOPP, joint speed and acceleration 1 rad/s and 1 rad/s^2, 250 Hz physics) from the drive target
#: to the commanded joints (50 physics steps when the target is where the arm is). WorldRUA sends RoboDojo's 25 Hz
#: increments, so that its joint speed, ramps, settle and contact thresholds keep their meaning in control steps, the
#: unit of the step limit.
FREQUENCY_HZ = 25


def _matrix(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"RoboTwin observation: {name} must be a finite {shape} array")
    return array.copy()


def observation(raw: dict, *, instruction: str, measured_joints: dict, step: int, step_limit: int,
                frequency: int = FREQUENCY_HZ, gripper_readings: dict | None = None,
                embodiment: str | None = None) -> dict:
    """The observation for WorldRUA's policy server from RoboTwin's ``get_obs()`` and the measured arm joints (and,
    on a robot whose finger slides are read, each arm's finger reading in [0, 1])."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("an episode needs its instruction sentence")
    vision = {}
    for name, camera in CAMERAS.items():
        source = raw["observation"][name]
        color = np.asarray(source["rgb"])
        if color.ndim != 3 or color.shape[-1] != 3 or color.dtype != np.uint8:
            raise ValueError(f"RoboTwin observation: {name} rgb must be uint8 HxWx3")
        vision[camera] = {"color": np.ascontiguousarray(color),
                          "intrinsic_matrix": _matrix(source["intrinsic_cv"], (3, 3), name + " intrinsic_cv"),
                          "extrinsic_matrix": _matrix(source["cam2world_gl"], (4, 4), name + " cam2world_gl")}
    state = {}
    for arm in ARMS:
        state[f"{arm}_arm_joint_state"] = _matrix(np.asarray(measured_joints[arm], float).reshape(-1)[:6], (6,),
                                                  arm + " measured joints")
        state[f"{arm}_ee_joint_state"] = _matrix([float(np.asarray(raw["joint_action"][f"{arm}_gripper"]).reshape(-1)[0])],
                                                 (1,), arm + " gripper")
        state[f"{arm}_ee_pose"] = _matrix(np.asarray(raw["endpose"][f"{arm}_endpose"], float).reshape(-1), (7,),
                                          arm + " endpose")
        if gripper_readings is not None:
            reading = _matrix(np.asarray(gripper_readings[arm], float).reshape(-1)[:1], (1,), arm + " finger reading")
            if not 0.0 <= reading[0] <= 1.0:
                raise ValueError(f"RoboTwin observation: {arm} finger reading outside [0, 1]")
            state[f"{arm}_gripper_reading"] = reading
    status = {"step": int(step), "step_limit": int(step_limit)}
    if embodiment is not None:
        status["embodiment"] = str(embodiment)
    return {"data_format_version": "v1.0", "instruction": instruction, "instructions": [instruction], "env_idx": 0,
            "vision": vision, "state": state,
            "additional_info": {"frequency": int(frequency), STATUS_KEY: status}}


def waiting(actions) -> bool:
    """The policy's answer that no action is ready yet (no simulator step is taken)."""
    return (isinstance(actions, (list, tuple)) and len(actions) == 1 and isinstance(actions[0], dict)
            and actions[0].get(STATUS_KEY) == "wait")


def qpos_action(action: dict) -> np.ndarray:
    """RoboTwin's 14-value ``qpos`` action ``[left joints x6, left gripper, right joints x6, right gripper]`` from
    one WorldRUA action (both arms and both grippers, always: nothing is filled in from the current state)."""
    if not isinstance(action, dict):
        raise ValueError(f"expected a joint action dict, got {type(action).__name__}")
    parts = []
    for arm in ARMS:
        joints = np.asarray(action[f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)
        gripper = np.asarray(action[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)
        if joints.shape != (6,) or gripper.shape != (1,) or not np.isfinite(joints).all() or not np.isfinite(gripper).all():
            raise ValueError(f"{arm}: six finite joint targets and one finite gripper command are required")
        if not 0.0 <= gripper[0] <= 1.0:
            raise ValueError(f"{arm}: gripper command outside [0, 1]")
        parts += [joints, gripper]
    return np.concatenate(parts)
