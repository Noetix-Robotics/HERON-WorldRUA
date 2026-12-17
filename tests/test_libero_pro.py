"""Unit, kinematic, observation, batch, and sequestration tests for WorldRUA's LIBERO-Pro adapter."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from libero_pro import batch as lp_batch
from libero_pro import body as lp_body
from libero_pro.env import convert as lp_convert
from libero_pro.env import driver as lp_driver
from libero_pro.env import tasks as lp_tasks
from worldrua.base import body as robot_body
from worldrua.base.controller.backend import Backend
from worldrua.base.controller.collision import RobotGeometry
from worldrua.base.controller.executor import Executor, Replan
from worldrua.base.controller.joint_limits import JointLimits
from worldrua.base.observation import clean_observation

REPO = Path(__file__).resolve().parents[1]
PROBE_Q = [0.0, -0.161037, 0.0, -2.444597, 0.0, 2.226752, 0.785398]
PROBE_BASE = np.array([-0.66, 0.0, 0.912])
PROBE_EEF_POS = np.array([-0.208465, 0.0, 1.173279])
PROBE_EEF_QUAT_XYZW = np.array([0.999597, 0.000246, -0.0284, -7e-06])
PROBE_WRIST_POS = np.array([-0.153038, 2.5e-05, 1.267284])
PROBE_WRIST_ROT = np.array(
    [[0.000492, 0.998387, 0.056777], [-1.0, 0.000493, 0.0], [-2.8e-05, -0.056777, 0.998387]],
    dtype=float,
)

LIBERO_INTERNALS = re.compile(
    r"_check_success|check_success|bddl|pruned_init|object-state|robot0_proprio|segmentation|"
    r"libero_pro\.env\b|from libero_pro import env|libero_pro\.lab\b|liberopro|OffScreenRenderEnv",
    re.IGNORECASE,
)


def test_franka_panda_gripper_fk_and_wrist_mount_match_mujoco_probe():
    arm = lp_body.FRANKA_PANDA_GRIPPER
    geom = RobotGeometry(arm.urdf, arm.collision_spheres, arm.joint_names, arm.finger_joints)
    frames = geom.frames(PROBE_Q, lp_body.FINGER_SLIDE_RANGE[1])
    flange_local = frames[arm.flange_link]
    flange_world_pos = PROBE_BASE + flange_local[:3, 3]
    grip_world_pos = flange_world_pos + lp_body.GRASP_OFFSET_M * flange_local[:3, 0]
    assert np.linalg.norm(grip_world_pos - PROBE_EEF_POS) < 2e-5  # < 0.02 mm

    ee_pose = lp_convert.flange_world_pose(PROBE_EEF_POS, PROBE_EEF_QUAT_XYZW)
    assert np.linalg.norm(ee_pose[:3] - flange_world_pos) < 2e-5
    p0, p1 = ((np.linalg.inv(flange_local) @ frames[name])[:3, 3] for name in arm.finger_links)
    assert p0[1] < 0.0 < p1[1]
    assert (p1[1] - p0[1]) == pytest.approx(0.079, abs=1e-6)

    t_flange = np.eye(4)
    t_flange[:3, :3] = flange_local[:3, :3]
    t_flange[:3, 3] = flange_world_pos
    t_wrist = t_flange @ lp_body.WRIST_MOUNT
    assert np.linalg.norm(t_wrist[:3, 3] - PROBE_WRIST_POS) < 2e-5
    angle_err = np.degrees(np.arccos(np.clip((np.trace(t_wrist[:3, :3].T @ PROBE_WRIST_ROT) - 1.0) / 2.0, -1.0, 1.0)))
    assert angle_err < 0.05


def test_curobo_yml_and_joint_limits_are_consistent():
    arm = lp_body.FRANKA_PANDA_GRIPPER
    cfg = yaml.safe_load(arm.curobo_yml.read_text())
    kin = cfg["robot_cfg"]["kinematics"]
    assert kin["urdf_path"] == arm.urdf.name
    assert kin["tool_frames"] == [arm.flange_link]
    assert kin["cspace"]["joint_names"] == list(arm.joint_names)
    assert kin["collision_spheres"] == json.loads(arm.collision_spheres.read_text())
    limits = JointLimits.from_urdf(list(arm.joint_names), urdf=arm.urdf)
    limits.validate(np.array(PROBE_Q))


def test_panda_gripper_gap_and_directional_commands():
    previous = robot_body.use(lp_body.LIBERO_PRO_PANDA)
    try:
        from worldrua.base.controller.robot_geometry import jaw_gap_mm

        assert jaw_gap_mm(1.0) == pytest.approx(79.0)
        assert jaw_gap_mm(0.0) == pytest.approx(0.0)
    finally:
        robot_body.use(previous)

    assert lp_body.panda_gap_mm(0.0400) == pytest.approx(79.0)
    assert lp_body.panda_gap_mm(0.00135) == pytest.approx(1.7)
    # Directional hysteresis starts closing immediately on step 1 of narrow ramp (0.85 < 1.0)
    assert lp_convert.robosuite_gripper_command(0.85, previous_command=1.0) == 1.0
    # And starts opening immediately on step 1 of widen ramp (0.30 > 0.0)
    assert lp_convert.robosuite_gripper_command(0.30, previous_command=0.0) == -1.0
    assert lp_convert.robosuite_gripper_command(1.0, previous_command=1.0) == -1.0
    assert lp_convert.robosuite_gripper_command(0.0, previous_command=0.0) == 1.0


def _sample_payload(echo: float = 1.0, slide_m: float = 0.0387, step: int = 0) -> dict:
    rng = np.random.default_rng(7)
    ee_pose = lp_convert.flange_world_pose(PROBE_EEF_POS, PROBE_EEF_QUAT_XYZW)
    from worldrua.base.calibration import pose_matrix

    t_wrist = pose_matrix(ee_pose) @ lp_body.WRIST_MOUNT
    images = {
        "cam_head": rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8),
        "cam_right_wrist": rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8),
    }
    cal = {
        "cam_head": {"K": lp_body.HEAD_K, "cam2world_gl": lp_body.HEAD_POSE},
        "cam_right_wrist": {"K": lp_body.WRIST_K, "cam2world_gl": t_wrist},
    }
    proprio = {
        "joint_pos": np.array(PROBE_Q),
        "gripper_qpos": np.array([slide_m, -slide_m]),
        "eef_pos": PROBE_EEF_POS,
        "eef_quat": PROBE_EEF_QUAT_XYZW,
    }
    return lp_convert.observation(
        images,
        cal,
        proprio,
        instruction="Pick up the black bowl and place it on the plate.",
        gripper_echo=echo,
        step=step,
        step_limit=600,
    )


def test_observation_backend_and_single_arm_refusals():
    previous = robot_body.use(lp_body.LIBERO_PRO_PANDA)
    try:
        raw = _sample_payload()
        clean = clean_observation(raw, {"arm_dim": [7], "ee_dim": [1]}, lp_body.CAMERAS, ("right",))
        assert max(clean["calibration_check_px"].values()) < 0.05
        b = Backend(clean, body=lp_body.LIBERO_PRO_PANDA)
        assert np.allclose(b.robots["right"].entity_origin_pose[:3], PROBE_BASE, atol=2e-5)
        view, vision = b.observation()
        assert view["state"]["left"]["absent"] is True
        assert list(vision) == ["cam_head", "cam_right_wrist"]
        assert view["state"]["right"]["measured_gap_mm"] == pytest.approx(76.4)
        keep = {"command": "keep", "width_mm": None, "when": "after"}
        bad_width = {
            "active_arms": "none",
            "left": None,
            "right": None,
            "grippers": {"left": keep, "right": {"command": "width", "width_mm": 30.0, "when": "after"}},
            "duration_s": 0.2,
        }
        with pytest.raises(Replan, match="only opens"):
            b.refuse_unsupported(bad_width)
        exe = Executor(b)
        assert exe._gripper_step_budget(
            {"active_arms": "none", "left": None, "right": None,
             "grippers": {"left": keep, "right": {"command": "close", "width_mm": None, "when": "after"}}, "duration_s": 0.1}
        ) > 0
    finally:
        robot_body.use(previous)


def test_core_800_cells_and_sequestration():
    cells = lp_batch.read_cells(None, str(REPO / "libero_pro/cells/core_800.txt"), list(range(10)), list(range(10)))
    assert len(cells) == 800
    assert len({c[0] for c in cells}) == 8
    # First 80 cells cover all 8 suites x 10 tasks at seed 0
    assert all(c[2] == 0 for c in cells[:80]) and len({(c[0], c[1]) for c in cells[:80]}) == 80

    with pytest.raises(lp_tasks.Refused):
        lp_tasks.guard("libero_spatial_task", 0, 0, "dev", scripted=False)
    assert lp_tasks.guard("libero_spatial_task", 0, 0, "dev", scripted=True) == "libero_spatial_task"
    assert lp_tasks.guard("libero_spatial_task", 0, 0, "evaluation", scripted=False) == "libero_spatial_task"

    for rel in (
        "libero_pro/body.py",
        "libero_pro/brief.py",
        "libero_pro/policy/model.py",
        "libero_pro/policy/serve.py",
        "libero_pro/assets/geometry_context.md",
        "libero_pro/assets/geometry_reference.md",
        "libero_pro/assets/geometry_evidence.md",
    ):
        text = (REPO / rel).read_text()
        assert not LIBERO_INTERNALS.search(text), f"forbidden simulator internal in {rel}"
        if rel.endswith(".py"):
            tree = ast.parse(text)
            mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            assert not any(m.startswith(("libero_pro.env", "libero_pro.lab", "libero.", "liberopro", "mujoco", "robosuite")) for m in mods)


def test_driver_run_loop_waits_and_sends_empty_trial_end():
    class FakeClient:
        def __init__(self):
            self.calls, self.waits = [], 0

        def call(self, func_name, obs=None):
            self.calls.append((func_name, obs))
            if func_name == "get_action":
                if self.waits < 1:
                    self.waits += 1
                    return [{"worldrua": "wait"}]
                return [{"right_arm_joint_state": np.array(PROBE_Q), "right_ee_joint_state": np.array([0.0])}]
            return None

    client, stepped = FakeClient(), []
    loop = lp_driver.run_loop(
        client,
        observe=lambda echo, s: _sample_payload(echo=echo, step=s),
        act=stepped.append,
        done=lambda: len(stepped) >= 2,
        step_limit=5,
    )
    assert loop == {"steps": 2, "get_action_calls": 2, "wait_answers": 1}
    assert client.calls[0][0] == "reset" and client.calls[-1] == ("trial_end", {})
    assert all(v.shape == (8,) and v[7] == 1.0 for v in stepped)
