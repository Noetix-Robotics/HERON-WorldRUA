"""Unit, observation, Target50 matrix, batch, and sequestration tests for WorldRUA's RoboCasa 365 adapter."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest

from libero_pro.body import WRIST_MOUNT
from robocasa import batch as rc_batch
from robocasa import body as rc_body
from robocasa.env import convert as rc_convert
from robocasa.env import tasks as rc_tasks
from worldrua.base import body as robot_body
from worldrua.base.calibration import pose_matrix
from worldrua.base.controller.backend import Backend
from worldrua.base.observation import clean_observation
from worldrua.planner.observations import model_json, model_observation

REPO = Path(__file__).resolve().parents[1]
CASA_Q = [0.002184, -0.01984, 0.006717, -0.078602, 0.013707, 0.19517, 0.284849]
CASA_EEF_POS = np.array([2.389645, -0.322386, 1.549103])
CASA_EEF_QUAT_XYZW = np.array([0.963837, 0.257631, 0.066281, 0.015863])

ROBOCASA_INTERNALS = re.compile(
    r"_check_success|check_success|get_ep_meta|fixture_refs|PandaOmron|robocasa\.env\b|"
    r"from robocasa import env|robocasa\.lab\b|segmentation|camera_depths|target50",
    re.IGNORECASE,
)


def _casa_payload(echo: float = 0.51, step: int = 0) -> dict:
    rng = np.random.default_rng(11)
    ee_pose = rc_convert.flange_world_pose(CASA_EEF_POS, CASA_EEF_QUAT_XYZW)
    t_wrist = pose_matrix(ee_pose) @ WRIST_MOUNT
    images = {c: rng.integers(0, 255, size=(512, 512, 3), dtype=np.uint8) for c in rc_convert.CAMERA_NAMES}
    cal = {
        "cam_head": {"K": rc_body.HEAD_K, "cam2world_gl": np.eye(4)},
        "cam_front": {"K": rc_body.FRONT_K, "cam2world_gl": np.eye(4)},
        "cam_right_wrist": {"K": rc_body.WRIST_K, "cam2world_gl": t_wrist},
    }
    proprio = {
        "joint_pos": np.array(CASA_Q),
        "gripper_qpos": np.array([0.020442, -0.020494]),
        "eef_pos": CASA_EEF_POS,
        "eef_quat": CASA_EEF_QUAT_XYZW,
    }
    return rc_convert.observation(
        images,
        cal,
        proprio,
        instruction="Open the right drawer.",
        gripper_echo=echo,
        step=step,
        step_limit=900,
    )


def test_robocasa_three_camera_observation_and_panda_omron_13d_action():
    init_echo = rc_convert.initial_gripper_echo([0.020442, -0.020494])
    assert 0.49 <= init_echo <= 0.52

    previous = robot_body.use(rc_body.ROBOCASA_PANDA)
    try:
        raw = _casa_payload(echo=init_echo)
        clean = clean_observation(raw, {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))
        assert clean["calibration_check_px"]["cam_right_wrist"] < 0.05
        b = Backend(clean, body=rc_body.ROBOCASA_PANDA)
        view, vision = b.observation()
        assert list(vision) == ["cam_head", "cam_front", "cam_right_wrist"]
        assert view["state"]["left"]["absent"] is True
        assert view["state"]["right"]["measured_gap_mm"] == pytest.approx(39.9, abs=0.2)

        # Kitchen layouts face arbitrary room walls (+X/+Y/-X/-Y), so exterior cameras may face >90 deg away from _EYE4.
        # calibration_check_px must map non-finite reprojection disagreement to None and remain strict RFC-8259 JSON.
        rotated = _casa_payload(echo=init_echo)
        t_rot = np.array([[0.0, 0.0, -1.0, 2.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.5], [0.0, 0.0, 0.0, 1.0]])
        rotated["vision"]["cam_head"]["extrinsic_matrix"] = t_rot
        rotated["vision"]["cam_front"]["extrinsic_matrix"] = t_rot
        clean_rot = clean_observation(rotated, {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))
        assert clean_rot["calibration_check_px"]["cam_head"] is None
        assert clean_rot["calibration_check_px"]["cam_front"] is None
        assert clean_rot["calibration_check_px"]["cam_right_wrist"] < 0.05
        view_rot, _ = Backend(clean_rot, body=rc_body.ROBOCASA_PANDA).observation()
        encoded = model_json(model_observation(view_rot, "obs_00000"))
        assert '"cam_head":null' in encoded
    finally:
        robot_body.use(previous)

    flat_open, echo_open = rc_convert.panda_omron_action(
        {"right_arm_joint_state": CASA_Q, "right_ee_joint_state": [0.80]},
        previous_echo=init_echo,
    )
    assert flat_open.shape == (13,)
    assert np.allclose(flat_open[:7], CASA_Q)
    assert flat_open[7] == -1.0  # opening from 0.51 -> 0.80
    assert np.allclose(flat_open[8:12], 0.0) and flat_open[12] == -1.0
    assert echo_open == pytest.approx(0.80)

    target_q = np.array(CASA_Q) + 0.05
    flat_delta, _ = rc_convert.panda_omron_action(
        {"right_arm_joint_state": target_q, "right_ee_joint_state": [0.35]},
        current_joints=CASA_Q,
        previous_echo=init_echo,
    )
    assert np.allclose(flat_delta[:7], 0.05) and flat_delta[7] == 1.0

    flat_mobile, _ = rc_convert.panda_omron_action(
        {
            "right_arm_joint_state": CASA_Q,
            "right_ee_joint_state": [0.35],
            "base_vel_world": [0.30, 0.0, 0.45],
            "torso_height_m": [0.18],
        },
        current_joints=CASA_Q,
        base_kinematics={"xaxis_0": [0.0, -1.0], "xaxis_1": [1.0, 0.0], "legacy_theta_rad": 0.0, "forward_reversed": True, "torso_height_m": 0.0},
        previous_echo=0.35,
    )
    assert np.any(np.abs(flat_mobile[8:11]) > 0.25) and flat_mobile[11] == 1.0 and flat_mobile[12] == 1.0


def test_target50_matrix_has_50_tasks_and_340_cells():
    assert len(rc_tasks.ATOMIC_TASKS) == 18
    assert len(rc_tasks.COMPOSITE_SEEN_TASKS) == 16
    assert len(rc_tasks.COMPOSITE_UNSEEN_TASKS) == 16
    assert len(rc_tasks.TARGET50_TASKS) == 50 and len(set(rc_tasks.TARGET50_TASKS)) == 50

    manifest_cells = rc_batch.read_cells(None, str(REPO / "robocasa/cells/target50_340.txt"), "target", None)
    assert len(manifest_cells) == 340
    # First 50 cells cover every single Target50 task at seed 1
    assert all(c[2] == 1 for c in manifest_cells[:50]) and len({c[0] for c in manifest_cells[:50]}) == 50

    with pytest.raises(rc_tasks.Refused):
        rc_tasks.guard("OpenDrawer", "target", 1, "dev", scripted=False)
    assert rc_tasks.guard("OpenDrawer", "target", 1, "dev", scripted=True) == ("OpenDrawer", "target")
    assert rc_tasks.guard("OpenDrawer", "target", 1, "evaluation", scripted=False) == ("OpenDrawer", "target")
    assert rc_tasks.guard("OpenDrawer", "pretrain", 1, "dev", scripted=False) == ("OpenDrawer", "pretrain")


def test_robocasa_policy_side_sequestration():
    for rel in (
        "robocasa/body.py",
        "robocasa/brief.py",
        "robocasa/policy/model.py",
        "robocasa/policy/serve.py",
        "robocasa/assets/geometry_context.md",
        "robocasa/assets/geometry_reference.md",
        "robocasa/assets/geometry_evidence.md",
    ):
        text = (REPO / rel).read_text()
        assert not ROBOCASA_INTERNALS.search(text), f"forbidden simulator internal in {rel}"
        if rel.endswith(".py"):
            tree = ast.parse(text)
            mods = {n.module for n in ast.walk(tree) if isinstance(n.module if hasattr(n, "module") else None, str) and n.module}
            mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            assert not any(m.startswith(("robocasa.env", "robocasa.lab", "mujoco", "robosuite")) for m in mods)


def test_linearized_base_inverts_legacy_controller_and_preserves_direction_at_all_headings():
    # Simulate LegacyMobileBaseJointVelocityController.set_goal for both forward_reversed branches across 0..360 deg.
    xaxis_0 = np.array([0.0, -1.0])  # side joint world axis
    xaxis_1 = np.array([1.0, 0.0])   # forward joint world axis
    for rev in (True, False):
        for deg in (-150.0, -90.0, -37.0, 0.0, 45.0, 90.0, 180.0):
            th = np.radians(deg)
            v_des = np.array([0.32, -0.24, 0.6])
            cmd = rc_convert.linearized_base_command(
                v_des, xaxis_0=xaxis_0, xaxis_1=xaxis_1, legacy_theta_rad=th, forward_reversed=rev
            )
            assert np.all(np.abs(cmd) <= 1.0 + 1e-12)
            a0, a1, a2 = cmd
            if rev:
                g0 = a1 * np.cos(th) + a0 * np.sin(th)
                g1 = -a1 * np.sin(th) + a0 * np.cos(th)
            else:
                g0 = a0 * np.cos(th) - a1 * np.sin(th)
                g1 = a0 * np.sin(th) + a1 * np.cos(th)
            # Subtract 0.25 Coulomb deadzone on each joint: net velocity force must match [q0, q1] direction exactly.
            net0 = g0 - np.sign(g0) * 0.25 if abs(g0) > 1e-6 else 0.0
            net1 = g1 - np.sign(g1) * 0.25 if abs(g1) > 1e-6 else 0.0
            q0 = float(xaxis_0 @ v_des[:2])
            q1 = float(xaxis_1 @ v_des[:2])
            np.testing.assert_allclose([net0, net1], [q0, q1], atol=1e-7)
            assert a2 == pytest.approx(250.0 / 2250.0 + 0.6 / 1.5)

    # Diagonal command exceeding saturation scales uniformly rather than skewing direction.
    cmd_fast = rc_convert.linearized_base_command(
        [1.2, 0.6, 0.0], xaxis_0=[1.0, 0.0], xaxis_1=[0.0, 1.0], legacy_theta_rad=0.6, forward_reversed=True
    )
    th = 0.6
    g0 = cmd_fast[1] * np.cos(th) + cmd_fast[0] * np.sin(th)
    g1 = -cmd_fast[1] * np.sin(th) + cmd_fast[0] * np.cos(th)
    net0, net1 = g0 - 0.25, g1 - 0.25
    assert net0 / net1 == pytest.approx(2.0, rel=1e-6)
    assert rc_convert.torso_command(0.20, 0.0) == 1.0
    assert rc_convert.torso_command(0.20, 0.1995) == 0.0


def test_mobile_protocol_dock_pose_dynamic_fk_and_closed_loop_executor():
    import importlib.util
    from scipy.spatial.transform import Rotation
    from worldrua.base import protocol
    from worldrua.base.controller.executor import Executor, Replan

    spec = importlib.util.spec_from_file_location("geom_under_test", REPO / "worldrua/base/workspace/geom.py")
    geom = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geom)
    geom._CALIBRATION = {
        "cam_head": {"K": rc_body.HEAD_K.tolist(), "camera_to_world": np.array([[1, 0, 0, 2.0], [0, 1, 0, -1.0], [0, 0, 1, 1.5], [0, 0, 0, 1.0]]).tolist()},
    }
    # Regardless of (left, right) vs (right, left) order, dock_pose picks outward normal toward viewer (y = -1.0).
    d1 = geom.dock_pose([1.8, 0.0, 0.9], [2.2, 0.0, 0.9], standoff_m=0.24)
    d2 = geom.dock_pose([2.2, 0.0, 0.9], [1.8, 0.0, 0.9], standoff_m=0.24)
    assert d1 == pytest.approx(d2)
    assert d1["target_xy_m"] == pytest.approx([2.0, -0.24])
    assert d1["target_yaw_deg"] == pytest.approx(90.0)

    keep = {"command": "keep", "width_mm": None, "when": "before"}
    grp = {
        "active_arms": "none",
        "left": None,
        "right": None,
        "grippers": {"left": keep, "right": keep},
        "duration_s": 0.0,
        "base": d1,
        "torso": {"height_m": 0.20},
    }
    protocol.validate_plan({"groups": [grp]})
    with pytest.raises(protocol.ContractError, match="not both"):
        bad = dict(grp, base={"target_xy_m": [1.0, 1.0], "forward_m": -0.2})
        protocol.validate_plan({"groups": [bad]})

    # Dynamic proprioceptive base update & closed-loop Executor servoing
    previous = robot_body.use(rc_body.ROBOCASA_PANDA)
    try:
        init_echo = rc_convert.initial_gripper_echo([0.020442, -0.020494])
        clean0 = clean_observation(_casa_payload(echo=init_echo), {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))
        b = Backend(clean0, body=rc_body.ROBOCASA_PANDA)
        bp0 = b.base_pose()
        assert bp0 is not None
        home0 = np.array(b.observation()[0]["state"]["right"]["home_grasp_point"])

        # Rigidly shift + rotate + elevate robot base in simulated world and verify Backend.update tracks it cleanly.
        sim_xy = bp0["xy"].copy()
        sim_yaw = bp0["yaw_rad"]
        sim_torso = bp0["torso_m"]
        local_ee = b.geometry.frames(CASA_Q)[b.arm_model.flange_link]

        from worldrua.base.controller.robot_geometry import matrix_to_quat_wxyz

        def make_obs_at(xy, yaw, torso):
            r_base = Rotation.from_euler("z", yaw).as_matrix()
            p_base = np.array([xy[0], xy[1], rc_body.MOBILE_BASE.arm_mount_base_z_m + torso])
            world_r = r_base @ local_ee[:3, :3]
            world_p = p_base + r_base @ local_ee[:3, 3]
            raw = _casa_payload(echo=init_echo)
            raw["state"]["right_ee_pose"] = np.r_[world_p, matrix_to_quat_wxyz(world_r)]
            t_wrist = pose_matrix(raw["state"]["right_ee_pose"]) @ WRIST_MOUNT
            raw["vision"]["cam_right_wrist"]["extrinsic_matrix"] = t_wrist
            return clean_observation(raw, {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))

        def fake_step(q, g, *, base_vel_world=None, torso_height_m=None):
            nonlocal sim_xy, sim_yaw, sim_torso
            dt = b.control_dt
            if base_vel_world is not None:
                sim_xy = sim_xy + np.asarray(base_vel_world[:2], float) * dt
                sim_yaw = sim_yaw + float(base_vel_world[2]) * dt
            if torso_height_m is not None:
                err_z = float(torso_height_m) - sim_torso
                sim_torso = sim_torso + np.clip(err_z, -0.25 * dt, 0.25 * dt)
            b.steps += 1
            b.cmd_g = dict(g)
            b.update(make_obs_at(sim_xy, sim_yaw, sim_torso))

        b.step = fake_step
        ex = Executor(b)
        move_grp = {
            "active_arms": "none",
            "left": None,
            "right": None,
            "grippers": {"left": keep, "right": keep},
            "duration_s": 0.0,
            "base": {"forward_m": -0.30, "turn_deg": 90.0},
            "torso": {"height_m": 0.20},
        }
        dry = ex.dry_run({"groups": [move_grp]})
        assert dry["ok"] and dry["total_steps"] > 10
        verdict = ex.execute({"groups": [move_grp]})
        assert verdict == "COMPLETE"
        arr = ex.last_feedback["base_arrival"]
        assert arr["xy_error_mm"] < 25.0 and arr["yaw_error_deg"] < 2.0 and arr["torso_error_mm"] < 10.0
        # Body-relative home_grasp_point lifted by +0.20 m with the torso!
        home1 = np.array(b.observation()[0]["state"]["right"]["home_grasp_point"])
        assert (home1[2] - home0[2]) == pytest.approx(0.20 - bp0["torso_m"], abs=0.012)

        # Verify 14-step obstacle stall guard triggers Replan cleanly
        def stalled_step(q, g, *, base_vel_world=None, torso_height_m=None):
            b.steps += 1
            b.cmd_g = dict(g)
            b.update(make_obs_at(sim_xy, sim_yaw, sim_torso))

        b.step = stalled_step
        verdict_stall = ex.execute({"groups": [dict(move_grp, base={"forward_m": 0.50})]})
        assert verdict_stall == "REPLAN" and "stalled against an obstacle" in ex.last_replan
    finally:
        robot_body.use(previous)


def test_fixed_base_platforms_have_zero_schema_prompt_or_observation_drift(tmp_path):
    import yaml
    from libero_pro.body import LIBERO_PRO_PANDA
    from robotwin.body import ROBOTWIN_X5
    from robovolo.body import FRANKA_ROBOTIQ_BODY
    from worldrua.base import protocol
    from worldrua.planner.agent import Agent

    # Fixed-base PLAN_SCHEMA has zero mobile properties; only MOBILE_PLAN_SCHEMA exposes base/torso.
    fixed_props = set(protocol.PLAN_SCHEMA["properties"]["groups"]["items"]["properties"])
    mobile_props = set(protocol.MOBILE_PLAN_SCHEMA["properties"]["groups"]["items"]["properties"])
    assert "base" not in fixed_props and "torso" not in fixed_props
    assert {"base", "torso"} <= mobile_props

    for body_obj in (robot_body.ROBODOJO_X5, ROBOTWIN_X5, FRANKA_ROBOTIQ_BODY, LIBERO_PRO_PANDA):
        assert body_obj.mobile_base is None
    assert rc_body.ROBOCASA_PANDA.mobile_base is not None

    for shell_name in ("robodojo", "robotwin", "robovolo", "libero_pro"):
        cfg = yaml.safe_load((REPO / shell_name / "policy/deploy.yml").read_text())
        assert not cfg.get("mobile_base"), f"{shell_name} must keep mobile_base disabled"
        ag = Agent(tmp_path / shell_name, cfg)
        try:
            sub_tool = next(t for t in ag.mcp.tools.values() if t.name == "submit_trajectory")
            props = set(sub_tool.input_schema["properties"]["groups"]["items"]["properties"])
            assert "base" not in props and "torso" not in props
        finally:
            ag.events.close()
            ag.sandbox.close()

    casa_cfg = yaml.safe_load((REPO / "robocasa/policy/deploy.yml").read_text())
    assert casa_cfg.get("mobile_base") is True
    ag_casa = Agent(tmp_path / "robocasa", casa_cfg)
    try:
        sub_tool = next(t for t in ag_casa.mcp.tools.values() if t.name == "submit_trajectory")
        props = set(sub_tool.input_schema["properties"]["groups"]["items"]["properties"])
        assert {"base", "torso"} <= props
    finally:
        ag_casa.events.close()
        ag_casa.sandbox.close()

    for shared_doc in (
        "worldrua/base/assets/prompt.md",
        "worldrua/base/assets/prompt_code_motion.md",
        "worldrua/base/workspace/geometry_interfaces.md",
    ):
        txt = (REPO / shared_doc).read_text()
        assert (
            "dock_pose" not in txt
            and "route_base" not in txt
            and "torso_height_m" not in txt
            and "revolve_targets" not in txt
        )


def test_room_scale_scene_whole_body_base_check_and_route_base(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types
    from worldrua.base.controller.executor import Executor

    previous = robot_body.use(rc_body.ROBOCASA_PANDA)
    try:
        init_echo = rc_convert.initial_gripper_echo([0.020442, -0.020494])
        clean0 = clean_observation(_casa_payload(echo=init_echo), {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))
        b = Backend(clean0, body=rc_body.ROBOCASA_PANDA)
        obs_view, _ = b.observation()
        start_xy = obs_view["state"]["base"]["position_xy_m"]

        # Load workspace scene module bound to current observation at room-scale kitchen coordinates
        stub = types.ModuleType("observation_io")
        stub.state = lambda observation_id=None: obs_view
        monkeypatch.setitem(sys.modules, "observation_io", stub)
        monkeypatch.chdir(tmp_path)
        spec = importlib.util.spec_from_file_location("scene_mobile_test", REPO / "worldrua/base/workspace/scene.py")
        scene_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scene_mod)

        # 1. Room-scale peninsula (2.0 m long, placed between start_xy and far dining side) + overhead soffit (z=2.05 m)
        pen_xy = [start_xy[0] - 0.95, start_xy[1] - 0.10, 0.46]
        goal_xy = [start_xy[0] - 1.90, start_xy[1], 0.0]
        scene_mod.add("peninsula", pen_xy, [0.70, 2.00, 0.92])
        scene_mod.add("overhead_hood", [goal_xy[0] - 0.25, goal_xy[1], 2.05], [0.45, 1.20, 0.30])
        registered = {"obstacles": list(scene_mod.things().values()), "held": scene_mod.held()}

        keep = {"command": "keep", "width_mm": None, "when": "before"}
        ex = Executor(b)

        # Direct straight-line base command cuts through 'peninsula' and is refused in dry_run BEFORE moving!
        direct_grp = {
            "active_arms": "none",
            "left": None,
            "right": None,
            "grippers": {"left": keep, "right": keep},
            "duration_s": 0.0,
            "base": {"target_xy_m": goal_xy[:2], "target_yaw_deg": 180.0},
        }
        chk_bad = ex.dry_run({"groups": [direct_grp], "scene": registered})
        assert not chk_bad["ok"] and "'peninsula'" in chk_bad["reason"]

        # scene.route_base routes around the 2.0 m peninsula while clearing the elevated z=1.95 m overhead_hood!
        routed = scene_mod.route_base({"target_xy_m": goal_xy[:2], "target_yaw_deg": 180.0})
        assert "waypoints_xy_m" in routed and 1 <= len(routed["waypoints_xy_m"]) <= 6
        routed_grp = dict(direct_grp, base=routed)
        chk_ok = ex.dry_run({"groups": [routed_grp], "scene": registered})
        assert chk_ok["ok"], chk_ok

        # 2. Whole-body upper-arm / held-item check: an upper cabinet door at arm height (z=1.55 m) right at goal_xy
        # has no floor collision (z_bot = 1.30 > 0.38 m), yet validate_base_scene refuses it because the raised arm hits it!
        scene_mod.add("open_upper_door", [goal_xy[0] - 0.25, goal_xy[1], 1.55], [0.45, 1.20, 0.50])
        reg_upper = {"obstacles": list(scene_mod.things().values()), "held": scene_mod.held()}
        chk_upper = ex.dry_run({"groups": [routed_grp], "scene": reg_upper})
        assert not chk_upper["ok"] and "'open_upper_door'" in chk_upper["reason"]
    finally:
        robot_body.use(previous)


def test_compliant_joint_limit_escape_ramped_carry_dynamics_and_revolve_targets():
    import importlib.util
    from scipy.spatial.transform import Rotation
    from worldrua.base.controller.executor import Executor, Replan
    from worldrua.base.controller.robot_geometry import matrix_to_quat_wxyz

    # 1. Pure SE(3) revolve_targets preserves exact radius, axial coordinate and rigid orientation along circular arcs
    spec = importlib.util.spec_from_file_location("geom_revolve_test", REPO / "worldrua/base/workspace/geom.py")
    geom = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geom)

    hinge_pt = np.array([1.20, -0.40, 1.10])
    start_pt = np.array([1.20, -0.05, 1.10])  # R = 0.35 m from vertical hinge axis
    t0 = geom.pose_target(start_pt, tool_axis=[1.0, 0.0, 0.0], jaw_axis=[0.0, 0.0, 1.0])
    arc = geom.revolve_targets({"point": hinge_pt} if False else t0, {"point": hinge_pt}, [0.0, 0.0, 1.0], 90.0, steps=3)
    assert len(arc) == 3
    mids = [0.5 * (np.asarray(w["target_points"][0]) + np.asarray(w["target_points"][1])) for w in arc]
    for k, mid in enumerate(mids, 1):
        assert mid[2] == pytest.approx(1.10, abs=1e-9)
        assert np.linalg.norm(mid[:2] - hinge_pt[:2]) == pytest.approx(0.35, abs=1e-9)
        ang = np.degrees(np.arctan2(mid[1] - hinge_pt[1], mid[0] - hinge_pt[0]))
        assert ang == pytest.approx(90.0 + 30.0 * k, abs=1e-6)
    # Tool axis rotated 90 deg from +X to +Y at final waypoint
    tool_end = mids[-1] - np.asarray(arc[-1]["orientation_point"])
    tool_end /= np.linalg.norm(tool_end)
    assert np.allclose(tool_end, [0.0, 1.0, 0.0], atol=1e-7)

    # 2. Compliant physical joint-limit escape + ramped carry-safe base dynamics + live arm-deflection brake
    previous = robot_body.use(rc_body.ROBOCASA_PANDA)
    try:
        init_echo = rc_convert.initial_gripper_echo([0.020442, -0.020494])
        clean0 = clean_observation(_casa_payload(echo=init_echo), {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))
        b = Backend(clean0, body=rc_body.ROBOCASA_PANDA)
        jl = b.joint_limits["right"]

        # Bit-for-bit identity for in-bounds joint state
        q_in = np.array(CASA_Q, dtype=float)
        assert np.array_equal(jl.project_measured(q_in, margin=1e-5), q_in)

        # Out-of-bounds target / goal is STILL strictly rejected at POSITION_EPS (1e-6)
        q_bad_goal = q_in.copy()
        q_bad_goal[5] = jl.bounds[5, 0] - 0.005  # panda_joint6 lower limit -0.0175 rad -> -0.0225 rad
        with pytest.raises(Replan, match="target outside configured joint limit"):
            jl.validate(q_bad_goal)

        # Measured compliant stop compression (0.005 rad <= 0.06 rad) is accepted by validate_measured & projected back
        assert np.array_equal(jl.validate_measured(q_bad_goal), q_bad_goal)
        q_proj = jl.project_measured(q_bad_goal)
        assert q_proj[5] == pytest.approx(jl.bounds[5, 0], abs=1e-9)
        assert np.array_equal(q_proj[:5], q_in[:5]) and q_proj[6] == q_in[6]

        # Unphysical runaway (> 0.06 rad) is rejected even for measured state
        q_runaway = q_in.copy()
        q_runaway[5] = jl.bounds[5, 0] - 0.08
        with pytest.raises(Replan, match="exceeds compliant joint limit"):
            jl.validate_measured(q_runaway)

        # Verify Executor recovers cleanly from a compliant-stop-compressed state (0.005 rad past panda_joint6 limit)
        # AND ramps mobile base velocity smoothly with carry_speed_scale when holding an item!
        bp0 = b.base_pose()
        sim_xy = bp0["xy"].copy()
        sim_yaw = bp0["yaw_rad"]
        sim_torso = bp0["torso_m"]
        sim_q = q_bad_goal.copy()
        recorded_vels = []
        deflect_arm = False

        def make_state_obs(q_cur, xy, yaw, torso, slide_m=0.015):
            local_ee = b.geometry.frames(q_cur)[b.arm_model.flange_link]
            r_base = Rotation.from_euler("z", yaw).as_matrix()
            p_base = np.array([xy[0], xy[1], rc_body.MOBILE_BASE.arm_mount_base_z_m + torso])
            world_r = r_base @ local_ee[:3, :3]
            world_p = p_base + r_base @ local_ee[:3, 3]
            raw = _casa_payload(echo=0.0)
            raw["state"]["right_arm_joint_state"] = np.array(q_cur, dtype=float)
            raw["state"]["right_gripper_reading"] = np.array([slide_m], dtype=float)  # 30 mm gap while closed -> holding!
            raw["state"]["right_ee_pose"] = np.r_[world_p, matrix_to_quat_wxyz(world_r)]
            t_wrist = pose_matrix(raw["state"]["right_ee_pose"]) @ WRIST_MOUNT
            raw["vision"]["cam_right_wrist"]["extrinsic_matrix"] = t_wrist
            return clean_observation(raw, {"arm_dim": [7], "ee_dim": [1]}, rc_body.CAMERAS, ("right",))

        b.cmd_g["right"] = 0.0
        for _ in range(5):
            b.update(make_state_obs(sim_q, sim_xy, sim_yaw, sim_torso, slide_m=0.015))
        assert b.measured_grippers()["right"]["possession"] == "holding"

        def sim_step(q, g, *, base_vel_world=None, torso_height_m=None):
            nonlocal sim_xy, sim_yaw, sim_torso, sim_q
            dt = b.control_dt
            # Every commanded joint vector q sent by Executor is strictly inside URDF limits!
            jl.validate(q["right"])
            sim_q = np.asarray(q["right"], float).copy()
            if deflect_arm:
                sim_q[1] += 0.40  # simulate external collision deflecting arm during base motion
            if base_vel_world is not None:
                v = np.asarray(base_vel_world, float).copy()
                recorded_vels.append(v)
                sim_xy = sim_xy + v[:2] * dt
                sim_yaw = sim_yaw + float(v[2]) * dt
            b.steps += 1
            b.cmd_g = dict(g)
            b.update(make_state_obs(sim_q, sim_xy, sim_yaw, sim_torso, slide_m=0.015))

        b.step = sim_step
        ex = Executor(b)
        keep = {"command": "keep", "width_mm": None, "when": "before"}
        carry_move = {
            "active_arms": "none",
            "left": None,
            "right": None,
            "grippers": {"left": keep, "right": keep},
            "duration_s": 0.0,
            "base": {"forward_m": -0.40},
        }
        assert ex.execute({"groups": [carry_move]}) == "COMPLETE"
        speeds = [float(np.linalg.norm(v[:2])) for v in recorded_vels]
        mb = rc_body.MOBILE_BASE
        carry_v_max = mb.max_linear_speed_m_s * mb.carry_speed_scale
        carry_dv_max = mb.max_linear_accel_m_s2 * mb.carry_speed_scale * b.control_dt
        # First step starts gently (<= carry_dv_max ≈ 0.0325 m/s instead of 0.50 m/s 1g jump!) and never exceeds carry cap
        assert speeds[0] <= carry_dv_max + 1e-6
        assert max(speeds) <= carry_v_max + 1e-6

        # Live arm-deflection emergency stop during mobile base motion
        deflect_arm = True
        verdict_deflect = ex.execute({"groups": [carry_move]})
        assert verdict_deflect == "REPLAN" and "tracking deviation during mobile base" in ex.last_replan
        assert np.allclose(recorded_vels[-1], 0.0)  # braked immediately to zero!
    finally:
        robot_body.use(previous)
