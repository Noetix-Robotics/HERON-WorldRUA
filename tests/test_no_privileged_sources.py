"""The policy side uses observations and the robot's own description only (DESIGN section 7).

Forbidden anywhere in what the policy runs or reads: object sizes or meshes from asset files, layout files or
layout statistics, fixed scene coordinates, simulator ground truth (object poses, contacts, physics) and run-time
success signals. Allowed: images, robot state, the instruction, the robot's own geometry and calibration, the
table height of the platform, the official task description the evaluator sends with the observation, and what the
planner measures itself. No text about a task is stored in the tree (tests/test_task_text.py). These tests keep the tree that way: they fail when a new data file or a reference to a
simulator-internal source appears on the policy side.
"""

import re

from tests.layout import TREE as REPO, files as tracked, path_of

#: The policy side of every platform. The XPolicyLab submission holds the first three only; the rest is then absent.
POLICY_SIDE = ("worldrua/base", "worldrua/planner", "robodojo/policy", "robotwin/policy", "robotwin/body.py",
               "robotwin/brief.py", "robotwin/aloha.py", "robotwin/robot", "robovolo/policy", "robovolo/body.py",
               "robovolo/brief.py", "robovolo/robot", "robovolo/assets", "libero_pro/policy", "libero_pro/body.py",
               "libero_pro/brief.py", "libero_pro/robot", "libero_pro/assets", "robocasa/policy", "robocasa/body.py",
               "robocasa/brief.py", "robocasa/assets")
#: Every non-code file the policy side ships, and what it is.
DATA_FILES = {
    "worldrua/base/assets/wrist_finger_silhouettes.npz": "where the robot's own fingers appear in its wrist images, per gap",
    "worldrua/base/controller/calibration/X5A.urdf": "the robot arm's description",
    "worldrua/base/controller/calibration/collision_spheres.json": "the robot arm's collision spheres",
    "worldrua/base/controller/calibration/curobo.yml": "motion planner configuration for the robot arm",
    "worldrua/base/controller/calibration/provenance.json": "where the three files above come from",
    "robodojo/policy/deploy.yml": "policy settings",
    "robodojo/policy/requirements-planner.txt": "the packages of the planner's Python environment (install.sh)",
    "robodojo/policy/.gitignore": "what install.sh and the episodes leave in the shell's folder (runtime/, runs/)",
    "robotwin/policy/deploy.yml": "policy settings (RoboTwin 2.0)",
    "robovolo/policy/deploy.yml": "policy settings (RoboVoLo)",
    "robovolo/robot/franka_robotiq.urdf": "RoboVoLo's robot arm and gripper description (Franka + Robotiq 2F-85)",
    "robovolo/robot/collision_spheres.json": "RoboVoLo's robot's collision spheres",
    "robovolo/robot/curobo.yml": "motion planner configuration for RoboVoLo's robot",
    "robovolo/robot/provenance.json": "where RoboVoLo's three robot files and the gripper constants come from",
    "robotwin/robot/aloha_arm.urdf": "the Aloha-AgileX front arm's description (RoboTwin 2.0's, one arm extracted)",
    "robotwin/robot/aloha_collision_spheres.json": "the Aloha-AgileX front arm's collision spheres",
    "robotwin/robot/aloha_curobo.yml": "motion planner configuration for the Aloha-AgileX front arm",
    "robotwin/robot/aloha_hulls.json": "the Aloha-AgileX robot's own collision hulls as the simulator cooked them",
    "robotwin/robot/provenance.json": "where the Aloha-AgileX arm files come from",
    "libero_pro/policy/deploy.yml": "policy settings (LIBERO-Pro)",
    "libero_pro/robot/franka_panda_gripper.urdf": "Franka Emika Panda + PandaGripper description (LIBERO-Pro & RoboCasa 365)",
    "libero_pro/robot/collision_spheres.json": "Franka Panda + PandaGripper collision spheres",
    "libero_pro/robot/curobo.yml": "motion planner configuration for Franka Panda + PandaGripper",
    "libero_pro/robot/provenance.json": "where the Franka Panda + PandaGripper robot files and constants come from",
    "robocasa/policy/deploy.yml": "policy settings (RoboCasa 365)",
}
#: Names of simulator-internal sources. None may appear in policy-side code or data.
FORBIDDEN = re.compile(
    r"usdz|\.usd\b|\bomni\.|isaacsim|isaaclab|\bpxr\b|prim_path|get_world_pose|object_pose|obj_pose|metadata\.json|"
    r"pose_assets|mesh_points|Assets/Object|layout_file|layouts?\.json|reward_manager|run_reward|get_score|"
    r"(?<![\w.])is_success\b|success_flag", re.IGNORECASE)
#: The one simulator asset the policy side may name: the robot's own model, from which the finger dimensions in
#: geometry_reference.md were measured (the robot's body, not a scene object).
ROBOT_MODEL = "ARX.usd"


def test_the_policy_side_ships_only_the_known_data_files():
    data = sorted(f for prefix in POLICY_SIDE for f in tracked(prefix)
                  if not f.endswith((".py", ".md", ".sh")) and "/workspace/" not in f)
    known = sorted(name for name in DATA_FILES if path_of(name).exists())  # the other platforms' files, where present
    assert data == known, "a new data file on the policy side: say what it is in DATA_FILES, or remove it"


def test_no_policy_side_file_names_a_simulator_internal_source():
    found = []
    for prefix in POLICY_SIDE:
        for name in tracked(prefix):
            if name.endswith((".npz", ".urdf")):
                continue
            text = path_of(name).read_text(errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if FORBIDDEN.search(line.replace(ROBOT_MODEL, "")):
                    found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "simulator-internal sources named on the policy side:\n" + "\n".join(found)


def test_the_observation_the_policy_accepts_is_an_allow_list():
    source = (REPO / "worldrua/base/observation.py").read_text()
    assert "Allowlisted standard observations: RGB, robot state, the instruction, the official task description" in source
    # What is read from the evaluator's observation: these keys and no others.
    keys = set(re.findall(r'obs(?:\.get\(|\[)"([a-z_]+)"', source))
    assert keys <= {"vision", "state", "instruction", "instructions", "additional_info", "extra_info"}, keys
    # Of extra_info only the official task description is read.
    assert re.findall(r'extra\.get\("([a-z_]+)"', source) == ["detailed_instruction"]


def test_the_silhouette_table_holds_the_two_fingers_only():
    import numpy as np

    with np.load(REPO / "worldrua/base/assets/wrist_finger_silhouettes.npz") as table:
        assert sorted(table.files) == ["a", "b", "gaps_mm", "rows"]  # two fingers, the gaps, the image rows


def test_no_file_of_a_running_episode_holds_the_task_name_seed_or_layout(tmp_path, monkeypatch):
    """Which task, seed and layout an episode is belongs to the evaluation's bookkeeping. The record gets it when
    the episode ends; while the episode runs, nothing in its folder says it."""
    import json

    from worldrua.base.records import EpisodeRecord

    monkeypatch.setenv("WORLDRUA_CELL", "some_task_name 7 31")
    record = EpisodeRecord(tmp_path, config={"task_name": "some_task_name", "seed": 7, "model": "m"}, instruction="Do it.",
                           brief={"source": "official", "sha256": "0" * 64, "characters": 10}, budgets={})
    record.start()
    running = (tmp_path / "episode.json").read_text()
    assert "some_task_name" not in running and json.loads(running)["cell"] is None
    record.finish(end="finish", reason="client_closed", final=True, control_steps=10, planning_rounds=1, wall_seconds=5.0)
    ended = json.loads((tmp_path / "episode.json").read_text())
    assert ended["task"] == "some_task_name" and ended["cell"] == {"task": "some_task_name", "seed": 7, "layout": 31}


def test_the_bridge_reads_nothing_of_the_environment_object_beyond_its_standard_calls():
    import importlib.util

    spec = importlib.util.spec_from_file_location("worldrua_bridge", path_of("robodojo/policy/deploy.py"))
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    touched, taken = [], []

    class Environment:
        def __getattr__(self, name):  # step_lim, success, reward_manager, layout, ...: none may be read
            touched.append(name)
            raise AttributeError(name)

        def is_episode_end(self):
            return len(taken) >= 2

        def get_obs(self):
            return {"additional_info": {"frequency": 25}}

        def take_action(self, action):
            taken.append(action)

    seen_obs = []

    class Client:
        def __init__(self):
            self.waits = 1

        def call(self, func_name, obs=None):
            if func_name == "update_obs":
                seen_obs.append(obs)
            elif func_name == "get_action":
                if self.waits:
                    self.waits -= 1
                    return [{"worldrua": "wait"}]
                return [{"a": 1}, {"a": 2}, {"a": 3}]
            return None

    bridge.eval_one_episode(Environment(), Client())
    assert seen_obs == [{"additional_info": {"frequency": 25}}]
    assert taken == [{"a": 1}, {"a": 2}]
    assert touched == []


def test_no_policy_side_file_uses_step_lim_or_remaining_control_steps():
    forbidden = re.compile(
        r"\bstep_lim\b|\bepisode_step_limit\b|\bmax_control_steps\b|\bremaining_steps\b|"
        r"\bcontrol_step_limit\b|\bcontrol_steps_remaining\b|\bcontrol_time_remaining_s\b|\bStepBudgetExhausted\b")
    found = []
    for prefix in ("worldrua/base", "worldrua/planner", "robodojo/policy"):
        for name in tracked(prefix):
            if name.endswith((".npz", ".urdf")) or name.startswith("robodojo/policy/docs/"):
                continue
            text = path_of(name).read_text(errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if forbidden.search(line):
                    found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "step_lim or remaining-step references on the policy side:\n" + "\n".join(found)


def test_no_policy_side_file_carries_rollout_tuned_constants_or_reflexes():
    forbidden = re.compile(
        r"\bDEFAULT_JOINT_SPEED_RAD_S\b|\bWORLDRUA_JOINT_SPEED_RAD_S\b|\bCONTACT_LAG_RATIO\b|\bCONTACT_LAG_FLOOR_RAD\b|"
        r"\buntil_contact\b|\bLOST_CHECKS\b|\bgrasp_missed\b|\bASYMMETRIC_CONFIDENCE\b|\boff_centre_mm\b|"
        r"\bSLIP_NOTE_MM\b|\bgap_at_grasp_mm\b|\bSTOP_SLACK_RAD\b|\bPAIR_ESCAPE_SLACK_M\b|\binside_outline\b")
    found = []
    for prefix in ("worldrua/base", "worldrua/planner", "robodojo/policy"):
        for name in tracked(prefix):
            if name.endswith((".npz", ".urdf")) or name.startswith("robodojo/policy/docs/"):
                continue
            text = path_of(name).read_text(errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if forbidden.search(line):
                    found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "rollout-tuned constants or reflexes on the policy side:\n" + "\n".join(found)


def test_x5a_urdf_wrist_limits_match_static_cad_hull_separation():
    import xml.etree.ElementTree as ET
    from pathlib import Path

    root = ET.fromstring((REPO / "worldrua/base/controller/calibration/X5A.urdf").read_text())
    limits = {j.attrib["name"]: (float(j.find("limit").attrib["lower"]), float(j.find("limit").attrib["upper"]))
              for j in root.findall("joint") if j.find("limit") is not None}
    assert limits["joint4"] == (-1.93, 1.73)
    assert limits["joint5"] == (-1.52, 1.55)
    mesh_dir = Path("/mnt/sqh/workspace/RoboDojo/third_party/curobo/robot/x5_v2/meshes")
    if not mesh_dir.is_dir():
        return
    import struct
    import numpy as np
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    def hull_verts(idx):
        raw = (mesh_dir / f"link{idx}.STL").read_bytes()
        n = struct.unpack("<I", raw[80:84])[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        pts = np.frombuffer(raw, dtype=dt, offset=84, count=n)["v"].reshape(-1, 3).astype(float)
        return pts[ConvexHull(pts).vertices]

    def separated(a, b):
        c = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        a_ub = np.vstack([np.hstack([a, -np.ones((len(a), 1)), -np.ones((len(a), 1))]),
                          np.hstack([-b, np.ones((len(b), 1)), -np.ones((len(b), 1))])])
        res = linprog(c, A_ub=a_ub, b_ub=np.zeros(len(a_ub)),
                      bounds=[(-1, 1), (-1, 1), (-1, 1), (None, None), (-1.0, None)], method="highs")
        return res.fun < -1e-6

    def tf(xyz, rpy=(0, 0, 0), axis=None, q=0.0):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        t[:3, 3] = xyz
        if axis is not None:
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(np.asarray(axis, float) * q).as_matrix()
            t = t @ r
        return t

    v3, v4, v5, v6 = (hull_verts(i) for i in (3, 4, 5, 6))
    for q in (-1.93, 1.73):
        t = tf((0.245, 0, -0.056), axis=(0, 1, 0), q=q) @ tf((0.06775, 0.0005, -0.0865), axis=(0, 0, 1), q=0.0)
        assert separated(v3, v5 @ t[:3, :3].T + t[:3, 3])
    for q in (-1.94, 1.74):
        t = tf((0.245, 0, -0.056), axis=(0, 1, 0), q=q) @ tf((0.06775, 0.0005, -0.0865), axis=(0, 0, 1), q=0.0)
        assert not separated(v3, v5 @ t[:3, :3].T + t[:3, 3])
    for q in (-1.52, 1.55):
        t = tf((0.06775, 0.0005, -0.0865), axis=(0, 0, 1), q=q) @ tf((0.02895, 0, 0.0865), rpy=(-3.1416, 0, 0))
        assert separated(v4, v6 @ t[:3, :3].T + t[:3, 3])
    for q in (-1.53, 1.56):
        t = tf((0.06775, 0.0005, -0.0865), axis=(0, 0, 1), q=q) @ tf((0.02895, 0, 0.0865), rpy=(-3.1416, 0, 0))
        assert not separated(v4, v6 @ t[:3, :3].T + t[:3, 3])
