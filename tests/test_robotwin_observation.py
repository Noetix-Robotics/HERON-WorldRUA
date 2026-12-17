"""What a RoboTwin observation becomes on its way to the planner: the environment side's allow-list
(robotwin/env/convert.py), the policy side's check of it, and the controller with RoboTwin's body."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from worldrua.base import body as robot_body
from worldrua.base import calibration as calib
from worldrua.base.controller.backend import Backend
from worldrua.base.episode import Episode
from worldrua.base.observation import clean_observation
from robotwin import body as twin
from worldrua.base.task_text import INSTRUCTION_ONLY
from robotwin.brief import SOURCE, brief
from robotwin.env import convert
from tests.conftest import LEFT_EE, RIGHT_EE

FIXTURE = json.loads((Path(__file__).with_name("fixtures") / "robotwin_calibration.json").read_text())
DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
WS = Path(__file__).resolve().parents[1] / "worldrua" / "base" / "workspace"


def raw_robotwin(sample=0, extra=True):
    """RoboTwin's get_obs() for a fixture sample, with what the policy must never receive added on top."""
    s = FIXTURE["samples"][sample]
    rng = np.random.default_rng(sample)
    observation = {}
    for name in ("head_camera", "left_camera", "right_camera"):
        observation[name] = {"rgb": rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), **s["cameras"][name]}
        if extra:
            observation[name].update(depth=np.ones((240, 320)), actor_segmentation=np.zeros((240, 320), np.int32))
    raw = {"observation": observation,
           "joint_action": {"left_arm": s["left_drive"], "left_gripper": 1.0, "right_arm": s["right_drive"],
                            "right_gripper": 1.0, "vector": s["left_drive"] + [1.0] + s["right_drive"] + [1.0]},
           "endpose": {"left_endpose": s["left_endpose"], "left_gripper": 1.0, "right_endpose": s["right_endpose"],
                       "right_gripper": 1.0}}
    if extra:
        raw.update(pointcloud=np.zeros((10, 6)), third_view_rgb=np.zeros((240, 320, 3), np.uint8),
                   task_name="stack_blocks_two", seed=100000, eval_success=False, actors={"block1": [0, 0, 0.76]})
    return raw, {"left": s["left_real"], "right": s["right_real"]}


def sent(sample=0, step=0, limit=800):
    raw, joints = raw_robotwin(sample)
    return convert.observation(raw, instruction="Stack the green block on the red block.", measured_joints=joints,
                               step=step, step_limit=limit)


def test_the_environment_sends_an_allow_list_and_nothing_else():
    obs = sent()
    assert set(obs) == {"data_format_version", "instruction", "instructions", "env_idx", "vision", "state",
                        "additional_info"}
    assert set(obs["vision"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    for camera in obs["vision"].values():
        assert set(camera) == {"color", "intrinsic_matrix", "extrinsic_matrix"}
        assert camera["color"].shape == (240, 320, 3) and camera["extrinsic_matrix"].shape == (4, 4)
    assert set(obs["state"]) == {f"{a}_{k}" for a in ("left", "right") for k in ("arm_joint_state", "ee_joint_state", "ee_pose")}
    assert obs["additional_info"] == {"frequency": 25, "worldrua": {"step": 0, "step_limit": 800}}
    text = json.dumps({k: v for k, v in obs.items() if k != "vision"}, default=lambda v: np.asarray(v).tolist())
    for word in ("depth", "segmentation", "pointcloud", "third_view", "stack_blocks_two", "100000", "success", "actors"):
        assert word not in text


def test_the_arm_joints_sent_are_the_measured_ones_not_the_drive_targets():
    obs = sent(sample=2)
    np.testing.assert_allclose(obs["state"]["right_arm_joint_state"], FIXTURE["samples"][2]["right_real"])
    assert not np.allclose(obs["state"]["right_arm_joint_state"], FIXTURE["samples"][2]["right_drive"], atol=1e-3)


def test_an_action_needs_both_arms_and_grippers_in_range():
    action = {"left_arm_joint_state": np.zeros(6), "left_ee_joint_state": np.array([1.0]),
              "right_arm_joint_state": np.arange(6) / 10, "right_ee_joint_state": np.array([0.0])}
    flat = convert.qpos_action(action)
    assert flat.shape == (14,) and flat[6] == 1.0 and flat[13] == 0.0 and flat[7:13].tolist() == pytest.approx([0, .1, .2, .3, .4, .5])
    for broken in ({k: v for k, v in action.items() if k != "right_arm_joint_state"},
                   {**action, "left_ee_joint_state": np.array([1.5])},
                   {**action, "left_arm_joint_state": np.array([0, 0, np.nan, 0, 0, 0])}):
        with pytest.raises((KeyError, ValueError)):
            convert.qpos_action(broken)
    assert convert.waiting([{"worldrua": "wait"}]) and not convert.waiting([action])


def test_the_policy_takes_the_observation_with_robotwins_cameras_and_drops_the_step_limit():
    obs = clean_observation(sent(sample=1, step=7, limit=800), DIMS, twin.CAMERAS)
    assert obs["calibration_source"] == {c: "observation" for c in calib.CAMERAS}
    assert max(obs["calibration_check_px"].values()) < 0.05
    assert obs["additional_info"] == {"frequency": 25.0}
    # with RoboDojo's camera constants the same matrices would disagree by far more than a pixel
    robodojo = clean_observation(sent(sample=1), DIMS, calib.ROBODOJO_CAMERAS)
    assert max(robodojo["calibration_check_px"].values()) > 20


@pytest.fixture
def robotwin_backend():
    previous = robot_body.use(twin.ROBOTWIN_X5)
    obs = clean_observation(sent(sample=0), DIMS, twin.CAMERAS)
    backend = Backend(obs, body=twin.ROBOTWIN_X5)
    yield backend
    backend.close()
    robot_body.use(previous)


def test_the_controller_on_robotwin_finds_the_bases_the_table_and_reports_the_gap_as_not_measured(robotwin_backend):
    b = robotwin_backend
    np.testing.assert_allclose(b.robots["left"].entity_origin_pose[:3], [-0.3, -0.35, 0.784], atol=1e-4)
    np.testing.assert_allclose(b.robots["right"].entity_origin_pose[:3], [0.3, -0.35, 0.784], atol=1e-4)
    assert b.table_guard_z == pytest.approx(0.74)
    measured = b.measured_grippers()
    for arm in ("left", "right"):
        assert measured[arm]["measured_gap_mm"] is None and measured[arm]["possession"] == "unknown"
        assert "not measured on this platform" in measured[arm]["possession_basis"]
    view, _ = b.observation()
    assert view["platform"]["table_surface_z_m"] == 0.74 and "0.74" in view["platform"]["note"]
    grasp = np.array(view["state"]["left"]["grasp_point"])
    np.testing.assert_allclose(grasp, np.array(FIXTURE["samples"][0]["left_endpose"][:3]) + [0, 0.145, 0], atol=1e-4)
    assert view["state"]["left"]["commanded_gap_mm"] == pytest.approx(88.8)


def test_a_robodojo_controller_is_unchanged_by_the_body_switch():
    obs = {"state": {"left_arm_joint_state": np.zeros(6), "right_arm_joint_state": np.zeros(6),
                     "left_ee_joint_state": np.array([1.0]), "right_ee_joint_state": np.array([1.0]),
                     "left_ee_pose": np.array(LEFT_EE), "right_ee_pose": np.array(RIGHT_EE)},
           "vision": {c: {"color": np.zeros((480, 640, 3), np.uint8)} for c in calib.CAMERAS},
           "instruction": "x", "additional_info": {"frequency": 25, "worldrua": {"step": 0, "step_limit": 550}}}
    clean = clean_observation(obs, DIMS)
    b = Backend(clean)
    try:
        assert b.body is robot_body.ROBODOJO_X5 and b.table_guard_z == pytest.approx(0.765)
        view, _ = b.observation()
        assert "platform" not in view
        assert "not measured on this platform" not in b.measured_grippers()["left"]["possession_basis"]
    finally:
        b.close()


def test_the_workspace_takes_the_platforms_table_height(tmp_path):
    spec = importlib.util.spec_from_file_location("geom_platform_test", WS / "geom.py")
    geom = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geom)
    calibration = {"cam_head": {"K": twin.CAMERAS.head_k.tolist(), "camera_to_world": twin.CAMERAS.head_pose.tolist()}}
    path = tmp_path / "observation.json"
    path.write_text(json.dumps({"calibration": calibration}))
    geom.configure(str(path))
    assert geom.TABLE_Z == 0.765
    path.write_text(json.dumps({"calibration": calibration, "platform": twin.PLATFORM}))
    geom.configure(str(path))
    assert geom.TABLE_Z == 0.74
    origin, direction = geom.camera_ray("cam_head", 160, 120)
    hit = geom.at_height(origin, direction, geom.TABLE_Z)
    # The head camera at (-0.032, -0.45, 1.35) looks along (0, 0.6, -0.8): its axis meets z = 0.74 at y = 0.0075.
    assert hit[1] == pytest.approx(-0.45 + 0.61 * 0.75, abs=1e-6)


class TwinBackend:
    """Just what Episode needs before its first request."""

    def __init__(self):
        self.steps, self.actions_sent = 0, 0
        self.raw = {"instruction": "Stack the green block on the red block."}
        self.step_phase, self.on_step_acknowledged = "initial", lambda: None
        self.held_width_mm = {"left": None, "right": None}

    def sim_time(self):
        return 0.0

    def budget_state(self):
        return {"control_steps_used": 0}


def test_an_episode_on_robotwin_takes_its_own_task_text(tmp_path):
    episode = Episode(TwinBackend(), tmp_path / "ep", {}, brief=brief())
    episode.log.close()
    assert episode.brief["source"] == SOURCE and "Step limit" not in episode.brief["text"]
    record = json.loads((tmp_path / "ep" / "episode.json").read_text())
    assert record["task_text"] == {"source": SOURCE, "sha256": None, "characters": 0}
    # Without a given text and without a description in the observation, the instruction is the whole task.
    default = Episode(TwinBackend(), tmp_path / "ep2", {})
    default.log.close()
    assert default.brief["source"] == INSTRUCTION_ONLY
