"""The environment side for the leaderboard's robot: the driver runs the task config's own robot (aloha-agilex in the
official configs) unless told otherwise, sends the front arms' measured finger slides, names the robot in its status
block, and checks the robot's motion planner files before it builds a scene (robotwin/env/driver.py, convert.py,
shadow.py); the runner gives the policy server the same robot (robotwin/lab.py)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robotwin import lab
from robotwin.env import convert, driver, shadow

FIXTURE = json.loads((Path(__file__).with_name("fixtures") / "robotwin_aloha.json").read_text())
OFFICIAL = Path("/mnt/sqh/rsi/robotwin/RoboTwin2/env_cfg/task_config")


def raw(sample=0):
    s = FIXTURE["samples"][sample]
    observation = {n: {"rgb": np.zeros((240, 320, 3), np.uint8), **s["cameras"][n]}
                   for n in ("head_camera", "left_camera", "right_camera")}
    # RoboTwin also renders the Aloha's front camera; its official client never sends it, nor does WorldRUA's driver
    observation["front_camera"] = {"rgb": np.zeros((240, 320, 3), np.uint8), **s["cameras"]["head_camera"]}
    return ({"observation": observation, "joint_action": {"left_gripper": 1.0, "right_gripper": 1.0},
             "endpose": {f"{a}_endpose": s["endpose"][a] for a in ("left", "right")}}, s["real"])


def test_the_embodiment_is_the_task_configs_unless_one_is_named():
    assert driver.parse_embodiment("config") is None
    assert driver.parse_embodiment("aloha-agilex") == ("aloha-agilex",)
    assert driver.parse_embodiment("ARX-X5,ARX-X5,0.6") == ("ARX-X5", "ARX-X5", 0.6)
    assert driver.parse_embodiment(["aloha-agilex"]) == ("aloha-agilex",)
    assert driver.embodiment_name(("ARX-X5", "ARX-X5", 0.6)) == "ARX-X5,ARX-X5,0.6"
    for bad in ("a,b", "", ","):
        with pytest.raises(ValueError):
            driver.parse_embodiment(bad)
    assert driver.build_parser().parse_args(["--robotwin-root", "r", "--task", "t", "--seed", "0", "--port", "1",
                                             "--out", "o"]).embodiment == "config"


@pytest.mark.skipif(not OFFICIAL.is_dir(), reason="RoboTwin shadow root not on this machine")
def test_the_official_configs_name_the_aloha_and_the_runner_resolves_it():
    for config in ("demo_clean", "demo_randomized"):
        assert yaml.safe_load((OFFICIAL / f"{config}.yml").read_text())["embodiment"] == ["aloha-agilex"]
        assert lab.resolve_embodiment("config", str(OFFICIAL.parents[1]), config) == "aloha-agilex"
    randomized = yaml.safe_load((OFFICIAL / "demo_randomized.yml").read_text())["domain_randomization"]
    assert randomized["random_table_height"] == 0.03  # the body's table guard sits 3 cm below the nominal top


def test_the_runner_resolves_the_robot_from_the_task_config(tmp_path):
    configs = tmp_path / "env_cfg" / "task_config"
    configs.mkdir(parents=True)
    (configs / "demo_clean.yml").write_text("embodiment: [aloha-agilex]\n")
    assert lab.resolve_embodiment("config", str(tmp_path), "demo_clean") == "aloha-agilex"
    assert lab.resolve_embodiment("ARX-X5,ARX-X5,0.6", str(tmp_path), "demo_clean") == "ARX-X5,ARX-X5,0.6"
    assert lab.build_parser().parse_args(["--root", "r", "--label", "l", "--task", "t", "--seed", "0",
                                          "--gpu", "0"]).embodiment == "config"


def test_the_observation_carries_the_finger_readings_and_the_robots_name_only_when_asked():
    frame, joints = raw()
    readings = FIXTURE["samples"][0]["readings"]
    obs = convert.observation(frame, instruction="Click the bell.", measured_joints=joints, step=3, step_limit=400,
                              gripper_readings=readings, embodiment="aloha-agilex")
    assert set(obs["vision"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}  # never the front camera
    assert obs["state"]["left_gripper_reading"].tolist() == [pytest.approx(readings["left"])]
    assert obs["additional_info"]["worldrua"] == {"step": 3, "step_limit": 400, "embodiment": "aloha-agilex"}
    plain = convert.observation(frame, instruction="Click the bell.", measured_joints=joints, step=3, step_limit=400)
    assert not any(k.endswith("gripper_reading") for k in plain["state"])
    assert plain["additional_info"]["worldrua"] == {"step": 3, "step_limit": 400}
    with pytest.raises(ValueError):
        convert.observation(frame, instruction="x", measured_joints=joints, step=0, step_limit=400,
                            gripper_readings={"left": 1.2, "right": 0.5})


class Joint:
    def __init__(self, name, limits):
        self.name, self.limits = name, limits

    def get_limits(self):
        return np.array([self.limits])


def test_the_finger_reading_is_the_mean_slide_position_over_its_travel():
    joints = [Joint("fl_joint7", (0.0, 0.04765)), Joint("fl_joint8", (0.0, 0.04765)), Joint("fl_joint1", (-10, 10))]
    entity = SimpleNamespace(get_active_joints=lambda: joints, get_qpos=lambda: np.array([0.02, 0.022, 0.5]))
    robot = SimpleNamespace(left_entity=entity, right_entity=entity, left_gripper=[(joints[0], 1.0, 0.0), (joints[1], 1.0, 0.0)],
                            right_gripper=[(joints[0], 1.0, 0.0), (joints[1], 1.0, 0.0)])
    readings = driver.finger_readings(SimpleNamespace(robot=robot))
    assert readings["left"] == pytest.approx(0.042 / 2 / 0.04765)
    from robotwin.aloha import finger_gap_mm

    assert finger_gap_mm(readings["left"]) == pytest.approx(42.0)
    assert driver.FINGER_READING_ROBOTS == (("aloha-agilex",),)


def write_planner_yml(path: Path, urdf: Path, spheres: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"robot_cfg": {"kinematics": {"urdf_path": str(urdf), "collision_spheres": str(spheres)}}}))


def test_the_driver_checks_the_robots_planner_files_before_building_a_scene(tmp_path):
    robot = tmp_path / "assets" / "embodiments" / "aloha-agilex"
    urdf, spheres = tmp_path / "arm.urdf", tmp_path / "spheres.yml"
    urdf.write_text("<robot/>")
    spheres.write_text("{}")
    args = {"left_robot_file": "./assets/embodiments/aloha-agilex/", "right_robot_file": "./assets/embodiments/aloha-agilex/",
            "dual_arm_embodied": True}
    assert shadow.planner_ymls(args) == [Path("assets/embodiments/aloha-agilex/curobo_left.yml"),
                                         Path("assets/embodiments/aloha-agilex/curobo_right.yml")]
    with pytest.raises(shadow.PlannerFilesMissing, match="missing"):
        shadow.check_planner_files(args, tmp_path)
    write_planner_yml(robot / "curobo_left.yml", urdf, spheres)
    write_planner_yml(robot / "curobo_right.yml", tmp_path / "elsewhere" / "arm.urdf", spheres)
    with pytest.raises(shadow.PlannerFilesMissing, match="stale absolute path"):
        shadow.check_planner_files(args, tmp_path)
    write_planner_yml(robot / "curobo_right.yml", urdf, spheres)
    shadow.check_planner_files(args, tmp_path)
    pair = {"left_robot_file": "./assets/embodiments/ARX-X5", "right_robot_file": "./assets/embodiments/ARX-X5",
            "dual_arm_embodied": False}
    assert shadow.planner_ymls(pair) == [Path("assets/embodiments/ARX-X5/curobo.yml")]


def test_the_shadow_root_gets_links_and_its_own_planner_files(tmp_path):
    checkout = tmp_path / "checkout"
    source = checkout / "assets" / "embodiments" / "aloha-agilex"
    (source / "urdf").mkdir(parents=True)
    (source / "config.yml").write_text("urdf_path: ./urdf/a.urdf\n")
    (source / "curobo_left_tmp.yml").write_text("urdf_path: ${ASSETS_PATH}/assets/embodiments/aloha-agilex/urdf/a.urdf\n")
    (source / "curobo_left.yml").write_text("urdf_path: /stale/elsewhere/a.urdf\n")
    root = tmp_path / "shadow"
    (root / "assets" / "embodiments").mkdir(parents=True)
    (root / "assets" / "embodiments" / "aloha-agilex").symlink_to(source)
    written = shadow.regenerate(root, checkout, "aloha-agilex")
    target = root / "assets" / "embodiments" / "aloha-agilex"
    assert not target.is_symlink() and target.is_dir() and written == [target / "curobo_left.yml"]
    assert (target / "curobo_left.yml").read_text() == f"urdf_path: {checkout}/assets/embodiments/aloha-agilex/urdf/a.urdf\n"
    assert (target / "config.yml").is_symlink() and (target / "curobo_left_tmp.yml").is_symlink()
    assert (source / "curobo_left.yml").read_text() == "urdf_path: /stale/elsewhere/a.urdf\n"  # the checkout untouched
