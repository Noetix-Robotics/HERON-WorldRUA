"""What RoboTwin keeps from the agent: the withheld tasks, its task code and task texts, the task's name, the seed and
the success flag (robotwin/tasks.py, robotwin/env/driver.py, robotwin/policy/)."""

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from robotwin import tasks
from robotwin.env import driver
from tests.test_robotwin_observation import raw_robotwin

REPO = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = Path("/mnt/sqh/rsi/robotwin/RoboTwin2")
#: The policy side of the RoboTwin integration: what the policy server and the agent's process run.
POLICY_SIDE = ("robotwin/policy", "robotwin/body.py", "robotwin/brief.py", "robotwin/__init__.py")
#: RoboTwin's task code, task texts, expert outputs and simulator-only observation fields.
ROBOTWIN_INTERNALS = re.compile(
    r"(?<![/\w])envs[./]|import envs|play_once|check_success|eval_success|task_instruction|code_gen|_traj_data|scene_info|"
    r"model_data|get_actor|actor_pose|_segmentation|pointcloud|get_depth|\bdepth\b|robotwin\.env\b|robotwin_root|"
    r"description/|objects_description", re.IGNORECASE)


def test_the_withheld_tasks_are_the_preregistered_ten():
    assert len(tasks.WITHHELD) == 10 and tasks.BRINGUP not in tasks.WITHHELD and len(tasks.TASKS) == 50
    registered = tasks.preregistered_withheld()
    if registered is None:
        pytest.skip("pre-registration file not on this machine")
    assert registered == tasks.WITHHELD


def test_a_withheld_task_is_refused_outside_an_evaluation():
    for task in sorted(tasks.WITHHELD):
        with pytest.raises(tasks.Refused):
            tasks.guard(task, "dev")
        assert tasks.guard(task, "evaluation") == task
    assert tasks.guard("stack_blocks_two") == "stack_blocks_two" and tasks.guard("place_empty_cup") == "place_empty_cup"
    with pytest.raises(tasks.Refused):
        tasks.guard("no_such_task")


def test_the_driver_refuses_a_withheld_task_before_it_starts_anything(tmp_path):
    code = driver.main(["--robotwin-root", str(tmp_path / "nowhere"), "--task", "open_microwave", "--seed", "0",
                        "--port", "1", "--out", str(tmp_path / "out")])
    assert code == driver.EXIT_REFUSED and not (tmp_path / "out").exists()


def test_the_task_name_never_becomes_the_instruction():
    class Official:
        def __init__(self, sentence):
            self.sentence = sentence

        def build_instruction(self, args, info, kind, test_num, seed):
            assert test_num == driver.INSTRUCTION_TEST_NUM
            return self.sentence

    assert driver.episode_instruction(Official(" Stack the green block on the red one. "), {}, None, "seen", 1,
                                      "stack_blocks_two") == "Stack the green block on the red one."
    for fallback in ("stack_blocks_two", "", "do stack_blocks_two now"):
        with pytest.raises(RuntimeError):
            driver.episode_instruction(Official(fallback), {}, None, "seen", 1, "stack_blocks_two")


class FakeRobot:
    def __init__(self, env):
        self.env = env

    def get_left_arm_real_jointState(self):
        return [0.0] * 6 + [1.0]

    def get_right_arm_real_jointState(self):
        return [0.0] * 6 + [1.0]


class FakeTask:
    """RoboTwin's task env as the loop sees it: get_obs, take_action, take_action_cnt, step_lim, eval_success."""

    def __init__(self, success_at=None, limit=6):
        self.take_action_cnt, self.step_lim, self.eval_success = 0, limit, False
        self.success_at, self.robot, self.actions = success_at, FakeRobot(self), []

    def get_obs(self):
        return raw_robotwin(0)[0]

    def take_action(self, action, action_type="qpos"):
        assert action_type == "qpos" and np.asarray(action).shape == (14,)
        self.actions.append(np.asarray(action))
        self.take_action_cnt += 1
        if self.success_at is not None and self.take_action_cnt >= self.success_at:
            self.eval_success = True


class FakeClient:
    """Answers "wait" twice before each action, and records every call."""

    def __init__(self):
        self.calls, self.pending = [], 0

    def call(self, func_name=None, obs=None):
        self.calls.append((func_name, obs))
        if func_name == "update_obs":
            self.pending = 2
        if func_name == "get_action":
            if self.pending:
                self.pending -= 1
                return [{"worldrua": "wait"}]
            return [{"left_arm_joint_state": np.zeros(6), "left_ee_joint_state": np.array([1.0]),
                     "right_arm_joint_state": np.zeros(6), "right_ee_joint_state": np.array([1.0])}]
        return None


@pytest.mark.parametrize("success_at, steps", [(None, 6), (3, 3)])
def test_the_loop_waits_without_stepping_and_ends_with_a_payload_free_trial_end(success_at, steps):
    env, client = FakeTask(success_at), FakeClient()
    loop = driver.run_episode(env, client, "Stack the green block on the red block.", driver.Video(None))
    names = [name for name, _ in client.calls]
    assert names[0] == "reset" and names[-1] == "trial_end" and client.calls[-1][1] == {}
    assert "prepare_case" not in names
    assert env.take_action_cnt == steps and loop == {"get_action_calls": steps, "wait_answers": 2 * steps}
    # every observation sent is the allow-list, with the step count and the limit, and names no task or seed
    sent = [obs for name, obs in client.calls if name == "update_obs"]
    assert [obs["additional_info"]["worldrua"]["step"] for obs in sent] == list(range(steps))
    for obs in sent:
        assert obs["instruction"] == "Stack the green block on the red block."
        assert "stack_blocks_two" not in repr({k: v for k, v in obs.items() if k != "vision"})


def test_policy_side_robotwin_code_names_no_robotwin_internals():
    files = subprocess.run(["git", "ls-files", *POLICY_SIDE], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.split()
    assert "robotwin/policy/model.py" in files and "robotwin/body.py" in files
    found = []
    for name in files:
        for number, line in enumerate((REPO / name).read_text(errors="replace").splitlines(), 1):
            if ROBOTWIN_INTERNALS.search(line):
                found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "RoboTwin internals named on the policy side:\n" + "\n".join(found)


def test_the_policy_shell_drops_what_robotwins_own_client_would_tell_it():
    """prepare_case (the task's name and seed in RoboTwin's own client) keeps nothing; on_trial_end only resets."""
    import ast

    from robotwin.policy import model

    shell = object.__new__(model.Model)
    assert model.Model.prepare_case(shell, {"task_name": "stack_blocks_two", "seed": 100000}) is None
    assert vars(shell) == {}
    tree = ast.parse((REPO / "robotwin/policy/model.py").read_text())
    methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    body = [node for node in methods["on_trial_end"].body if not isinstance(node, ast.Expr) or
            not isinstance(node.value, ast.Constant)]
    assert len(body) == 1 and ast.unparse(body[0]) == "self.reset()"
    names = {node.id for node in ast.walk(methods["prepare_case"]) if isinstance(node, ast.Name)}
    assert "case_meta" not in names  # never read


@pytest.mark.skipif(not ROBOTWIN_ROOT.is_dir(), reason="RoboTwin shadow root not on this machine")
@pytest.mark.parametrize("path", ["envs/stack_blocks_two.py", "description/task_instruction/stack_blocks_two.json",
                                  "envs", "code_gen", "data"])
def test_the_agents_workspace_cannot_reach_robotwins_task_code_or_texts(tmp_path, path):
    """The bring-up task's files stand for every task's (the sandbox refuses them before reading)."""
    from worldrua.planner.sandbox import Sandbox

    box = Sandbox(tmp_path / "work", sys.executable, memory_limit_mib=2048)
    try:
        target = ROBOTWIN_ROOT / path
        code = (f"import os\nprint(os.listdir({str(target)!r}))" if not path.endswith((".py", ".json"))
                else f"print(open({str(target)!r}).read()[:20])")
        out = box.execute(code, tmp_path / "log", time.time() + 60)
    finally:
        box.close()
    head = out.split("\n", 1)[0]
    assert '"returncode": 1' in head and "PermissionError" in head
