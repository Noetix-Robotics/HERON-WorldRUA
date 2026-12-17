"""What RoboVoLo keeps from the agent: its task list, task code and scenes, the task's name and category, the trial,
the ground-truth state, the subtask progress and the success flag (robovolo/env/, robovolo/policy/, robovolo/body.py)."""

import ast
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from robovolo.env import driver, tasks
from tests.test_robovolo_observation import HOME_JOINTS, payload

REPO = Path(__file__).resolve().parents[1]
#: The policy side of the RoboVoLo integration: what the policy server and the agent's process run or read.
POLICY_SIDE = ("robovolo/policy", "robovolo/body.py", "robovolo/brief.py", "robovolo/__init__.py", "robovolo/assets",
               "robovolo/robot")
#: RoboLab's evaluation internals: task and scene sources, ground truth, subtasks, success terms, the env side.
ROBOVOLO_INTERNALS = re.compile(
    r"gt_state|ground.?truth|subtask|termination|get_env_results|summarize|tasks\.json|task_file|category|"
    r"robolab/tasks|scenes/|\.usda|robovolo\.env\b|from robovolo import env|robovolo\.lab\b|object_state|"
    r"depth_(external|front|image)|depth (image|map|camera)|distance_to_image_plane|segmentation|episode_results",
    re.IGNORECASE)


def test_a_robovolo_task_runs_with_the_model_only_in_an_evaluation():
    robovolo, benchmark = tasks.robovolo_names(), tasks.benchmark_names()
    assert len(robovolo) == 126 and len(set(robovolo)) == 126 and len(benchmark) == 120
    assert not set(robovolo) & set(benchmark)
    for task in robovolo[:5]:
        with pytest.raises(tasks.Refused):
            tasks.guard(task, "dev")
        assert tasks.guard(task, "evaluation") == "robovolo" and tasks.guard(task, "dev", scripted=True) == "robovolo"
    assert tasks.guard("BananaInBowlTask") == "benchmark"
    for bad in ("NoSuchTask", "banana", "../SwapBowlFruitsTask"):
        with pytest.raises(tasks.Refused):
            tasks.guard(bad, "evaluation")


def test_the_driver_refuses_before_it_starts_anything(tmp_path):
    code = driver.main(["--task", "SwapBowlFruitsTask", "--port", "1", "--out", str(tmp_path / "out")])
    assert code == driver.EXIT_REFUSED and not (tmp_path / "out").exists()
    code = driver.main(["--task", "BananaInBowlTask", "--suite", "robovolo", "--port", "1", "--out", str(tmp_path / "o2")])
    assert code == driver.EXIT_REFUSED and not (tmp_path / "o2").exists()


class FakeClient:
    """The policy server: answers "wait" twice before each action."""

    def __init__(self):
        self.calls, self.pending = [], 0

    def call(self, func_name, obs=None):
        self.calls.append((func_name, obs))
        if func_name == "get_action":
            self.pending += 1
            if self.pending <= 2:
                return [{"worldrua": "wait"}]
            self.pending = 0
            return [{"right_arm_joint_state": np.array(HOME_JOINTS), "right_ee_joint_state": np.array([0.0])}]
        return None


@pytest.mark.parametrize("success_at, steps", [(3, 3), (None, 5)])
def test_the_loop_waits_without_stepping_and_ends_with_a_payload_free_trial_end(success_at, steps):
    client, stepped, echoes = FakeClient(), [], []

    def observe(echo, count):
        echoes.append(echo)
        return payload(step=count, limit=5, echo=echo)

    loop = driver.run_loop(client, observe=observe, act=stepped.append,
                           done=lambda: success_at is not None and len(stepped) >= success_at, step_limit=5)
    names = [name for name, _ in client.calls]
    assert names[0] == "reset" and names[-1] == "trial_end" and client.calls[-1][1] == {}
    assert "prepare_case" not in names
    assert len(stepped) == steps and loop == {"steps": steps, "get_action_calls": steps, "wait_answers": 2 * steps}
    assert all(v.shape == (8,) and v[7] == 1.0 for v in stepped)  # WorldRUA's close is RoboLab's 1.0
    assert echoes[0] == 1.0 and all(e == 0.0 for e in echoes[1:])
    sent = [obs for name, obs in client.calls if name == "update_obs"]
    assert [obs["additional_info"]["worldrua"]["step"] for obs in sent] == list(range(steps))
    for obs in sent:
        text = repr({k: v for k, v in obs.items() if k != "vision"})
        assert "Task" not in text and "trial" not in text and "success" not in text


def test_policy_side_robovolo_code_names_no_robolab_internals():
    files = subprocess.run(["git", "ls-files", *POLICY_SIDE], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.split()
    assert "robovolo/policy/model.py" in files and "robovolo/body.py" in files and "robovolo/assets/geometry_context.md" in files
    found = []
    for name in files:
        for number, line in enumerate((REPO / name).read_text(errors="replace").splitlines(), 1):
            if ROBOVOLO_INTERNALS.search(line):
                found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "RoboLab internals named on the policy side:\n" + "\n".join(found)


def test_the_policy_side_never_imports_the_environment_side():
    for name in ("robovolo/policy/model.py", "robovolo/policy/serve.py", "robovolo/body.py", "robovolo/brief.py"):
        tree = ast.parse((REPO / name).read_text())
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not any(m.startswith(("robovolo.env", "robovolo.lab", "robolab", "isaac")) for m in imported), name


def test_the_policy_shell_drops_what_a_client_would_tell_it():
    """prepare_case keeps nothing; on_trial_end only resets."""
    from robovolo.policy import model

    shell = object.__new__(model.Model)
    assert model.Model.prepare_case(shell, {"task_name": "SwapBowlFruitsTask", "trial": 2}) is None
    assert vars(shell) == {}
    tree = ast.parse((REPO / "robovolo/policy/model.py").read_text())
    methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    body = [node for node in methods["on_trial_end"].body if not isinstance(node, ast.Expr) or
            not isinstance(node.value, ast.Constant)]
    assert len(body) == 1 and ast.unparse(body[0]) == "self.reset()"
    names = {node.id for node in ast.walk(methods["prepare_case"]) if isinstance(node, ast.Name)}
    assert "case_meta" not in names  # never read


ROBOLAB = Path("/mnt/sqh/workspace/RPent/data/RoboLab")
ROBOVOLO = Path("/mnt/sqh/workspace/RPent/data/RoboVoLo")


@pytest.mark.skipif(not ROBOVOLO.is_dir() or not ROBOLAB.is_dir(), reason="RoboVoLo / RoboLab not on this machine")
@pytest.mark.parametrize("path", [ROBOVOLO / "tasks.json", ROBOVOLO / "tasks" / "swap_bowl_fruits.py", ROBOVOLO / "tasks",
                                  ROBOLAB / "robolab" / "tasks" / "robovolo", ROBOLAB / "assets" / "scenes" / "robovolo",
                                  ROBOLAB / "output"])
def test_the_agents_workspace_cannot_reach_robovolos_tasks_scenes_or_records(tmp_path, path):
    from worldrua.planner.sandbox import Sandbox

    box = Sandbox(tmp_path / "work", sys.executable, memory_limit_mib=2048)
    try:
        code = (f"import os\nprint(os.listdir({str(path)!r}))" if path.suffix not in (".py", ".json")
                else f"print(open({str(path)!r}).read()[:20])")
        out = box.execute(code, tmp_path / "log", time.time() + 60)
    finally:
        box.close()
    head = out.split("\n", 1)[0]
    assert '"returncode": 1' in head and "PermissionError" in head
