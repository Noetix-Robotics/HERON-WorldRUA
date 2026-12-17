"""Multi-world embodiment registry, per-arm joint speed caps, and batch helpers across WorldRUA's five worlds."""
from __future__ import annotations

import argparse

from libero_pro.body import LIBERO_PRO_PANDA
from libero_pro.brief import brief as libero_pro_brief
from robocasa.body import ROBOCASA_PANDA
from robocasa.brief import brief as robocasa_brief
from robotwin import aloha as twin_aloha
from robotwin import batch as twin_batch
from robotwin import tasks as twin_tasks
from robotwin.body import ROBOTWIN_X5
from robotwin.brief import brief as robotwin_brief
from robovolo.body import FRANKA_ROBOTIQ_BODY
from robovolo.brief import brief as robovolo_brief
from worldrua.base.body import ROBODOJO_X5, active, use
from worldrua.base.controller.executor import execution_limits


def test_all_five_simulation_worlds_define_valid_bodies_and_joint_speeds():
    worlds = [
        ("robodojo", ROBODOJO_X5, ("left", "right"), False, 4.0),
        ("robotwin_x5", ROBOTWIN_X5, ("left", "right"), False, 4.0),
        ("robotwin_aloha", twin_aloha.ALOHA_BODY, ("left", "right"), False, 4.0),
        ("robovolo", FRANKA_ROBOTIQ_BODY, ("right",), True, 2.0),
        ("libero_pro", LIBERO_PRO_PANDA, ("right",), True, 2.0),
        ("robocasa", ROBOCASA_PANDA, ("right",), True, 2.0),
    ]
    seen_names = set()
    original = active()
    try:
        for label, body, expected_arms, expected_binary, expected_speed in worlds:
            assert body.name and body.name not in seen_names, label
            seen_names.add(body.name)
            assert tuple(body.arms) == expected_arms, label
            assert bool(body.gripper_binary) is expected_binary, label
            assert isinstance(body.table_surface_z, float), label
            assert body.arm.joint_speed_rad_s == expected_speed, label
            limits = execution_limits(body.arrival_tolerance_m, body.arm.joint_speed_rad_s)
            assert limits["joint_speed_rad_s"] == expected_speed
            use(body)
            assert active() is body
    finally:
        use(original)


def test_world_briefs_return_clean_task_agnostic_contracts():
    for fn in (robotwin_brief, robovolo_brief, libero_pro_brief, robocasa_brief):
        res = fn()
        assert isinstance(res, dict) and res["text"] and res["source"]


def test_robotwin_batch_interleaves_withheld_tasks_and_builds_lab_commands():
    indices = twin_batch.parse_indices("0-1,4")
    assert indices == [0, 1, 4]
    cells = twin_batch.read_cells(["WITHHELD"], None, seed=0, indices=[0, 1])
    assert len(cells) == 20
    assert [c[0] for c in cells[:10]] == [t for pair in zip(twin_tasks.WITHHELD_F, twin_tasks.WITHHELD_N) for t in pair]
    assert all(c[3] == 0 for c in cells[:10]) and all(c[3] == 1 for c in cells[10:])
    lb_cells = twin_batch.read_cells(None, str(twin_batch.TREE / "robotwin/cells/leaderboard_main.txt"), seed=0, indices=[0])
    assert len(lb_cells) == 300
    ns = argparse.Namespace(root="/r", label="eval", task_config="demo_randomized", embodiment="config",
                            mode="evaluation", role="evaluation", codex_home="/h/a", codex_script=None,
                            allow_judge_gpu=True, video=False, env=["WORLDRUA_MODEL_ACCESS=account"],
                            seed_cache="/r/cache.json")
    cmd = twin_batch.lab_command(ns, "place_fan", "demo_randomized", 0, 3, "7", 16)
    assert "-m" in cmd and cmd[cmd.index("-m") + 1] == "robotwin.lab"
    assert "--allow-judge-gpu" in cmd and cmd[cmd.index("--max-simulators") + 1] == "16"
