"""RoboTwin 2.0 tasks for WorldRUA: the pre-registered split and the guard every run passes.

The split was fixed before any agent ran on RoboTwin (``cvpr/analysis/robotwin_preregistration.md``, 2026-11-03,
task list sha256 prefix 7c10a43ea9cd7217; the withheld ten in ``cvpr/analysis/preregistration_2026-11-07.json``,
``robotwin.withheld``): the first five of each stratum's drawn order are withheld for the test, the bring-up task is
excluded from every test set, the rest are practice tasks. The guard refuses a withheld task outside an evaluation
run, so no development or smoke run ever builds a withheld scene.
"""

from __future__ import annotations

import json
from pathlib import Path

PREREGISTRATION = Path("/mnt/sqh/workspace/RPent-RSI/cvpr/analysis/preregistration_2026-11-07.json")
#: The bring-up task: its expert script may be read to bring the environment up; never a test task.
BRINGUP = "stack_blocks_two"
#: F: families that also exist in RoboDojo; N: all other tasks. Withheld: the first five of each drawn order.
WITHHELD_F = ("blocks_ranking_size", "dump_bin_bigbin", "stack_bowls_three", "stack_blocks_three", "handover_block")
WITHHELD_N = ("place_fan", "stamp_seal", "open_microwave", "move_stapler_pad", "shake_bottle")
WITHHELD = frozenset(WITHHELD_F + WITHHELD_N)
PRACTICE_F = ("place_empty_cup", "put_bottles_dustbin", "blocks_ranking_rgb", "hanging_mug", "place_can_basket",
              "pick_diverse_bottles", "pick_dual_bottles", "place_object_basket", "stack_bowls_two", "open_laptop")
PRACTICE_N = ("place_bread_basket", "place_object_stand", "press_stapler", "scan_object", "rotate_qrcode", "lift_pot",
              "move_can_pot", "place_burger_fries", "click_bell", "adjust_bottle", "click_alarmclock",
              "move_playingcard_away", "put_object_cabinet", "place_bread_skillet", "turn_switch",
              "beat_block_hammer", "place_mouse_pad", "handover_mic", "place_dual_shoes", "place_a2b_right",
              "place_object_scale", "place_container_plate", "place_a2b_left", "place_cans_plasticbox", "grab_roller",
              "move_pillbottle_pad", "shake_bottle_horizontally", "place_shoe", "place_phone_stand")
TASKS = frozenset((BRINGUP,) + WITHHELD_F + WITHHELD_N + PRACTICE_F + PRACTICE_N)
#: dev: development and smoke runs (withheld tasks refused); evaluation: the test (any task, explicitly asked).
MODES = ("dev", "evaluation")


class Refused(ValueError):
    """A task the guard refuses in this mode."""


def guard(task: str, mode: str = "dev") -> str:
    if mode not in MODES:
        raise Refused(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
    if task not in TASKS:
        raise Refused(f"{task!r} is not one of RoboTwin 2.0's 50 tasks")
    if task in WITHHELD and mode != "evaluation":
        raise Refused(f"{task} is a withheld test task (pre-registered 2026-11-03/07): only an evaluation run builds it")
    return task


def preregistered_withheld(path: Path = PREREGISTRATION) -> frozenset | None:
    """The withheld tasks as the pre-registration file lists them, or None when the file is not on this machine."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    withheld = (data.get("robotwin") or {}).get("withheld") or {}
    return frozenset(list(withheld.get("F") or []) + list(withheld.get("N") or []))
