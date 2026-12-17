"""The only text about a task that reaches the planner is the evaluator's own (worldrua.base.task_text).

RoboDojo's Agent Track Rules (sections 1, 2 and 4): the official task description
(``obs["extra_info"]["detailed_instruction"]``) is the only task-conditioned text; nothing about a task may be stored
in, or selected by, the submitted system. These tests keep the tree that way.
"""

import json
import re
from pathlib import Path

import pytest

from worldrua.base.episode import Episode
from worldrua.base.observation import clean_observation
from worldrua.base.task_text import INSTRUCTION_ONLY, NO_DESCRIPTION, OFFICIAL, official_description, task_text
from tests.layout import TREE as REPO, files as tracked, path_of
from tests.test_calibration import DIMS, raw_observation

DESCRIPTION = ("## Description\n\nMove every thing on the table into the tray, then open both grippers and return both "
               "arms to their initial poses.\n\n## Scoring\n\n- 0: nothing is in the tray.\n- 100: every thing is in "
               "the tray and the robot returns to origin.")
#: What the planner reads at run time, beside the observation: the instructions, the workspace's documents and the
#: workspace's modules (their source is in the work directory, so the model can read them).
RUNTIME_TEXT = ("worldrua/base/assets/prompt.md", "worldrua/base/assets/prompt_code_motion.md",
                "worldrua/base/assets/geometry_context.md", "worldrua/base/assets/checkpoint_prompt.md",
                "worldrua/base/workspace/geometry_reference.md", "worldrua/base/workspace/geometry_interfaces.md",
                "worldrua/base/workspace/geometry_evidence.md", "worldrua/base/workspace/look.py",
                "worldrua/base/workspace/geom.py", "worldrua/base/workspace/scene.py",
                "worldrua/base/workspace/robot.py", "worldrua/base/workspace/observation_io.py")
#: Everything the policy server and the planner process run on RoboDojo.
RUNTIME_CODE = ("worldrua/base", "worldrua/planner", "robodojo/policy")
#: RoboDojo's task identifiers (the 42 tasks; a randomized variant carries the suffix _random).
TASKS = ("align_blocks arrange_largest_number build_tower classify_objects classify_objects_by_language cover_blocks "
         "deposit_coin fasten_screws fill_egg_holder fill_pen_holder fold_clothes general_pickup hang_mugs "
         "imitate_sorting_sequence insert_key insert_tubes make_kong make_toast match_and_pick_from_conveyor "
         "organize_table pack_objects_into_box pick_from_conveyor_by_image play_Xylophone play_stacking_toy "
         "play_tic_tac_toe plug_in_charger pour_balls_into_vase pour_by_language pour_liquid_into_cup press_by_number "
         "push_T put_bottles_into_dustbin solve_equation sort_nesting_dolls_by_size stack_blocks "
         "stack_blocks_by_language stack_bowls store_laptop_and_headphones store_tools_in_toolbox swap_T swap_blocks "
         "sweep_blocks").split()
#: Things of single tasks. None may be named in what the planner reads: a general instruction names no task's object.
TASK_THINGS = ("mahjong", "kong", "xylophone", "tic-tac", "tic tac", "nesting doll", "egg", "toast", "dustpan",
               "dustbin", "coin", "charger", "headphone", "laptop", "pen holder", "screw", "bolt", "mug", "bowl",
               "bottle", "vase", "toolbox", "key neck", "equation", "stacking toy", "clothes", "sleeve", "tube rack",
               "conveyor")


def with_description(text, **extra_info):
    raw = raw_observation()
    raw["extra_info"] = {"detailed_instruction": text, **extra_info}
    return raw


def test_the_official_description_is_passed_on_word_for_word():
    text = task_text("\n" + DESCRIPTION + "\n")
    assert text["source"] == OFFICIAL and text["text"] == DESCRIPTION and text["characters"] == len(DESCRIPTION)
    assert len(text["sha256"]) == 64


@pytest.mark.parametrize("missing", [None, "", "   ", 7, ["a"], {"text": "a"}, "x" * 20001])
def test_without_a_description_the_instruction_is_the_whole_task(missing):
    text = task_text(missing)
    assert text == {"source": INSTRUCTION_ONLY, "text": NO_DESCRIPTION, "sha256": None, "characters": 0}


def test_the_observation_keeps_the_description_and_nothing_else_of_what_it_does_not_know():
    raw = with_description(DESCRIPTION, layout_id=17, checker={"threshold": 0.02})
    raw.update(task_name="some_task", seed=3, success=True, score=1.0)
    clean = clean_observation(raw, DIMS)
    assert clean["detailed_instruction"] == DESCRIPTION and official_description(clean) == DESCRIPTION
    assert set(clean) == {"state", "vision", "instruction", "detailed_instruction", "additional_info",
                          "calibration_source", "calibration_check_px"}
    assert set(clean["additional_info"]) == {"frequency"}
    assert "17" not in json.dumps({k: v for k, v in clean.items() if k not in ("state", "vision")})


@pytest.mark.parametrize("extra", [None, {}, {"detailed_instruction": None}, {"detailed_instruction": 5}, "text"])
def test_an_observation_without_a_usable_description_is_still_taken(extra):
    raw = raw_observation()
    if extra is not None:
        raw["extra_info"] = extra
    assert clean_observation(raw, DIMS)["detailed_instruction"] == ""


class Backend:
    """Just what Episode needs before its first request."""

    def __init__(self, raw):
        self.steps, self.actions_sent = 0, 0
        self.raw = raw
        self.step_phase, self.on_step_acknowledged = "initial", lambda: None
        self.held_width_mm = {"left": None, "right": None}

    def sim_time(self):
        return 0.0

    def budget_state(self):
        return {"control_steps_used": 0}


def test_an_episode_takes_its_task_text_from_the_observation_alone(tmp_path):
    episode = Episode(Backend(clean_observation(with_description(DESCRIPTION), DIMS)), tmp_path / "ep",
                      {"task_name": "some_task", "seed": 0})
    episode.log.close()
    assert episode.brief["source"] == OFFICIAL and episode.brief["text"] == DESCRIPTION
    record = json.loads((tmp_path / "ep" / "episode.json").read_text())
    assert record["task_text"] == {"source": OFFICIAL, "sha256": episode.brief["sha256"], "characters": len(DESCRIPTION)}
    # The same episode without a description: nothing is looked up for the task or its instruction.
    bare = Episode(Backend(clean_observation(raw_observation(), DIMS)), tmp_path / "ep2", {"task_name": "some_task"})
    bare.log.close()
    assert bare.brief["source"] == INSTRUCTION_ONLY and bare.brief["text"] == NO_DESCRIPTION


def test_no_text_about_a_task_is_stored_on_the_policy_side():
    files = [f for prefix in RUNTIME_CODE for f in tracked(prefix)]
    assert files and not [f for f in files if "task_rules" in f or "task_pages" in f or "task_brief" in f]
    # The one text file is the planner environment's package list.
    assert not [f for f in files if f.endswith((".yaml", ".json", ".txt")) and "/calibration/" not in f
                and Path(f).name != "requirements-planner.txt"]


def test_what_the_planner_reads_names_no_task_and_no_thing_of_a_single_task():
    found = []
    for name in RUNTIME_TEXT:
        text = (REPO / name).read_text(encoding="utf-8").lower()
        found += [(name, word) for word in list(TASKS) + list(TASK_THINGS)
                  if re.search(r"(?<![a-z])" + re.escape(word.lower()) + r"(?![a-z])", text)]
    assert not found


def names_a_task_thing(text):
    return [word for word in TASK_THINGS if re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text.lower())]


def test_what_the_gripper_reading_says_names_no_thing_of_a_single_task():
    from worldrua.base import gripper_gap as gg
    cases = [(0.8, 0.0), (gg.EMPTY_STOP_MM, 0.0), (30.0, 10.0), (20.0, 20.0), (10.0, 40.0), (60.0, gg.OPEN_GAP_MM)]
    texts = [gg.possession({"status": "measured", "gap_mm": gap}, commanded)["basis"] for gap, commanded in cases]
    texts += [gg.GAP_SEMANTICS, gg.READING_SEMANTICS]
    assert any("closed on nothing" in text for text in texts)  # the closed-on-nothing case is among them
    assert not [(text, names_a_task_thing(text)) for text in texts if names_a_task_thing(text)]


def test_the_observation_gives_the_distance_from_home_but_no_tolerance_for_it():
    # The checker's return-to-origin tolerances are not in the Detail Description; the planner gets only its own
    # errors from the initial pose and the initial pose itself.
    from worldrua.base.controller.backend import Backend
    backend = Backend(clean_observation(raw_observation(), DIMS))
    try:
        view, _ = backend.observation()
    finally:
        backend.close()
    text = json.dumps(view)
    assert "near_home" not in text and "home_check" not in text and "benchmark default" not in text
    assert "control_step_limit" not in text and "control_steps_remaining" not in text and "control_time_remaining_s" not in text
    for arm in ("left", "right"):
        assert {"home_position_error_m", "home_orientation_error_deg", "home_grasp_point", "home_tool_axis",
                "home_jaw_axis"} <= set(view["state"][arm])
    source = (REPO / "worldrua/base/controller/backend.py").read_text(encoding="utf-8")
    assert "near_home" not in source and "home_check" not in source


def test_the_runtime_code_names_no_task():
    found = []
    for prefix in RUNTIME_CODE:
        for name in tracked(prefix):
            if not name.endswith((".py", ".yml", ".sh", ".md")):
                continue
            text = path_of(name).read_text(encoding="utf-8")
            found += [(name, task) for task in TASKS if task in text]
    assert not found
