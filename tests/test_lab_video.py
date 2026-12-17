"""The annotations of an episode video (worldrua.lab.video): groups, their outcomes and the panel's words."""

import json

from worldrua.lab import video


def log(tmp_path, events):
    record = tmp_path / "record"
    record.mkdir(parents=True)
    (record / "execution.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return record


def group(arms="right", guarded=False, grip=None):
    target = {"target_points": [[0, 0, 1], [0.04, 0, 1]], "orientation_point": [0.02, 0, 1.1], "until_contact": guarded}
    keep = {"command": "keep", "when": "before", "width_mm": None}
    return {"active_arms": arms, "left": target if arms in ("left", "both") else None,
            "right": target if arms in ("right", "both") else None, "duration_s": 0,
            "grippers": {"left": dict(keep), "right": dict(grip or keep)}}


def test_groups_get_their_steps_source_and_outcome(tmp_path):
    step = {"event": "control_step"}
    events = [
        {"event": "observation", "kind": "plan", "round": 1},
        {"event": "plan", "plan_number": 0},
        {"event": "group_started", "requested": group(grip={"command": "close", "when": "after", "width_mm": None})}, step, step, step,
        {"event": "gripper", "measured": {"right": {"result": "closed on an object at 41 mm, 4 mm off-centre"}}},
        {"event": "group_completed"},
        {"event": "observation", "kind": "plan", "round": 2},
        {"event": "plan", "plan_number": 1, "source": "code"},
        {"event": "group_started", "requested": group("both")}, step, step,
        {"event": "plan_cancelled", "reason": "right hand reads empty during the move: the carried object was lost"},
        {"event": "plan", "plan_number": 1, "source": "code"},
        {"event": "plan_cancelled", "reason": "left target [0, 0, 1] is not reachable with the requested orientation"},
        {"event": "plan", "plan_number": 1},
        {"event": "group_started", "requested": group("left", guarded=True)}, step,
    ]
    groups, rounds, steps = video.read_groups(log(tmp_path, events))
    assert steps == 6 and rounds == {0: 1, 3: 2}
    assert [(g["start"], g["end"], g["state"], g["source"]) for g in groups] == [
        (0, 3, "done", "提交"), (3, 5, "interrupted", "代码"), (5, 5, "refused", "代码"), (5, 6, "interrupted", "提交")]
    assert groups[0]["text"] == "右臂，移动，右爪到位后合拢" and groups[0]["grip"] == ["右爪：夹住，宽 41 mm，偏心 4 mm"]
    assert groups[1]["text"] == "双臂，移动" and groups[1]["why"] == "手里的东西没了"
    assert groups[2]["why"] == "够不着" and groups[3]["text"] == "左臂，慢速下探，碰到即止" and groups[3]["why"] == "本局结束"


def test_the_panel_words():
    assert video.grip_text("left", "closed empty (fingers at 0.8 mm; a thing thinner than 1.5 mm reads the same)") == "左爪：合到底（空，或东西比 1.5 mm 薄）"
    assert video.grip_text("right", "reached the commanded 52 mm; nothing squeezed") == "右爪：到 52 mm，没夹到东西"
    assert video.grip_text("right", "still opening: fingers at 80 mm of the commanded 89 mm") == "右爪：还在张开（80 / 89 mm）"
    assert video.reason_text("arrival mismatch; after-arrival gripper commands cancelled") == "没到位（被挡住）"
    assert video.describe({"active_arms": "none", "left": None, "right": None, "duration_s": 0.2, "grippers": {}}) == "原地，等待 0.2 秒"
    assert video.wrap("右臂，移动，右爪先到 52 mm", 15) == ["右臂，移动，", "右爪先到 52 mm"]
    assert all(len(line) <= 15 for line in video.wrap("双臂，慢速下探，碰到即止，左爪到位后合拢，右爪先张开", 15))


def test_group_spans_follow_the_observations_because_gripper_steps_are_not_traced(tmp_path):
    """hang_mugs, 2026-11-10: 459 traced steps in an episode of 536; the annotations ran 77 steps ahead of the picture."""
    record = tmp_path / "record"
    for obs_id, used in (("obs_00000", 0), ("obs_00001", 19), ("obs_00002", 40)):
        folder = record / "observations" / obs_id
        folder.mkdir(parents=True)
        (folder / "observation.json").write_text(json.dumps({"control_steps_used": used}))
    moving = [{"event": "control_step", "sim_time_s": 0.04 * k} for k in range(11, 14)]  # ten untraced gripper steps first
    events = [
        {"event": "observation", "kind": "plan", "round": 1, "observation_id": "obs_00000"},
        {"event": "plan", "plan_number": 0},
        {"event": "group_started", "requested": group(grip={"command": "width", "when": "before", "width_mm": 50}),
         "timing": {"control_dt_s": 0.04}},
        {"event": "gripper", "measured": {"right": {"result": "reached the commanded 50 mm; nothing squeezed"}}},
        *moving,
        {"event": "gripper", "measured": {"right": {"result": "closed on an object at 41 mm"}}},  # six more untraced steps
        {"event": "group_completed"},
        {"event": "observation", "kind": "plan", "round": 2, "observation_id": "obs_00001"},
        {"event": "plan", "plan_number": 1},
        {"event": "group_started", "requested": group("left"), "timing": {"control_dt_s": 0.04}},
        *[{"event": "control_step", "sim_time_s": 0.04 * k} for k in range(20, 41)],
        {"event": "group_completed"},
        {"event": "observation", "kind": "plan", "round": 3, "observation_id": "obs_00002"},
    ]
    (record / "execution.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    groups, rounds, steps = video.read_groups(record)
    assert [(g["start"], g["end"]) for g in groups] == [(0, 19), (19, 40)] and steps == 40
    assert rounds == {0: 1, 19: 2, 40: 3}
