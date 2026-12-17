"""submit_trajectory schema and validation (worldrua.base.protocol, ported from Q0's runtime/protocol.py)."""

import copy

import numpy as np
import pytest

from worldrua.base.protocol import ContractError, frame, normalize_plan, validate_decision, validate_plan
from worldrua.base.termination import TerminationRejected, validate_termination


def target(p=(0.0, -0.1, 0.9), jaw=(1.0, 0.0, 0.0), tool=(0.0, 0.0, -1.0)):
    p, jaw, tool = map(np.asarray, (p, jaw, tool))
    return {"target_points": [(p - 0.02 * jaw).tolist(), (p + 0.02 * jaw).tolist()],
            "orientation_point": (p - 0.1 * tool).tolist()}


def group(**extra):
    g = {"active_arms": "left", "left": target(), "right": None,
         "grippers": {"left": {"command": "open", "width_mm": None, "when": "before"},
                      "right": {"command": "keep", "width_mm": None, "when": "before"}}, "duration_s": 0.0}
    for t in (g["left"],):
        t["contact_constraint"] = None
    g.update(extra)
    return g


def test_a_single_group_validates_and_its_frame_points_the_tool_down():
    plan = {"memory": "m", "groups": [group()]}
    assert validate_plan(plan) is plan
    center, rot = frame(plan["groups"][0]["left"])
    np.testing.assert_allclose(center, [0.0, -0.1, 0.9], atol=1e-12)
    np.testing.assert_allclose(rot[:, 0], [0, 0, -1], atol=1e-12)  # tool axis: orientation point -> midpoint
    np.testing.assert_allclose(rot[:, 1], [1, 0, 0], atol=1e-12)  # jaw axis: p0 -> p1


def test_two_groups_need_a_checkpoint_and_an_expectation_on_the_first():
    first, second = group(), group()
    with pytest.raises(ContractError, match="checkpoint"):
        validate_plan({"groups": [first, second]})
    first.update(checkpoint=True, expectation="left gripper above the block")
    validate_plan({"groups": [first, second]})
    second.update(checkpoint=True, expectation="x")
    with pytest.raises(ContractError):
        validate_plan({"groups": [first, second]})


def test_normalize_restores_only_omitted_null_fields_and_decodes_a_json_wrapper():
    raw = {"groups": [{"active_arms": "left", "left": target(),
                       "grippers": {"left": {"command": "close", "when": "after", "held_width_mm": 30},
                                    "right": {"command": "keep", "when": "before"}}, "duration_s": 1.0}]}
    plan, repairs = normalize_plan(copy.deepcopy(raw))
    assert plan["groups"][0]["right"] is None and plan["groups"][0]["left"]["contact_constraint"] is None
    assert plan["memory"] == "" and any(r["path"].endswith(".right") for r in repairs)
    import json

    wrapped = dict(raw, groups=json.dumps(raw["groups"]))
    assert normalize_plan(wrapped)[0]["groups"] == plan["groups"]


@pytest.mark.parametrize("mutate, message", [
    (lambda g: g["left"].update(target_points=[[0, 0, 0.9], [0, 0, 0.9]]), "5–85 mm"),
    (lambda g: g["left"].update(orientation_point=g["left"]["target_points"][0]), "collinear|orientation"),
    (lambda g: g.update(duration_s=4.0), "duration_s"),
    (lambda g: g.update(right=target()), "inactive arm"),
    (lambda g: g["grippers"]["left"].update(command="width"), "width_mm"),
    (lambda g: g["grippers"]["left"].update(held_width_mm=10.0), "open clears"),
])
def test_malformed_groups_are_refused_with_the_field_named(mutate, message):
    g = group()
    mutate(g)
    with pytest.raises(ContractError, match=message):
        validate_plan({"groups": [g]})


def test_a_wait_needs_a_positive_duration():
    g = group(active_arms="none", left=None)
    with pytest.raises(ContractError, match="positive"):
        validate_plan({"groups": [g]})
    g["duration_s"] = 0.5
    validate_plan({"groups": [g]})


def test_checkpoint_decisions_and_terminations():
    assert validate_decision({"decision": "CONTINUE", "reason": "ok"})["decision"] == "CONTINUE"
    with pytest.raises(ContractError):
        validate_decision({"decision": "MAYBE", "reason": "x"})
    good = {"outcome": "abandoned", "basis": "irrecoverable_state", "reason": "block fell off the table",
            "recovery_attempts": ["looked from both wrists"]}
    assert validate_termination(good, {}) is good
    with pytest.raises(TerminationRejected):
        validate_termination(dict(good, recovery_attempts=[" "]), {})
    with pytest.raises(ValueError):
        validate_termination({"outcome": "abandoned"}, {})
