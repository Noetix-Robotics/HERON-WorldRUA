# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/smoke_agent.py.
# Changes: a scripted planner for the base's integration check without codex: it raises both grippers, waits,
# moves the left gripper forward and down (so the wrist camera moves), runs one two-group plan through the
# checkpoint, returns home, asks for an unreachable pose (refused before motion) and stops; every
# observation's calibration check and execution feedback is collected in smoke_report.json.
"""Scripted planner: exercises the controller, the episode loop and calibration without any model call."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..base.io_utils import atomic, read_json
from ..base.protocol import validate_plan


def target(state, dx=0.0, dy=0.0, dz=0.0):
    p = [float(x) for x in state["grasp_point"]]
    p = [p[0] + dx, p[1] + dy, p[2] + dz]
    j, axis = state["jaw_axis"], state["tool_axis"]
    return {"target_points": [[p[i] - 0.02 * j[i] for i in range(3)], [p[i] + 0.02 * j[i] for i in range(3)]],
            "orientation_point": [p[i] - 0.1 * axis[i] for i in range(3)], "contact_constraint": None}


def group(states, active="both", **offsets):
    return {"active_arms": active,
            **{a: (target(states[a], **offsets) if active in ("both", a) else None) for a in ("left", "right")},
            "grippers": {a: {"command": "keep", "width_mm": None, "when": "after"} for a in ("left", "right")},
            "duration_s": 0.6 if active == "none" else 0.0}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--episode-dir", required=True)
    p.add_argument("--config", required=False)
    args = p.parse_args(argv)
    root = Path(args.episode_dir)
    seen, plans, home, report = set(), 0, None, []
    began = time.monotonic()
    while not (root / "END.json").exists() and not (root / "STOP").exists():
        if time.monotonic() - began > 3000:
            raise TimeoutError("smoke planner deadline")
        req = read_json(root / "READY.json")
        if not req or req["request_id"] in seen:
            time.sleep(0.1)
            continue
        seen.add(req["request_id"])
        obs = read_json(root / "observations" / req["observation_id"] / "observation.json")
        report.append({"observation_id": req["observation_id"], "kind": req["kind"], "steps": obs.get("control_steps_used"),
                       "calibration_source": obs.get("calibration_source"), "calibration_check_px": obs.get("calibration_check_px"),
                       "last_execution": {k: (obs.get("last_execution") or {}).get(k) for k in ("status", "reason", "arrival")},
                       "left_grasp_point": obs["state"]["left"]["grasp_point"]})
        atomic(root / "smoke_report.json", report)
        if req["kind"] == "checkpoint":
            reply = {"decision": "CONTINUE", "reason": "scripted integration gate"}
        elif plans == 0:
            home = obs["state"]
            reply = {"memory": "smoke", "groups": [group(home, dz=0.02)]}
        elif plans == 1:
            reply = {"groups": [group(obs["state"], active="none")]}
        elif plans == 2:
            reply = {"groups": [group(home, active="left", dx=0.06, dy=0.08, dz=-0.04)]}
        elif plans == 3:
            first = group(obs["state"], active="left", dz=0.03)
            first.update(checkpoint=True, expectation="The left gripper is 3 cm higher than before; nothing else moved.")
            reply = {"groups": [first, group(home)]}
        elif plans == 4:
            reply = {"groups": [group(home)]}
        elif plans == 5:
            # Far beyond the left arm's reach: the controller must refuse it before any motion and say why.
            reply = {"groups": [group(home, active="left", dx=0.85, dy=0.35)]}
        elif plans == 6:
            # Gripper events: close the empty left hand after a short rise, then open it before returning.
            rise = group(home, active="left", dz=0.02)
            rise["grippers"]["left"] = {"command": "close", "width_mm": None, "when": "after", "held_width_mm": 0}
            back = group(home, active="left")
            back["grippers"]["left"] = {"command": "open", "width_mm": None, "when": "before"}
            rise.update(checkpoint=True, expectation="The left hand is closed 2 cm above its start; nothing else moved.")
            reply = {"groups": [rise, back]}
        else:
            reply = {"tool": "harness_stop", "reason": "integration_smoke_complete"}
        if "groups" in reply:
            validate_plan(reply)
            plans += 1
        atomic(root / "observations" / req["observation_id"] / "reply.json",
               {k: req[k] for k in ("run_id", "observation_id", "request_id")} | {"payload": reply})
    print(json.dumps({"plans": plans, "observations": len(report)}))


if __name__ == "__main__":
    main()
