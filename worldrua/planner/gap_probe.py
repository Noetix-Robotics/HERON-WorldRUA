# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/smoke_agent.py.
# Changes: the main loop is that file's (wait for READY.json, answer each request in reply.json, end with
# harness_stop); the scripted sequence is WorldRUA's: gripper widths at the start pose, for the wrist-camera gap
# table.
"""Scripted planner for the wrist-camera gap calibration: gripper widths at the home pose, no model calls.

At the start pose (nothing between the fingers), both hands step through commanded widths (open, 80, 60, 40, 20,
10, 5 mm, then closed empty) with a short stationary wait after each, so that every published observation shows
both wrist cameras at a known commanded opening in free space. The script records the commanded widths per
observation in gap_probe.json; nothing else is read.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..base.io_utils import atomic, read_json
from ..base.protocol import validate_plan

WIDTHS_MM = [None, 80.0, 60.0, 40.0, 20.0, 10.0, 5.0, "close", "open"]


def wait_with(width):
    if width is None or width == "open":
        command = {"command": "open", "width_mm": None, "when": "before"}
    elif width == "close":
        command = {"command": "close", "width_mm": None, "when": "before", "held_width_mm": 0}
    else:
        command = {"command": "width", "width_mm": float(width), "when": "before"}
    return {"groups": [{"active_arms": "none", "left": None, "right": None, "duration_s": 0.3,
                        "grippers": {"left": dict(command), "right": dict(command)}}]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--episode-dir", required=True)
    p.add_argument("--config", required=False)
    args = p.parse_args(argv)
    root = Path(args.episode_dir)
    seen, index, log = set(), 0, []
    began = time.monotonic()
    while not (root / "END.json").exists() and not (root / "STOP").exists():
        if time.monotonic() - began > 3000:
            raise TimeoutError("gap probe deadline")
        req = read_json(root / "READY.json")
        if not req or req["request_id"] in seen:
            time.sleep(0.1)
            continue
        seen.add(req["request_id"])
        log.append({"observation_id": req["observation_id"], "commanded_before": WIDTHS_MM[index - 1] if index else "start"})
        atomic(root / "gap_probe.json", log)
        if req["kind"] == "checkpoint":
            reply = {"decision": "CONTINUE", "reason": "scripted"}
        elif index < len(WIDTHS_MM):
            reply = wait_with(WIDTHS_MM[index])
            validate_plan(reply)
            index += 1
        else:
            reply = {"tool": "harness_stop", "reason": "gap_probe_complete"}
        atomic(root / "observations" / req["observation_id"] / "reply.json",
               {k: req[k] for k in ("run_id", "observation_id", "request_id")} | {"payload": reply})


if __name__ == "__main__":
    main()
