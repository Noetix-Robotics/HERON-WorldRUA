"""Shared fixtures.

A synthetic published observation in the episode's file layout (no simulator).
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TREE = REPO
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from worldrua.base import calibration as calib  # noqa: E402
from worldrua.base.episode import encode_jpeg, publish_manifest  # noqa: E402
from worldrua.base.io_utils import atomic  # noqa: E402

LEFT_EE = [-0.3, -0.2, 1.0, 0.70710678, 0.0, 0.70710678, 0.0]
RIGHT_EE = [0.3, -0.2, 1.0, 0.70710678, 0.0, 0.70710678, 0.0]


def _arm_state_from_ee(ee):
    p, r = np.asarray(ee[:3]), calib.quat_wxyz_to_matrix(ee[3:])
    grasp = p + 0.145 * r[:, 0]
    return {"grasp_point": grasp.tolist(), "tool_axis": r[:, 0].tolist(), "jaw_axis": r[:, 1].tolist(),
            "gripper_pose_points": [(grasp - 0.02 * r[:, 1]).tolist(), (grasp + 0.02 * r[:, 1]).tolist()],
            "gripper_pose_finger_links": ["link8", "link7"], "commanded_gripper": 1.0, "commanded_gap_mm": 88.8,
            "held_width_estimate_mm": None, "measured_gap_mm": 88.8, "gap_confidence": 0.3, "fingers_at_command": True,
            "possession": "empty", "possession_basis": "hand open (fingers at 88.8 mm)"}


def synthetic_observation(obs_id="obs_00000", instruction="Stack the three bowls together."):
    cal = calib.policy_calibration({"left_ee_pose": LEFT_EE, "right_ee_pose": RIGHT_EE})
    calibration = {c: {"K": v["intrinsic_matrix"].tolist(), "camera_to_world": v["extrinsic_matrix"].tolist(),
                       "convention": calib.CONVENTION} for c, v in cal.items()}
    return {"instruction": instruction, "state": {"left": _arm_state_from_ee(LEFT_EE), "right": _arm_state_from_ee(RIGHT_EE)},
            "calibration": calibration, "calibration_source": {c: "policy" for c in calib.CAMERAS},
            "control_steps_used": 0, "sim_time_s": 0.0,
            "planning_rounds_remaining": 60, "task_description": "## Description\n\nNest the three bowls into one stack on the table.\n\n## Scoring\n\n- 100: the three bowls are nested.",
            "state_notice": "Fresh observation is authoritative.", "observation_id": obs_id}


def publish(root: Path, obs: dict, kind="plan", round_no=1, deadline_s=600.0, run_id="episode-test") -> dict:
    import time

    folder = root / "observations" / obs["observation_id"]
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for camera in calib.CAMERAS:
        image = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        (folder / f"{camera}.jpg").write_bytes(encode_jpeg(image))
    atomic(folder / "observation.json", obs)
    req = {"run_id": run_id, "observation_id": obs["observation_id"], "request_id": uuid.uuid4().hex,
           "kind": kind, "round": round_no, "deadline": time.time() + deadline_s}
    atomic(folder / "request.json", req)
    publish_manifest(folder, req, {"sim_time_s": obs["sim_time_s"]})
    atomic(root / "READY.json", req)
    return req


@pytest.fixture
def episode_root(tmp_path):
    root = tmp_path / "episode"
    root.mkdir()
    (root / "episode.json").write_text(json.dumps({"run_id": "episode-test"}))
    return root
