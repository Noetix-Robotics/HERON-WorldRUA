"""The planner on a platform with other cameras and its own geometry texts (worldrua.planner.agent with RoboVoLo's
platform_assets): the round shows the platform's cameras, the instructions carry its geometry context, the workspace
its reference files; RoboDojo's stay the default."""

import json
import sys
import time
import uuid

import numpy as np
import pytest

from worldrua.base.episode import encode_jpeg, publish_manifest
from worldrua.base.io_utils import atomic
from worldrua.planner.agent import Agent
from tests.conftest import synthetic_observation
from tests.test_codex_rounds import FakeCodex

REPO_ASSETS = __import__("pathlib").Path(__file__).resolve().parents[1] / "robovolo" / "assets"
CAMERAS = ("cam_head", "cam_front", "cam_right_wrist")


def publish_volo(root, obs, round_no=1):
    folder = root / "observations" / obs["observation_id"]
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for camera in CAMERAS:
        (folder / f"{camera}.jpg").write_bytes(encode_jpeg(rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)))
    atomic(folder / "observation.json", obs)
    req = {"run_id": "episode-test", "observation_id": obs["observation_id"], "request_id": uuid.uuid4().hex,
           "kind": "plan", "round": round_no, "deadline": time.time() + 600}
    atomic(folder / "request.json", req)
    publish_manifest(folder, req, {"sim_time_s": obs["sim_time_s"]}, CAMERAS)
    atomic(root / "READY.json", req)
    return req


def volo_observation(obs_id="obs_00000"):
    obs = synthetic_observation(obs_id, "Put the banana in the bowl.")
    obs["calibration"] = {"cam_head": obs["calibration"]["cam_head"], "cam_front": obs["calibration"]["cam_head"],
                          "cam_right_wrist": obs["calibration"]["cam_right_wrist"]}
    obs["calibration_source"] = {c: "observation" for c in CAMERAS}
    obs["state"]["left"] = {"absent": True, "note": "this platform has no left arm"}
    obs["platform"] = {"table_surface_z_m": 0.003, "arms": ["right"],
                       "grasp_regions": {"front_tip": [0.0192, 0.0, 0.0], "distal_pad_bbox_center": [0, 0, 0]}}
    return obs


@pytest.fixture
def volo_agent(episode_root):
    a = Agent(episode_root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable,
                             "sandbox_memory_mib": 2048, "max_turn_retries": 1, "checkpoint_reviewer": "judge",
                             "judge_url": None, "platform_assets": str(REPO_ASSETS), "code_motion": True})
    a.sandbox.execute("print('SANDBOX_READY')", episode_root / "planner" / "preflight", time.time() + 60)
    a.mcp.start()
    yield a
    a.mcp.stop()
    a.sandbox.close()


def test_the_round_shows_the_platforms_cameras_and_its_geometry(volo_agent, episode_root):
    code = ("print(geom.TABLE_Z, obs.image('cam_front').shape)\n"
            "print(geom.grasp_reference_for([0.5, 0.0, 0.1], [0, 0, -1], [0, 1, 0], region='front_tip').tolist())")
    keep = {"command": "keep", "when": "before"}
    volo_agent.codex = FakeCodex(volo_agent.mcp.url, [[
        ("run_python", {"code": code}),
        ("submit_trajectory", {"memory": "wait", "groups": [{"active_arms": "none", "grippers": {"left": keep, "right": keep},
                                                              "duration_s": 0.5}]})]])
    volo_agent.respond(publish_volo(episode_root, volo_observation()))
    seen = volo_agent.codex.seen[0]
    images = [p for p in seen["parts"] if isinstance(p, str) and p.startswith("CURRENT ")]
    assert images == [f"CURRENT obs_00000 {c}" for c in CAMERAS]
    assert seen["parts"][0].rstrip().endswith("The 3 current camera images follow (cam_head, cam_front, cam_right_wrist).")
    assert "ONE arm, named `right`" in seen["instructions"] and "z=0.003" in seen["instructions"]
    assert "z=0.765" not in seen["instructions"]
    text = seen["results"][0]["content"][0]["text"]
    assert "0.003 (360, 640, 3)" in text and "[0.5, 0.0, 0.1192]" in text  # the platform's table and fingertip offset
    record = json.loads((episode_root / "planner" / "rounds" / "001" / "round.json").read_text()) \
        if (episode_root / "planner" / "rounds" / "001" / "round.json").exists() else None
    work = volo_agent.sandbox.work
    assert "Robotiq" in (work / "geometry_reference.md").read_text()
    assert (work / "geom.py").read_text() == (REPO_ASSETS.parents[1] / "worldrua/base/workspace/geom.py").read_text()
    del record


def test_robodojo_keeps_its_own_texts(episode_root):
    a = Agent(episode_root, {"model": "fake", "reasoning_effort": "low", "sandbox_python": sys.executable,
                             "sandbox_memory_mib": 2048, "checkpoint_reviewer": "judge", "judge_url": None})
    try:
        assert "z=0.765" in a.instructions() and "ONE arm" not in a.instructions()
        assert "ARX X5" in (a.sandbox.work / "geometry_reference.md").read_text()
        assert a.cameras == ("cam_head", "cam_left_wrist", "cam_right_wrist")
    finally:
        a.sandbox.close()
