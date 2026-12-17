"""A RoboVoLo episode as an annotated video (worldrua.lab.video): the shoulder camera large, the front and wrist
cameras beside it, kept in their 16:9 aspect; RoboLab's verdict in the title; RoboDojo's layout unchanged."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from worldrua.lab import video

pytestmark = pytest.mark.skipif(not Path(video.FONT).is_file(), reason="Noto CJK font not on this machine")


def write_video(path: Path, size, frames=8):
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                             "-video_size", f"{size[0]}x{size[1]}", "-framerate", "15", "-i", "-", "-pix_fmt", "yuv420p",
                             "-vcodec", "libx264", str(path)], stdin=subprocess.PIPE)
    for k in range(frames):
        proc.stdin.write(np.full((size[1], size[0], 3), 20 * k, np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()


def episode(tmp_path):
    folder = tmp_path / "ep-0123456789ab"
    (folder / "robovolo").mkdir(parents=True)
    for camera, size in (("cam_head", (640, 360)), ("cam_front", (648, 360)), ("cam_right_wrist", (640, 360))):
        write_video(folder / "robovolo" / f"{camera}.mp4", size)
    (folder / "robovolo" / "result.json").write_text(json.dumps(
        {"evaluated": True, "success": True, "task": "BananaInBowlTask", "instruction": "Put the banana in the bowl",
         "score": 1.0}))
    record = folder / "record"
    (record / "observations" / "obs_00000").mkdir(parents=True)
    (record / "observations" / "obs_00000" / "observation.json").write_text(json.dumps({"control_steps_used": 0}))
    events = [{"event": "observation", "kind": "plan", "round": 1, "observation_id": "obs_00000"},
              {"event": "plan", "plan_number": 0, "source": "code"},
              {"event": "group_started", "requested": {"active_arms": "right", "left": None, "duration_s": 0,
                                                       "right": {"target_points": [[0, 0, 1], [0.04, 0, 1]],
                                                                 "orientation_point": [0.02, 0, 1.1]},
                                                       "grippers": {"right": {"command": "close", "when": "after"}}},
               "timing": {"control_dt_s": 1 / 15}},
              *[{"event": "control_step", "sim_time_s": k / 15} for k in range(1, 5)],
              {"event": "gripper", "measured": {"right": {"result": "closed empty (fingers at 1.8 mm; a thing thinner "
                                                                     "than 6.0 mm reads the same)"}}},
              {"event": "group_completed"}]
    (record / "execution.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (record / "episode.json").write_text(json.dumps({"task": "BananaInBowlTask", "instruction": "Put the banana in the bowl"}))
    return folder


def test_a_robovolo_episode_renders_with_its_three_cameras(tmp_path):
    folder = episode(tmp_path)
    assert video.camera_video(folder, "cam_front").endswith("robovolo/cam_front.mp4")
    result = video.render(folder, tmp_path / "annotated.mp4", "test")
    assert result["frames"] == 8 and result["success"] is True and result["task"] == "BananaInBowlTask"
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            str(tmp_path / "annotated.mp4")], capture_output=True, text=True).stdout.strip()
    assert probe == f"{video.W},{video.H}"
    assert video.grip_text("right", "closed empty (fingers at 1.8 mm; a thing thinner than 6.0 mm reads the same)") == \
        "右爪：合到底（空，或东西比 6.0 mm 薄）"


def test_fit_keeps_the_aspect():
    from PIL import Image

    tile = video.fit(Image.new("RGB", (640, 360), (255, 0, 0)), video.HEAD)
    assert tile.size == (960, 720) and tile.getpixel((480, 360)) == (255, 0, 0) and tile.getpixel((480, 10)) == video.BG
