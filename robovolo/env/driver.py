"""One RoboVoLo (RoboLab) episode for WorldRUA's policy server: the environment side, in RoboLab's own interpreter.

    python -m robovolo.env.driver --task T --trial K --port P --out DIR [--suite robovolo|benchmark]
        [--mode dev|evaluation] [--scripted] [--instruction-type default] [--video]

The environment is RoboLab's official joint-position DROID environment for the task (``auto_register_droid_envs``
with the camera preset every RoboVoLo policy gets, the over-the-left-shoulder and wrist cameras; the front camera
is RoboLab's viewport camera, present in every registration), built with RoboLab's ``create_env`` as its runner
builds it (seed 0, one environment). The episode follows RoboLab's ``run_episode``: ``env.reset()`` twice, the
recorder's per-trial file ``run_<K>.hdf5``, then one action per control step until the environment terminates
(the task's success term, or its time-out at ``episode_length_s`` x 15 Hz). The loop differs by PyRUA-Lean's re-ask:
while the policy answers "wait" it is asked again and the simulator does not step (RoboLab's runner also blocks on
its policy without stepping). The verdict is RoboLab's own: ``env.get_env_results()`` and ``summarize_run`` (the
official success, score and reason, written as RoboLab's ``episode_results.jsonl`` in ``DIR/robolab``).

RoboVoLo's three trials of a task start from the same authored scene (the task pack defines no reset event and the
runner passes no seed); trial K is run K of the official runner. Each trial runs in its own process here.

What the policy receives is :func:`robovolo.env.convert.observation` and nothing else: never the task's name or
category, the trial, depth, segmentation, the ground-truth state, object poses, the subtask progress or the success
flag. ``trial_end`` carries no payload; the verdict goes to ``DIR/result.json`` only after it.
Exit status: 0 verdict written; 2 no verdict (infrastructure); 4 refused.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_REFUSED = 0, 2, 4
#: The camera preset every RoboVoLo policy is given (RoboLab policies/volo/run.py, pi05: WRIST_LEFT).
CAMERA_PRESET = "WRIST_LEFT"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [driver] {message}", flush=True)


class Stream:
    """One ffmpeg encoder fed with RGB frames of one size."""

    def __init__(self, path: Path, fps: int):
        self.path, self.fps, self.proc, self.size = path, fps, None, None

    def write(self, image) -> None:
        import numpy as np

        if image.shape[1] % 2:
            image = image[:, :-1]
        if self.proc is None:
            self.size = (image.shape[1], image.shape[0])
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                 f"{self.size[0]}x{self.size[1]}", "-framerate", str(self.fps), "-i", "-", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", str(self.path)], stdin=subprocess.PIPE)
        if (image.shape[1], image.shape[0]) == self.size:
            self.proc.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=120)
            except Exception:  # noqa: BLE001 - the video is a by-product
                self.proc.kill()
            self.proc = None


class Video:
    """One frame per control step (15 fps): the three cameras side by side in ``video.mp4`` (the raw video), and each
    camera alone in ``<camera>.mp4`` (360 rows), from which worldrua.lab.video renders the annotated episode."""

    def __init__(self, folder: Path | None, fps: int = 15):
        self.folder, self.fps, self.streams = folder, fps, {}

    def frame(self, images: dict) -> None:
        if self.folder is None:
            return
        import numpy as np

        from robovolo.env import convert

        tiles = {}
        for camera in convert.CAMERAS:
            tiles[camera], _ = convert.scaled(images[camera], np.eye(3), convert.SENT_ROWS)
        if not self.streams:
            self.streams = {"video": Stream(self.folder / "video.mp4", self.fps),
                            **{c: Stream(self.folder / f"{c}.mp4", self.fps) for c in tiles}}
        self.streams["video"].write(np.concatenate([tiles[c] for c in convert.CAMERAS], axis=1))
        for camera, tile in tiles.items():
            self.streams[camera].write(tile)

    def close(self) -> None:
        for stream in self.streams.values():
            stream.close()


def tensor(value):
    """A RoboLab observation value (torch tensor or warp array) as a NumPy array of environment 0."""
    import numpy as np

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()[0]
    try:
        import warp as wp

        return wp.to_torch(value).detach().cpu().numpy()[0]
    except Exception:  # noqa: BLE001
        return np.asarray(value)[0]


def run_loop(client, *, observe, act, done, step_limit: int) -> dict:
    """WorldRUA's loop over RoboLab's environment: observe, ``update_obs``, ``get_action`` (asked again while the
    policy answers "wait", without stepping), then each action stepped. ``observe(echo, steps)`` builds the
    observation (``echo``: WorldRUA's last gripper command), ``act(vector)`` steps the environment once with RoboLab's
    8-value action, ``done()`` says whether the environment has terminated. Ends with a payload-free ``trial_end``."""
    from robovolo.env import convert

    client.call(func_name="reset")
    echo, steps, calls, waits = 1.0, 0, 0, 0
    try:
        while steps < step_limit and not done():
            client.call(func_name="update_obs", obs=observe(echo, steps))
            actions = client.call(func_name="get_action")
            calls += 1
            while convert.waiting(actions):
                waits += 1
                actions = client.call(func_name="get_action")
            for action in actions:
                vector, echo = convert.joint_action(action)
                act(vector)
                steps += 1
                if done() or steps >= step_limit:
                    break
    finally:
        # The standard lifecycle notification, with no result in it.
        try:
            client.call(func_name="trial_end", obs={})
        except Exception as error:  # noqa: BLE001 - must not hide the episode's own error
            log(f"trial_end failed: {type(error).__name__}: {error}")
    return {"steps": steps, "get_action_calls": calls, "wait_answers": waits}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="RoboLab task class, e.g. SwapBowlFruitsTask.")
    parser.add_argument("--trial", type=int, default=0, help="Trial K (RoboLab run index).")
    parser.add_argument("--suite", choices=("robovolo", "benchmark"), default=None)
    parser.add_argument("--mode", choices=("dev", "evaluation"), default="dev")
    parser.add_argument("--scripted", action="store_true", help="The policy is the scripted stand-in (no model).")
    parser.add_argument("--instruction-type", default="default")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True, help="Folder for result.json, RoboLab's records and video.mp4.")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from robovolo.env import tasks

    try:
        suite = tasks.guard(args.task, args.mode, scripted=args.scripted)
        if args.suite and args.suite != suite:
            raise tasks.Refused(f"{args.task} is in suite {suite}, not {args.suite}")
        if args.trial < 0:
            raise ValueError("the trial is non-negative")
    except (tasks.Refused, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = {"schema": "worldrua.robovolo.result/1", "task": args.task, "suite": suite, "trial": args.trial,
              "mode": args.mode, "evaluated": False, "success": None, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    code = EXIT_NO_VERDICT
    video = Video(out if args.video else None)
    env = client = app = None

    def stop(_signum, _frame):
        raise SystemExit("driver termination requested")

    signal.signal(signal.SIGTERM, stop)
    try:
        import cv2  # noqa: F401  (RoboLab: before isaaclab)
        from isaaclab.app import AppLauncher

        launcher_parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(launcher_parser)
        app_args = launcher_parser.parse_args([])
        app_args.headless, app_args.enable_cameras, app_args.device = True, True, args.device
        app = AppLauncher(app_args).app

        import numpy as np
        import torch

        import robolab.constants
        from robolab.constants import set_output_dir
        from robolab.core.environments.factory import get_envs
        from robolab.core.environments.runtime import create_env, end_episode
        from robolab.core.logging.results import get_all_env_subtask_infos, init_experiment
        from robolab.eval.summarize import summarize_run
        from robolab.registrations.droid import camera_presets
        from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

        from robovolo.env import convert

        robolab_out = out / "robolab"
        robolab_out.mkdir(parents=True, exist_ok=True)
        set_output_dir(str(robolab_out))
        auto_register_droid_envs(task_dirs=[suite], task=[args.task], cameras=getattr(camera_presets, CAMERA_PRESET))
        names = get_envs(task=[args.task])
        if len(names) != 1:
            raise RuntimeError(f"expected one registered environment for {args.task}, found {names}")
        env, env_cfg = create_env(names[0], device=args.device, num_envs=1, instruction_type=args.instruction_type,
                                  policy="WorldRUA")
        instruction = str(env_cfg.instruction)
        sensors = {"cam_head": "over_shoulder_left_camera", "cam_front": "egocentric_mirrored_camera",
                   "cam_right_wrist": "wrist_cam"}
        for name in sensors.values():
            # A camera's pose in its data is set once at start unless asked for at every update; the wrist camera
            # moves with the hand, so its calibration is the sensor's pose at each step (rendering is unchanged).
            env.scene.sensors[name].cfg.update_latest_camera_pose = True
        episode_results_file, episode_results = init_experiment(str(robolab_out))
        obs, _ = env.reset()
        obs, _ = env.reset()
        step_limit = int(env.max_episode_length)
        result.update(instruction=instruction, step_limit=step_limit, control_hz=round(1.0 / float(env.step_dt), 3))
        log(f"episode: {args.task} trial {args.trial}, step limit {step_limit}, instruction {instruction!r}")
        if env.recorder_manager is not None and hasattr(env.recorder_manager, "set_hdf5_file"):
            env.recorder_manager.set_hdf5_file(f"run_{args.trial}.hdf5")
            env.recorder_manager.set_episode_index(0, env_ids=[0])
        robot = env.scene["robot"]

        def frame(observation):
            images = {cam: tensor(observation[group][key]) for cam, (group, key) in convert.CAMERAS.items()}
            calibration = {}
            for cam, name in sensors.items():
                data = env.scene.sensors[name].data
                calibration[cam] = {"K": tensor(data.intrinsic_matrices), "pos_w": tensor(data.pos_w),
                                    "quat_w_opengl": tensor(data.quat_w_opengl)}
            proprio = {k: tensor(observation["proprio_obs"][k]) for k in ("arm_joint_pos", "gripper_pos", "ee_pos", "ee_quat")}
            # World frame throughout (the camera sensors report world poses); the robot root is the robot's own state.
            root = np.r_[tensor(robot.data.root_pos_w), tensor(robot.data.root_quat_w)]
            return images, calibration, proprio, root

        import omni.kit.app
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        kit_app = omni.kit.app.get_app()
        from client_server.ws import WsModelClient

        client = WsModelClient(url=f"ws://{args.host}:{args.port}", evaluation_id="worldrua", trial_id="trial",
                               action_case_id="case")
        subtask_status = []
        episode_started = time.time()
        timing = {"env_step_s": 0.0}
        current = {"frame": frame(obs)}
        video.frame(current["frame"][0])

        def observe(echo, steps):
            while not timeline.is_playing():
                kit_app.update()
            images, calibration, proprio, root = current["frame"]
            return convert.observation(images, calibration, proprio, root, instruction=instruction,
                                       gripper_echo=echo, step=steps, step_limit=step_limit)

        def act(vector):
            t0 = time.time()
            observation, _reward, _term, _trunc, _info = env.step(
                torch.tensor(vector, dtype=torch.float32, device=env.device).reshape(1, -1))
            timing["env_step_s"] += time.time() - t0
            subtask_status.append(get_all_env_subtask_infos(env))
            current["frame"] = frame(observation)
            video.frame(current["frame"][0])

        loop = run_loop(client, observe=observe, act=act, done=lambda: bool(env.all_terminated), step_limit=step_limit)
        steps, calls, waits = loop["steps"], loop["get_action_calls"], loop["wait_answers"]
        timing["policy_s"] = round(time.time() - episode_started - timing["env_step_s"], 1)
        env_results = env.get_env_results()
        run_name = f"{names[0]}_{args.trial}"
        timing.update(wall_total_s=round(time.time() - episode_started, 1), steps=steps)
        episode_results = summarize_run(env_results=env_results, msgs=subtask_status, env=env, env_cfg=env_cfg,
                                        num_envs=1, run_idx=args.trial, run_name=run_name, task_env=names[0],
                                        scene_output_dir=str(robolab_out), policy="WorldRUA",
                                        episode_results=episode_results, episode_results_file=episode_results_file,
                                        enable_subtask_progress=robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING,
                                        timing=timing, instruction_type=args.instruction_type)
        summary = next((r for r in reversed(episode_results or []) if isinstance(r, dict)
                        and r.get("env_name") == names[0] and r.get("run") == args.trial), None) or {}
        success = env_results[0].get("success")
        result.update(evaluated=True, success=bool(success), steps=steps,
                      terminated_at_step=env_results[0].get("step"), score=summary.get("score"),
                      reason=summary.get("reason"), events=summary.get("events"), get_action_calls=calls,
                      wait_answers=waits, episode_seconds=round(time.time() - episode_started, 1),
                      policy_seconds=round(timing["policy_s"], 1), env_step_seconds=round(timing["env_step_s"], 1))
        try:
            end_episode(env)
        except Exception as error:  # noqa: BLE001
            log(f"end_episode: {type(error).__name__}: {error}")
        code = EXIT_VERDICT
        log(f"verdict: {'success' if result['success'] else 'fail'} after {steps} of {step_limit} steps "
            f"(score {result.get('score')})")
    except BaseException as error:  # noqa: BLE001 - every ending writes its result
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()[-4000:]
        log(f"error: {result['error']}")
    finally:
        video.close()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        result.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=round(time.time() - started, 1),
                      video=str(out / "video.mp4") if args.video and (out / "video.mp4").is_file() else None)
        tmp = out / ".result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1, default=str))
        os.replace(tmp, out / "result.json")
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
        if app is not None:
            try:
                app.close()
            except Exception:  # noqa: BLE001
                pass
    return code


if __name__ == "__main__":
    sys.exit(main())
