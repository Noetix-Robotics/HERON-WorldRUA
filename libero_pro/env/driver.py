"""Run one LIBERO / LIBERO-Pro episode in MuJoCo 3.3.0 against WorldRUA's websocket policy server.

    python -m libero_pro.env.driver --suite S --task-id T --seed K --port P --out DIR
        [--mode dev|evaluation] [--scripted] [--cuda-device 0] [--step-limit N] [--video]

Protocol:
1. Pin hardware NVIDIA EGL via ``MUJOCO_EGL_DEVICE_ID`` (without ``CUDA_VISIBLE_DEVICES`` so robosuite's CVD substring
   assertion never misfires).
2. Load ``suite`` from ``liberopro`` (for perturbation suites) or ``libero`` (for standard suites), build
   ``OffScreenRenderEnv`` at 256x256 with absolute 7-DoF ``JOINT_POSITION`` control (``kp=250``, critically damped,
   20 Hz, native ``PandaGripper``), reset to ``init_states[seed % len(init_states)]``, and hold the initial joints
   with open gripper for 10 settle steps (official LIBERO evaluation settle).
3. Stream allowlisted RGB + proprioception + live MuJoCo camera calibration to WorldRUA's policy server until
   ``env.check_success()`` returns True or ``step_limit`` is reached; finish with a payload-free ``trial_end``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import signal
import sys
import time
import traceback
from pathlib import Path

from robovolo.env.driver import Stream

EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_REFUSED = 0, 2, 4
SETTLE_STEPS = 10
IMAGE_SIZE = 256


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [libero_driver] {message}", flush=True)


def configure_egl(cuda_device: int | None) -> int:
    """Resolve hardware NVIDIA EGL device index matching physical CUDA ordinal, clearing CUDA_VISIBLE_DEVICES."""
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    if cuda_device is None:
        cuda_device = 0
    existing = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if existing is not None and existing.isdigit():
        return int(existing)
    try:
        from mujoco.egl import egl_ext as EGL
        from OpenGL.EGL.EXT.device_base import eglQueryDeviceStringEXT

        libegl = ctypes.CDLL("libEGL.so.1")
        libegl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        libegl.eglGetProcAddress.restype = ctypes.c_void_p
        proc = libegl.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
        query = ctypes.cast(
            proc,
            ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)),
        )
        mapping: dict[int, int] = {}
        for egl_idx, dev in enumerate(EGL.eglQueryDevicesEXT()):
            ext = (eglQueryDeviceStringEXT(dev, 0x3055) or b"").decode(errors="replace")
            if "EGL_NV_device_cuda" not in ext:
                continue
            addr = ctypes.cast(dev, ctypes.c_void_p).value
            val = ctypes.c_ssize_t(-1)
            if query(ctypes.c_void_p(addr), 0x323A, ctypes.byref(val)) == 1 and val.value >= 0:
                mapping[int(val.value)] = egl_idx
        egl_id = mapping.get(int(cuda_device), int(cuda_device))
    except Exception as exc:  # noqa: BLE001
        log(f"EGL probe warning ({exc}); defaulting to ordinal {cuda_device}")
        egl_id = int(cuda_device)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    return egl_id


class Video:
    def __init__(self, folder: Path | None, fps: int = 20):
        self.folder, self.fps, self.streams = folder, fps, {}

    def frame(self, images: dict) -> None:
        if self.folder is None:
            return
        import numpy as np

        cams = list(images.keys())
        if not self.streams:
            self.streams = {
                "video": Stream(self.folder / "video.mp4", self.fps),
                **{c: Stream(self.folder / f"{c}.mp4", self.fps) for c in cams},
            }
        self.streams["video"].write(np.concatenate([images[c] for c in cams], axis=1))
        for cam in cams:
            self.streams[cam].write(images[cam])

    def close(self) -> None:
        for stream in self.streams.values():
            stream.close()


def read_bddl_language(bddl_path: str, fallback: str) -> str:
    try:
        text = Path(bddl_path).read_text(encoding="utf-8")
    except OSError:
        return fallback
    match = re.search(r"\(:language\s+([^)]+)\)", text)
    return match.group(1).strip() if match and match.group(1).strip() else fallback


def run_loop(client, *, observe, act, done, step_limit: int) -> dict:
    """Episode loop: reset -> update_obs -> get_action (re-ask on wait without stepping) -> step -> empty trial_end."""
    from libero_pro.env import convert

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
                vector, echo = convert.joint_action(action, previous_echo=echo)
                act(vector)
                steps += 1
                if done() or steps >= step_limit:
                    break
    finally:
        try:
            client.call(func_name="trial_end", obs={})
        except Exception as exc:  # noqa: BLE001
            log(f"trial_end warning: {type(exc).__name__}: {exc}")
    return {"steps": steps, "get_action_calls": calls, "wait_answers": waits}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, help="e.g. libero_spatial_task or libero_spatial")
    parser.add_argument("--task-id", type=int, required=True, help="Task index within suite (0..9)")
    parser.add_argument("--seed", type=int, default=0, help="Init-state index / trial seed (0..9 for Core-800)")
    parser.add_argument("--mode", choices=("dev", "evaluation"), default="dev")
    parser.add_argument("--scripted", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--step-limit", type=int, default=None)
    parser.add_argument("--video", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from libero_pro.env import convert, tasks

    try:
        suite_name = tasks.guard(args.suite, args.task_id, args.seed, args.mode, scripted=args.scripted)
    except (tasks.Refused, ValueError) as exc:
        log(f"refused: {exc}")
        return EXIT_REFUSED

    step_limit = int(args.step_limit or tasks.default_step_limit(suite_name))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result: dict = {
        "schema": "worldrua.libero_pro.result/1",
        "suite": suite_name,
        "task_id": int(args.task_id),
        "seed": int(args.seed),
        "mode": args.mode,
        "evaluated": False,
        "success": None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    code = EXIT_NO_VERDICT
    video = Video(out if args.video else None, fps=convert.FREQUENCY_HZ)
    env = client = None

    def stop(_signum, _frame):
        raise SystemExit("driver termination requested")

    signal.signal(signal.SIGTERM, stop)
    try:
        egl_id = configure_egl(args.cuda_device)
        import numpy as np
        import torch

        _orig_torch_load = torch.load

        def _patched_torch_load(*a, **kw):
            kw.setdefault("weights_only", False)
            return _orig_torch_load(*a, **kw)

        torch.load = _patched_torch_load

        import robosuite as suite

        _orig_lcc = suite.load_composite_controller_config

        def _joint_abs_controller(controller=None, robot=None, **kw):
            cfg = _orig_lcc(controller=None, robot=robot, **kw)
            cfg["body_parts"]["right"] = {
                "type": "JOINT_POSITION",
                "input_type": "absolute",
                "input_min": -3.2,
                "input_max": 3.8,
                "kp": 250,
                "damping_ratio": 1,
                "impedance_mode": "fixed",
                "interpolation": None,
                "gripper": {"type": "GRIP"},
            }
            return cfg

        suite.load_composite_controller_config = _joint_abs_controller

        if suite_name in tasks.ALL_PRO_SUITES:
            import liberopro.liberopro as core_pkg
            from liberopro.liberopro.benchmark import get_benchmark_dict
            from liberopro.liberopro.envs import OffScreenRenderEnv
        else:
            import libero.libero as core_pkg
            from libero.libero.benchmark import get_benchmark_dict
            from libero.libero.envs import OffScreenRenderEnv

        installed_root = os.path.dirname(os.path.abspath(core_pkg.__file__))
        try:
            configured_root = core_pkg.get_libero_path("benchmark_root")
        except Exception:  # noqa: BLE001
            configured_root = None
        if configured_root != installed_root:
            core_pkg.set_libero_default_path(installed_root)

        bench = get_benchmark_dict()[suite_name]()
        task_obj = bench.get_task(int(args.task_id))
        bddl_path = bench.get_task_bddl_file_path(int(args.task_id))
        instruction = read_bddl_language(bddl_path, str(task_obj.language))
        init_states = bench.get_task_init_states(int(args.task_id))
        if len(init_states) == 0:
            raise RuntimeError(f"empty init_states for {suite_name} task {args.task_id}")
        init_idx = int(args.seed) % len(init_states)

        env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=IMAGE_SIZE,
            camera_widths=IMAGE_SIZE,
            render_gpu_device_id=egl_id,
            horizon=max(step_limit + SETTLE_STEPS + 100, 2000),
            ignore_done=True,
            controller=None,
        )
        env.seed(int(args.seed))
        env.reset()
        raw_obs = env.set_init_state(init_states[init_idx])
        q_init = np.asarray(raw_obs["robot0_joint_pos"], dtype=np.float64).copy()
        for _ in range(SETTLE_STEPS):
            raw_obs, _, _, _ = env.step(np.r_[q_init, -1.0])

        result.update(
            task_name=str(task_obj.name),
            instruction=instruction,
            init_state_index=init_idx,
            step_limit=step_limit,
            control_hz=convert.FREQUENCY_HZ,
        )
        log(f"episode: {suite_name} task {args.task_id} ({task_obj.name}) seed {args.seed}, limit {step_limit}, {instruction!r}")

        sim = env.sim

        def extract_frame(obs_dict: dict):
            images = {}
            calibration = {}
            for w_cam, (mj_cam, obs_key) in convert.CAMERAS.items():
                images[w_cam] = convert.upright_rgb(obs_dict[obs_key])
                cid = sim.model.camera_name2id(mj_cam)
                fovy = float(sim.model.cam_fovy[cid])
                t_gl = np.eye(4, dtype=np.float64)
                t_gl[:3, :3] = np.asarray(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
                t_gl[:3, 3] = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
                calibration[w_cam] = {
                    "K": convert.pinhole(IMAGE_SIZE, IMAGE_SIZE, fovy),
                    "cam2world_gl": t_gl,
                }
            proprio = {
                "joint_pos": obs_dict["robot0_joint_pos"],
                "gripper_qpos": obs_dict["robot0_gripper_qpos"],
                "eef_pos": obs_dict["robot0_eef_pos"],
                "eef_quat": obs_dict["robot0_eef_quat"],
            }
            return images, calibration, proprio

        from client_server.ws import WsModelClient

        client = WsModelClient(
            url=f"ws://{args.host}:{args.port}",
            evaluation_id="worldrua",
            trial_id="trial",
            action_case_id="case",
        )
        episode_started = time.time()
        timing = {"env_step_s": 0.0}
        state_holder = {"frame": extract_frame(raw_obs), "succeeded": bool(env.check_success()), "terminated_step": None}
        video.frame(state_holder["frame"][0])

        def observe(echo: float, step_count: int) -> dict:
            images, calibration, proprio = state_holder["frame"]
            return convert.observation(
                images,
                calibration,
                proprio,
                instruction=instruction,
                gripper_echo=echo,
                step=step_count,
                step_limit=step_limit,
            )

        def act(vector: np.ndarray) -> None:
            t0 = time.time()
            next_obs, _rew, _done, _info = env.step(vector)
            timing["env_step_s"] += time.time() - t0
            state_holder["frame"] = extract_frame(next_obs)
            video.frame(state_holder["frame"][0])
            if not state_holder["succeeded"] and bool(env.check_success()):
                state_holder["succeeded"] = True

        loop = run_loop(
            client,
            observe=observe,
            act=act,
            done=lambda: bool(state_holder["succeeded"]),
            step_limit=step_limit,
        )
        steps = loop["steps"]
        succeeded = bool(state_holder["succeeded"] or env.check_success())
        policy_s = max(0.0, time.time() - episode_started - timing["env_step_s"])
        result.update(
            evaluated=True,
            success=succeeded,
            score=1.0 if succeeded else 0.0,
            steps=steps,
            terminated_at_step=steps if succeeded else None,
            get_action_calls=loop["get_action_calls"],
            wait_answers=loop["wait_answers"],
            episode_seconds=round(time.time() - episode_started, 1),
            policy_seconds=round(policy_s, 1),
            env_step_seconds=round(timing["env_step_s"], 1),
        )
        code = EXIT_VERDICT
        log(f"verdict: {'success' if succeeded else 'fail'} after {steps} of {step_limit} steps")
    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        log(f"error: {result['error']}")
    finally:
        video.close()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        result.update(
            finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
            wall_seconds=round(time.time() - started, 1),
            video=str(out / "video.mp4") if args.video and (out / "video.mp4").is_file() else None,
        )
        tmp = out / ".result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1, default=str) + "\n")
        os.replace(tmp, out / "result.json")
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    return code


if __name__ == "__main__":
    sys.exit(main())
