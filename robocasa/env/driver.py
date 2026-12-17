"""Run one RoboCasa 365 episode (PandaOmron in MuJoCo) against WorldRUA's websocket policy server.

Executed as a script path (``python .../WorldRUA/robocasa/env/driver.py ...``) inside ``/mnt/sqh/rsi/robocasa/venv``
with ``WorldRUA`` appended AFTER ``site-packages`` on ``sys.path``, so ``import robocasa`` resolves to the installed
RoboCasa 365 simulator package rather than ``WorldRUA/robocasa``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

ENV_DIR = Path(__file__).resolve().parent
TREE = ENV_DIR.parents[1]
if str(TREE) not in sys.path:
    sys.path.append(str(TREE))


def _load_local(module_name: str):
    path = ENV_DIR / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"_worldrua_robocasa_env_{module_name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


convert = _load_local("convert")
tasks = _load_local("tasks")

from libero_pro.env.driver import Video, configure_egl  # noqa: E402

EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_REFUSED = 0, 2, 4


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [robocasa_driver] {message}", flush=True)


def split_kwargs(split: str) -> dict:
    if split == "target":
        return {
            "obj_instance_split": "target",
            "layout_ids": None,
            "style_ids": None,
            "layout_and_style_ids": list(zip(range(1, 11), range(1, 11))),
        }
    if split == "pretrain":
        return {"obj_instance_split": "pretrain", "layout_ids": -2, "style_ids": -2, "layout_and_style_ids": None}
    if split == "all":
        return {"obj_instance_split": None, "layout_ids": -3, "style_ids": -3, "layout_and_style_ids": None}
    raise ValueError(f"unsupported split {split!r}")


def run_loop(
    client,
    *,
    observe,
    act,
    done,
    step_limit: int,
    current_joints=None,
    base_kinematics=None,
    initial_echo: float = 1.0,
    action_dim: int = 13,
    split_indexes: dict[str, tuple[int, int]] | None = None,
) -> dict:
    client.call(func_name="reset")
    echo, steps, calls, waits = float(initial_echo), 0, 0, 0
    try:
        while steps < step_limit and not done():
            client.call(func_name="update_obs", obs=observe(echo, steps))
            actions = client.call(func_name="get_action")
            calls += 1
            while convert.waiting(actions):
                waits += 1
                actions = client.call(func_name="get_action")
            for action in actions:
                flat, echo = convert.panda_omron_action(
                    action,
                    current_joints=current_joints() if callable(current_joints) else current_joints,
                    base_kinematics=base_kinematics() if callable(base_kinematics) else base_kinematics,
                    previous_echo=echo,
                    action_dim=action_dim,
                    split_indexes=split_indexes,
                )
                act(flat)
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
    parser.add_argument("--task", required=True, help="RoboCasa 365 task name, e.g. OpenDrawer")
    parser.add_argument("--split", default="target", choices=tasks.SPLITS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mode", choices=tasks.MODES, default="dev")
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
    try:
        task_name, split_name = tasks.guard(args.task, args.split, args.seed, args.mode, scripted=args.scripted)
    except (tasks.Refused, ValueError) as exc:
        log(f"refused: {exc}")
        return EXIT_REFUSED

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result: dict = {
        "schema": "worldrua.robocasa.result/1",
        "task": task_name,
        "group": tasks.group_of(task_name),
        "split": split_name,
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
        import robocasa  # noqa: F401 — registers all 365 RoboCasa environments
        import robosuite
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from robosuite.controllers import load_composite_controller_config

        try:
            base_horizon = int(get_task_horizon(task_name))
        except Exception:  # noqa: BLE001
            base_horizon = 800
        step_limit = int(args.step_limit or round(base_horizon * 1.5))

        ccfg = load_composite_controller_config(controller=None, robot="PandaOmron")
        # Use 1:1 delta JOINT_POSITION so Kitchen._reset_internal()'s 10-step np.zeros settling holds PandaOmron's
        # official spawn configuration instead of driving joints toward zero, while step actions command exact q_goal.
        ccfg["body_parts"]["right"] = {
            "type": "JOINT_POSITION",
            "input_type": "delta",
            "input_min": -4.0,
            "input_max": 4.0,
            "output_min": -4.0,
            "output_max": 4.0,
            "kp": 250,
            "damping_ratio": 1,
            "impedance_mode": "fixed",
            "interpolation": None,
            "gripper": {"type": "GRIP"},
        }
        mj_cameras = [convert.CAMERAS[c] for c in convert.CAMERA_NAMES]
        env = robosuite.make(
            env_name=task_name,
            robots="PandaOmron",
            controller_configs=ccfg,
            camera_names=mj_cameras,
            camera_widths=convert.IMAGE_SIZE,
            camera_heights=convert.IMAGE_SIZE,
            has_renderer=False,
            has_offscreen_renderer=True,
            render_gpu_device_id=egl_id,
            horizon=max(step_limit + 100, 3000),
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=False,  # render only at policy observation boundaries (faster 20 Hz trajectory playback!)
            camera_depths=False,
            seed=int(args.seed),
            **split_kwargs(split_name),
        )
        raw_obs = env.reset()
        ep_meta = env.get_ep_meta() or {}
        instruction = str(ep_meta.get("lang") or task_name).strip()
        cc = env.robots[0].composite_controller
        splits = {k: tuple(v) for k, v in cc._action_split_indexes.items()}
        action_dim = int(env.action_dim)
        init_echo = convert.initial_gripper_echo(raw_obs["robot0_gripper_qpos"])

        result.update(
            instruction=instruction,
            base_horizon=base_horizon,
            step_limit=step_limit,
            control_hz=convert.FREQUENCY_HZ,
        )
        log(f"episode: {task_name} ({split_name} s{args.seed}), limit {step_limit}, {instruction!r}")

        sim = env.sim
        import robosuite.utils.transform_utils as T

        pc_base = cc.part_controllers.get("base")
        pc_torso = cc.part_controllers.get("torso")
        base_fwd_reversed = (
            bool(pc_base._check_forward_joint_reversed())
            if pc_base is not None and hasattr(pc_base, "_check_forward_joint_reversed")
            else False
        )

        def read_base_kinematics() -> dict:
            info: dict = {}
            if pc_base is not None:
                j0, j1 = int(pc_base.joint_index[0]), int(pc_base.joint_index[1])
                _, curr_ori = pc_base.get_base_pose()
                th = float(T.mat2euler(curr_ori)[2] - T.mat2euler(pc_base.init_ori)[2])
                info["xaxis_0"] = np.asarray(sim.data.xaxis[j0][:2], dtype=np.float64).copy()
                info["xaxis_1"] = np.asarray(sim.data.xaxis[j1][:2], dtype=np.float64).copy()
                info["legacy_theta_rad"] = th
                info["forward_reversed"] = base_fwd_reversed
            if pc_torso is not None:
                info["torso_height_m"] = float(sim.data.qpos[int(pc_torso.qpos_index[0])])
            return info

        def render_images() -> tuple[dict, dict]:
            images = {}
            calibration = {}
            for w_cam in convert.CAMERA_NAMES:
                mj_cam = convert.CAMERAS[w_cam]
                raw_rgb = sim.render(width=convert.IMAGE_SIZE, height=convert.IMAGE_SIZE, camera_name=mj_cam)
                images[w_cam] = convert.upright_rgb(raw_rgb)
                cid = sim.model.camera_name2id(mj_cam)
                fovy = float(sim.model.cam_fovy[cid])
                t_gl = np.eye(4, dtype=np.float64)
                t_gl[:3, :3] = np.asarray(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
                t_gl[:3, 3] = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
                calibration[w_cam] = {
                    "K": convert.pinhole(convert.IMAGE_SIZE, convert.IMAGE_SIZE, fovy),
                    "cam2world_gl": t_gl,
                }
            return images, calibration

        def extract_proprio(obs_dict: dict) -> dict:
            return {
                "joint_pos": obs_dict["robot0_joint_pos"],
                "gripper_qpos": obs_dict["robot0_gripper_qpos"],
                "eef_pos": obs_dict["robot0_eef_pos"],
                "eef_quat": obs_dict["robot0_eef_quat"],
            }

        from client_server.ws import WsModelClient

        client = WsModelClient(
            url=f"ws://{args.host}:{args.port}",
            evaluation_id="worldrua",
            trial_id="trial",
            action_case_id="case",
        )
        episode_started = time.time()
        timing = {"env_step_s": 0.0}
        state_holder = {
            "obs": raw_obs,
            "succeeded": bool(env._check_success()),
        }

        def observe(echo: float, step_count: int) -> dict:
            t0 = time.time()
            images, calibration = render_images()
            timing["env_step_s"] += time.time() - t0
            video.frame(images)
            return convert.observation(
                images,
                calibration,
                extract_proprio(state_holder["obs"]),
                instruction=instruction,
                gripper_echo=echo,
                step=step_count,
                step_limit=step_limit,
            )

        def act(flat_action: np.ndarray) -> None:
            t0 = time.time()
            next_obs, _rew, _done, _info = env.step(flat_action)
            timing["env_step_s"] += time.time() - t0
            state_holder["obs"] = next_obs
            if args.video:
                imgs, _ = render_images()
                video.frame(imgs)
            if not state_holder["succeeded"] and bool(env._check_success()):
                state_holder["succeeded"] = True

        loop = run_loop(
            client,
            observe=observe,
            act=act,
            done=lambda: bool(state_holder["succeeded"]),
            step_limit=step_limit,
            current_joints=lambda: state_holder["obs"]["robot0_joint_pos"],
            base_kinematics=read_base_kinematics,
            initial_echo=init_echo,
            action_dim=action_dim,
            split_indexes=splits,
        )
        steps = loop["steps"]
        succeeded = bool(state_holder["succeeded"] or env._check_success())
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
