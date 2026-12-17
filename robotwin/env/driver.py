"""One RoboTwin 2.0 episode for WorldRUA's policy server: the environment side, in RoboTwin's own interpreter.

    python -m robotwin.env.driver --robotwin-root R --task T --seed S [--index K] --port P --out DIR
        [--task-config demo_clean] [--embodiment ARX-X5,ARX-X5,0.6] [--instruction-type seen|unseen]
        [--mode dev|evaluation] [--max-seed-tries 200] [--seed-cache FILE|none] [--video]

The scene, the seed and the instruction follow RoboTwin's own evaluation (``scripts/eval_policy_xpolicylab.py``,
``eval_remote_policy``): from ``100000 * (1 + S)`` upward, each seed's scene is built and RoboTwin's expert runs on it
once (``setup_demo`` + ``play_once``); a seed whose scene is unstable, whose expert raises, or whose expert does not
pass the task's success check gives no episode. The episode is the K-th seed (from 0) that gives one: its scene is
built again from the same seed, and its instruction is generated from the expert's episode info the official way
(``build_instruction``: ``generate_episode_descriptions``, then ``random.Random(f"{seed}:select")``). K = 0..99
are the 100 episodes of RoboTwin's evaluation of seed S. Expert outcomes per seed are cached (``--seed-cache``) so
that a later episode index needs only its own seed's expert run.

The loop is that of ``robodojo/policy/deploy.py``, with the re-ask of PyRUA-Lean's adapter (RoboTwin's own client
cannot wait for a planner without spending steps): reset; then, until the episode ends, observe, ``update_obs``,
ask ``get_action`` again while the policy answers "wait" (no step is taken), and take each action with
``take_action(..., 'qpos')``. The episode ends at RoboTwin's success (set inside ``take_action`` at the first physics
step at which the task's ``check_success`` holds) or at its step limit (``_eval_step_limit.yml``). What the policy
receives is :func:`robotwin.env.convert.observation` and nothing else: never the task's name, the seed, depth,
segmentation, object poses or the success flag. ``prepare_case`` is not sent; ``trial_end`` carries no payload.

The verdict goes to ``DIR/result.json`` only after ``trial_end``, when the policy has reset and stopped its planner.
Exit status: 0 verdict written; 2 no verdict (infrastructure); 3 no seed gave an episode within the tries;
4 refused (a withheld task outside an evaluation, a bad argument).
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from robotwin import tasks
from robotwin.env import convert, shadow

EXIT_VERDICT, EXIT_NO_VERDICT, EXIT_NO_SEED, EXIT_REFUSED = 0, 2, 3, 4
CONFIG_EMBODIMENT = "config"
ARX_X5_PAIR = ("ARX-X5", "ARX-X5", 0.6)
DEFAULT_EMBODIMENT = ARX_X5_PAIR
FINGER_READING_ROBOTS = (("aloha-agilex",),)
#: RoboTwin's evaluation generates its instruction candidates with test_num = 100 (its default).
INSTRUCTION_TEST_NUM = 100
DEFAULT_SEED_CACHE = "/mnt/sqh/rsi/robotwin/worldrua_runs/seed_cache.json"
#: Observation fields RoboTwin computes only when asked: all off (the policy never receives them).
NOT_OBSERVED = ("depth", "pointcloud", "mesh_segmentation", "actor_segmentation", "third_view", "observer")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [driver] {message}", flush=True)


def parse_embodiment(text) -> tuple | None:
    """``config`` (None: the task config's robot), one robot name, or ``left,right,distance``."""
    if isinstance(text, (list, tuple)):
        parts = [str(p).strip() for p in text]
    else:
        if str(text).strip() == CONFIG_EMBODIMENT:
            return None
        parts = [p.strip() for p in str(text).split(",")]
    if len(parts) == 1 and parts[0]:
        return (parts[0],)
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise ValueError("embodiment: config, one name, or left,right,distance")
    return (parts[0], parts[1], float(parts[2]))


def embodiment_name(embodiment: tuple) -> str:
    return ",".join(str(x) for x in embodiment)


class SeedCache:
    """Expert outcomes per seed, shared by episodes: only what the seed decides (``ok``, ``unstable``,
    ``expert_failed``); an error raised while building or solving the scene is not kept (it may be ours)."""

    KEPT = ("ok", "unstable", "expert_failed")

    def __init__(self, path: str | None, key: str):
        self.path = None if path in (None, "", "none") else Path(path)
        self.key = key

    def _locked(self, update=None) -> dict:
        if self.path is None:
            return {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                try:
                    data = json.loads(self.path.read_text())
                except (OSError, ValueError):
                    data = {}
                if update is not None:
                    data.setdefault(self.key, {}).update(update)
                    tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}")
                    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
                    os.replace(tmp, self.path)
                return dict(data.get(self.key) or {})
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def get(self, seed: int) -> str | None:
        return self._locked().get(str(seed))

    def put(self, seed: int, outcome: str) -> None:
        if outcome in self.KEPT:
            self._locked({str(seed): outcome})


class Video:
    """Head, left wrist and right wrist side by side, one frame per control step (ffmpeg, 10 fps)."""

    def __init__(self, path: Path | None):
        self.path, self.proc, self.size = path, None, None

    def frame(self, raw: dict) -> None:
        if self.path is None:
            return
        tiles = [np.asarray(raw["observation"][name]["rgb"], dtype=np.uint8) for name in convert.CAMERAS]
        height = min(t.shape[0] for t in tiles)
        image = np.concatenate([t[:height] for t in tiles], axis=1)
        if self.proc is None:
            self.size = (image.shape[1], image.shape[0])
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                 f"{self.size[0]}x{self.size[1]}", "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", str(self.path)], stdin=subprocess.PIPE)
        if (image.shape[1], image.shape[0]) == self.size:
            self.proc.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=60)
            except Exception:  # noqa: BLE001 - the video is a by-product
                self.proc.kill()
            self.proc = None


class RoboTwin:
    """RoboTwin's own code, imported from its root: the task class, its configs, the official evaluation helpers."""

    def __init__(self, root: Path):
        # Not resolved: the shadow root's envs/ is a link into the checkout, and RoboTwin takes its root
        # (envs._GLOBAL_CONFIGS.ROOT_PATH: configs, assets) from the path envs/ is imported by.
        self.root = Path(os.path.abspath(root))
        if not (self.root / "envs").is_dir() or not (self.root / "env_cfg" / "task_config").is_dir():
            raise ValueError(f"not a RoboTwin 2.0 root: {self.root}")
        # RoboTwin resolves ./assets and its configs from the working directory and from the envs package's path.
        os.chdir(self.root)
        for path in (self.root / "description" / "utils", self.root / "scripts", self.root):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        envs = importlib.import_module("envs")
        if not str(envs.__file__).startswith(str(self.root) + os.sep):
            raise RuntimeError(f"RoboTwin's envs imported from {envs.__file__}, not from {self.root}")
        # The official evaluation script puts its own resolved root (the checkout behind the shadow root's links)
        # first on sys.path; envs is imported already, from this root, and this root goes first again.
        self.official = importlib.import_module("eval_policy_xpolicylab")
        resolved = Path(self.official.__file__).resolve().parents[1]
        if resolved != self.root:
            stale = {str(resolved), str(resolved / "scripts"), str(resolved / "description" / "utils")}
            sys.path[:] = [p for p in sys.path if p not in stale]
        sys.path.insert(0, str(self.root))
        from envs._GLOBAL_CONFIGS import ROOT_PATH
        from envs.utils.create_actor import UnStableError

        if Path(ROOT_PATH).resolve() != self.root.resolve() or not str(ROOT_PATH).startswith(str(self.root)):
            raise RuntimeError(f"RoboTwin's ROOT_PATH is {ROOT_PATH}, not {self.root}")
        self.UnStableError = UnStableError

    def task_args(self, task: str, task_config: str, embodiment: tuple, scratch: Path) -> dict:
        """The task's arguments as RoboTwin's evaluation assembles them (``load_task_args``), with the embodiment
        given here, evaluation mode, and nothing recorded or rendered beyond what the observation needs."""
        import yaml
        from envs import CONFIGS_PATH

        with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml"), encoding="utf-8") as handle:
            args = yaml.safe_load(handle)
        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as handle:
            kinds = yaml.safe_load(handle)
        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), encoding="utf-8") as handle:
            cameras = yaml.safe_load(handle)

        def robot_file(name):
            path = kinds[name]["file_path"]
            if path is None:
                raise ValueError(f"no embodiment files for {name}")
            return path

        def robot_config(path):
            with open(os.path.join(path, "config.yml"), encoding="utf-8") as handle:
                return yaml.safe_load(handle)

        if embodiment is None:
            embodiment = parse_embodiment(args.get("embodiment") or [])
        args.update(task_name=task, task_config=task_config, ckpt_setting="none", policy_name="WorldRUA",
                    embodiment=list(embodiment))
        head = args["camera"]["head_camera_type"]
        args["head_camera_h"], args["head_camera_w"] = cameras[head]["h"], cameras[head]["w"]
        if len(embodiment) == 1:
            args.update(left_robot_file=robot_file(embodiment[0]), right_robot_file=robot_file(embodiment[0]),
                        dual_arm_embodied=True)
        else:
            args.update(left_robot_file=robot_file(embodiment[0]), right_robot_file=robot_file(embodiment[1]),
                        embodiment_dis=float(embodiment[2]), dual_arm_embodied=False)
        args["left_embodiment_config"] = robot_config(args["left_robot_file"])
        args["right_embodiment_config"] = robot_config(args["right_robot_file"])
        data_type = args.setdefault("data_type", {})
        data_type.update(rgb=True, qpos=True, endpose=True, **{key: False for key in NOT_OBSERVED})
        args.update(eval_mode=True, render_freq=0, collect_data=False, save_data=False, need_plan=True,
                    eval_video_log=False, eval_video_save_dir=None, save_path=str(scratch))
        return args

    def close(self, task_env, clear_cache: bool = False) -> None:
        self.official.safe_close_env(task_env, clear_cache=clear_cache)


def expert_check(rt: RoboTwin, task_env, args: dict, seed: int, index: int) -> tuple[str, dict | None]:
    """RoboTwin's expert on the seed's scene: ``ok`` with the episode info, else why the seed gives no episode."""
    try:
        task_env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **args)
        info = task_env.play_once()
        ok = bool(task_env.plan_success and task_env.check_success())
        task_env.close_env()
    except rt.UnStableError:
        rt.close(task_env)
        return "unstable", None
    except Exception as error:  # noqa: BLE001 - recorded as the seed's outcome, as RoboTwin's evaluation does
        rt.close(task_env)
        return type(error).__name__, None
    return ("ok" if ok else "expert_failed"), (info if ok else None)


def find_episode(rt: RoboTwin, task_env, args: dict, first_seed: int, index: int, tries: int,
                 cache: SeedCache) -> tuple[int | None, dict | None, list]:
    """The seed of episode ``index`` (the index-th seed from ``first_seed`` that gives an episode) and its expert's
    episode info; seeds known from the cache are counted without running their expert again."""
    seen, history = -1, []
    for seed in range(first_seed, first_seed + tries):
        known = cache.get(seed)
        if known is not None and known != "ok":
            history.append([seed, known, "cached"])
            continue
        if known == "ok" and seen + 1 < index:
            seen += 1
            history.append([seed, known, "cached"])
            continue
        started = time.monotonic()
        outcome, info = expert_check(rt, task_env, args, seed, index)
        cache.put(seed, outcome)
        history.append([seed, outcome, round(time.monotonic() - started, 1)])
        log(f"seed {seed}: {outcome}")
        if outcome == "ok":
            seen += 1
            if seen == index:
                return seed, info, history
    return None, None, history


def episode_instruction(official, task_args: dict, info: dict | None, instruction_type: str, seed: int, task: str) -> str:
    """The episode's sentence as RoboTwin's evaluation picks it (``build_instruction``). RoboTwin falls back to the
    task's name when no sentence can be generated; that name never reaches the agent, so the episode is refused."""
    instruction = official.build_instruction(task_args, info or {"info": {}}, instruction_type, INSTRUCTION_TEST_NUM, seed)
    if not isinstance(instruction, str) or not instruction.strip() or task in instruction or instruction.strip() == task:
        raise RuntimeError("no instruction sentence was generated for this episode (RoboTwin fell back to the task name)")
    return instruction.strip()


def measured_joints(task_env) -> dict:
    robot = task_env.robot
    return {"left": list(robot.get_left_arm_real_jointState())[:6], "right": list(robot.get_right_arm_real_jointState())[:6]}


def finger_readings(task_env) -> dict:
    """Each arm's measured finger slide positions as their mean over the slides' travel in [0, 1]."""
    robot = task_env.robot
    out = {}
    for arm, entity, gripper in (("left", robot.left_entity, robot.left_gripper),
                                 ("right", robot.right_entity, robot.right_gripper)):
        joints = entity.get_active_joints()
        qpos = np.asarray(entity.get_qpos(), float)
        values = []
        for joint, _scale, _offset in gripper:
            lo, hi = (float(v) for v in np.asarray(joint.get_limits(), float).reshape(-1)[:2])
            values.append((float(qpos[joints.index(joint)]) - lo) / (hi - lo))
        out[arm] = float(np.clip(np.mean(values), 0.0, 1.0))
    return out


def episode_over(task_env) -> bool:
    return bool(task_env.eval_success) or task_env.take_action_cnt >= task_env.step_lim


def run_episode(task_env, client, instruction: str, video: Video, *, embodiment: str | None = None,
                readings: bool = False) -> dict:
    """WorldRUA's loop (robodojo/policy/deploy.py): observe, update_obs, get_action (again while waiting), act."""
    waits = calls = 0
    client.call(func_name="reset")
    try:
        while not episode_over(task_env):
            raw = task_env.get_obs()
            video.frame(raw)
            obs = convert.observation(raw, instruction=instruction, measured_joints=measured_joints(task_env),
                                      step=task_env.take_action_cnt, step_limit=task_env.step_lim,
                                      gripper_readings=finger_readings(task_env) if readings else None,
                                      embodiment=embodiment)
            client.call(func_name="update_obs", obs=obs)
            actions = client.call(func_name="get_action")
            calls += 1
            while convert.waiting(actions):
                waits += 1
                actions = client.call(func_name="get_action")
            for action in actions:
                task_env.take_action(convert.qpos_action(action), action_type="qpos")
                if episode_over(task_env):
                    break
        video.frame(task_env.get_obs())
    finally:
        # The standard lifecycle notification, with no result in it.
        try:
            client.call(func_name="trial_end", obs={})
        except Exception as error:  # noqa: BLE001 - must not hide the episode's own error
            log(f"trial_end failed: {type(error).__name__}: {error}")
    return {"get_action_calls": calls, "wait_answers": waits}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robotwin-root", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True, help="Evaluation seed S: seeds from 100000 * (1 + S).")
    parser.add_argument("--index", type=int, default=0, help="Episode K of that seed (the K-th seed giving one).")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--embodiment", default=CONFIG_EMBODIMENT,
                        help="config (the task config's robot: aloha-agilex in the official configs), a robot name, "
                             "or left,right,distance (ARX-X5,ARX-X5,0.6).")
    parser.add_argument("--instruction-type", choices=("seen", "unseen"), default=None,
                        help="Default: the task config's eval_instruction.")
    parser.add_argument("--mode", choices=tasks.MODES, default="dev")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True, help="Folder for result.json (and video.mp4).")
    parser.add_argument("--max-seed-tries", type=int, default=200)
    parser.add_argument("--seed-cache", default=DEFAULT_SEED_CACHE)
    parser.add_argument("--video", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        tasks.guard(args.task, args.mode)
        embodiment = parse_embodiment(args.embodiment)
        if args.seed < 0 or args.index < 0:
            raise ValueError("seed and index are non-negative")
    except (tasks.Refused, ValueError) as error:
        log(f"refused: {error}")
        return EXIT_REFUSED
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def stop(_signum, _frame):
        raise SystemExit("driver termination requested")

    signal.signal(signal.SIGTERM, stop)
    started = time.time()
    result = {"schema": "worldrua.robotwin.result/1", "task": args.task, "task_config": args.task_config,
              "embodiment": None if embodiment is None else list(embodiment), "seed_index": args.seed,
              "episode_index": args.index, "mode": args.mode,
              "evaluated": False, "success": None, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    code = EXIT_NO_VERDICT
    rt = task_env = client = None
    video = Video(out / "video.mp4" if args.video else None)
    try:
        rt = RoboTwin(Path(args.robotwin_root))
        task_args = rt.task_args(args.task, args.task_config, embodiment, out / "robotwin_scratch")
        embodiment = parse_embodiment(task_args["embodiment"])
        result["embodiment"] = list(embodiment)
        shadow.check_planner_files(task_args)
        instruction_type = rt.official.resolve_eval_instruction({"instruction_type": args.instruction_type}, task_args)
        task_args["eval_instruction"] = instruction_type
        task_env = rt.official.class_decorator(args.task)
        cache = SeedCache(args.seed_cache, f"{args.task}|{args.task_config}|{embodiment_name(embodiment)}")
        first = 100000 * (1 + args.seed)
        seed, info, history = find_episode(rt, task_env, task_args, first, args.index, args.max_seed_tries, cache)
        result["seeds"] = history
        if seed is None:
            result["error"] = f"no seed gave episode {args.index} in {args.max_seed_tries} tries from {first}"
            code = EXIT_NO_SEED
            return code
        result["sim_seed"] = seed
        task_env.setup_demo(now_ep_num=args.index, seed=seed, is_test=True, **task_args)
        instruction = episode_instruction(rt.official, task_args, info, instruction_type, seed, args.task)
        task_env.set_instruction(instruction=instruction)
        result.update(instruction=instruction, instruction_type=instruction_type, step_limit=int(task_env.step_lim),
                      table_top_z=round(0.74 + float(getattr(task_env, "table_z_bias", 0.0) or 0.0), 4))
        log(f"episode: seed {seed}, step limit {task_env.step_lim}, instruction {instruction!r}")
        from client_server.ws import WsModelClient

        client = WsModelClient(url=f"ws://{args.host}:{args.port}", evaluation_id="worldrua", trial_id="trial",
                               action_case_id="case")
        episode_started = time.time()
        loop = run_episode(task_env, client, instruction, video, embodiment=embodiment_name(embodiment),
                           readings=embodiment in FINGER_READING_ROBOTS)
        result.update(evaluated=True, success=bool(task_env.eval_success), steps=int(task_env.take_action_cnt),
                      episode_seconds=round(time.time() - episode_started, 1), **loop)
        code = EXIT_VERDICT
        log(f"verdict: {'success' if result['success'] else 'fail'} after {result['steps']} of {result['step_limit']} steps")
    except BaseException as error:  # noqa: BLE001 - every ending writes its result
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()[-4000:]
        log(f"error: {result['error']}")
        if isinstance(error, KeyboardInterrupt):
            code = EXIT_NO_VERDICT
    finally:
        video.close()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        if rt is not None and task_env is not None:
            rt.close(task_env, clear_cache=True)
        result.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=round(time.time() - started, 1),
                      video=str(out / "video.mp4") if args.video and (out / "video.mp4").is_file() else None)
        tmp = out / ".result.json.tmp"
        tmp.write_text(json.dumps(result, indent=1, default=str))
        os.replace(tmp, out / "result.json")
    return code


if __name__ == "__main__":
    sys.exit(main())
