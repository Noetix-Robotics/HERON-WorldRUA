# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from robodojo/policy/model.py (itself derived from Q0-Preview XPolicyLab/policy/Q0_Preview/model.py).
# Changes: the robot body is RoboTwin's (robotwin.body: table, cameras, gripper scale; robotwin.aloha for the
# Aloha-AgileX), the task brief is RoboTwin's (robotwin.brief: the instruction only), and prepare_case is accepted and
# dropped.
"""WorldRUA's policy shell for RoboTwin 2.0 (XPolicyLab Model; two arms, joint actions)."""

from __future__ import annotations

import os
import sys
import threading
import uuid
from pathlib import Path

import numpy as np

POLICY_DIR = Path(__file__).resolve().parent
TREE = POLICY_DIR.parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

from robodojo.policy.model import ACTION_WAIT_S, WAIT, PlannerProcess, load_config as _load_config  # noqa: E402
from robotwin.aloha import ALOHA_BODY, EMBODIMENT as ALOHA  # noqa: E402
from robotwin.body import ROBOTWIN_X5  # noqa: E402
from robotwin.brief import brief as robotwin_brief  # noqa: E402
from worldrua.base import body as robot_body  # noqa: E402
from worldrua.base.controller.backend import Backend  # noqa: E402
from worldrua.base.episode import Episode  # noqa: E402
from worldrua.base.observation import clean_observation  # noqa: E402

DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
DEPLOY = POLICY_DIR / "deploy.yml"
X5_PAIR = "ARX-X5,ARX-X5,0.6"
BODIES = {ALOHA: ALOHA_BODY, X5_PAIR: ROBOTWIN_X5}


def body_for(embodiment) -> tuple[str, object]:
    """The robot's name and WorldRUA's body for it; refuses a robot WorldRUA has no body for."""
    name = X5_PAIR if embodiment in (None, "") else ",".join(p.strip() for p in str(embodiment).split(","))
    if name not in BODIES:
        raise ValueError(f"no WorldRUA body for the RoboTwin robot {name!r} (known: {', '.join(BODIES)})")
    return name, BODIES[name]


def load_config(overrides: dict) -> dict:
    return _load_config(overrides, DEPLOY)


class Model:
    def __init__(self, model_cfg):
        self.model_cfg = load_config(dict(model_cfg or {}))
        if str(self.model_cfg.get("action_type") or "joint") != "joint":
            raise ValueError("Supported interface: RoboTwin 2.0 / two arms / joint")
        self.embodiment, self.body = body_for(self.model_cfg.get("embodiment"))
        robot_body.use(self.body)
        import importlib.util

        missing = [m for m in ("torch", "curobo", "transforms3d", "PIL") if importlib.util.find_spec(m) is None]
        if missing:
            raise RuntimeError(f"policy interpreter {sys.executable} lacks {missing}: the controller needs torch and "
                               "cuRobo (on m1: /root/ext/worldrua_runs/envs/policy)")
        self.backend = self.worker = self.episode = self.obs = self.planner = None
        self.fresh = self.waiting = False

    def prepare_case(self, case_meta=None):
        return None

    def reset(self):
        if self.backend is not None:
            self.backend.cancel()
        if self.worker is not None:
            self.worker.join(timeout=60)
            if self.worker.is_alive():
                raise RuntimeError("Previous policy worker did not stop; refusing overlapping episodes")
        if self.planner is not None:
            self.planner.stop()
        if self.backend is not None:
            self.backend.close()
        self.backend = self.worker = self.episode = self.obs = self.planner = None
        self.fresh = self.waiting = False

    def on_trial_end(self, result=None):
        self.reset()

    def update_obs(self, obs):
        named = ((obs.get("additional_info") or {}).get("worldrua") or {}).get("embodiment")
        if named is not None and str(named) != self.embodiment:
            raise ValueError(f"this policy server drives {self.embodiment}; the observation is of {named}")
        if named is None and self.embodiment != X5_PAIR:
            raise ValueError(f"this policy server drives {self.embodiment}; the observation names no robot")
        self.obs = clean_observation(obs, DIMS, self.body.cameras)
        if self.backend is None:
            self.backend = Backend(self.obs, body=self.body)
        else:
            self.backend.update(self.obs)
        self.fresh = True
        self.waiting = False

    def _run_root(self) -> Path:
        explicit = os.environ.get("WORLDRUA_EPISODE_DIR")
        if explicit:
            path = Path(explicit)
            if path.exists():
                n = 2
                while path.with_name(f"{path.name}_{n}").exists():
                    n += 1
                path = path.with_name(f"{path.name}_{n}")
            return path
        return Path(self.model_cfg.get("run_root") or POLICY_DIR / "runs") / uuid.uuid4().hex

    def get_action(self):
        if self.obs is None or not (self.fresh or self.waiting):
            raise RuntimeError("A fresh update_obs is required before each get_action")
        self.fresh = False
        if self.worker is None:
            cfg = self.model_cfg

            def launch(folder):
                self.planner = PlannerProcess(cfg, folder)
                return self.planner

            brief = robotwin_brief()
            self.episode = Episode(self.backend, self._run_root(), cfg, planner_launcher=launch, brief=brief)
            self.worker = threading.Thread(target=self.episode.run, name="worldrua-episode", daemon=True)
            self.worker.start()
        action = self.backend.next_action(timeout=ACTION_WAIT_S)
        if action is None:
            self.waiting = True
            return [dict(WAIT)]
        self.waiting = False
        return [{k: np.asarray(v) for k, v in action.items()}]

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Use one environment per policy server; launch independent servers for parallel trials")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("Only environment index 0 is supported")
        return [self.get_action()]
