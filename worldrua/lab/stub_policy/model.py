# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/model.py.
# Changes: only the skeleton of the shell is kept (arx_x5 / joint, one environment per server, update_obs before
# get_action, the hold-still answer of Q0-Preview's debug branch); every get_action answers `chunk` copies of the
# observed joint state; a minimal episode record is written; no backend, no planner.
"""The stub policy: both arms and grippers hold still; a minimal record in the base's layout.

Every ``get_action`` answers ``chunk`` copies of the observed joint state, so the episode runs to
RoboDojo's step limit. The record (DESIGN section 6, the keys of worldrua/base/records.py) goes to
``WORLDRUA_EPISODE_DIR`` (a sibling ``<dir>_2``, ``_3`` when it exists already: a client restart):
``episode.json`` (written at the first get_action, as the base does: the client calls reset twice per episode;
``status`` final at the trial's end) and ``rounds/000/round.json``, with no planning cost. It exists to check the lab's chain (installer, runner, dispatcher, outcome, reports) without a
planner.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from XPolicyLab.model_template import ModelTemplate

KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _episode_dir():
    folder = os.environ.get("WORLDRUA_EPISODE_DIR")
    if not folder:
        return None
    path = Path(folder)
    n = 2
    while path.exists():
        path = Path(f"{folder}_{n}")
        n += 1
    return path


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1, default=str) + "\n")
    temporary.replace(path)


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        self.cfg = dict(model_cfg)
        if self.cfg.get("env_cfg_type") != "arx_x5" or self.cfg.get("action_type") != "joint":
            raise ValueError("WorldRUA_stub supports arx_x5 / joint")
        self.chunk = max(1, int(self.cfg.get("chunk") or 25))
        self.folder = None
        self.state = None
        self.episode = None
        self.instruction = None
        self.sent = 0

    def _save(self):
        if self.folder is not None and self.episode is not None:
            _write(self.folder / "episode.json", self.episode)

    def _finish(self, end):
        if self.episode is not None and self.episode.get("status") != "final":
            self.episode.update(ended=_now(), ended_unix=time.time(), end=end, end_reason=end, status="final",
                                control_steps=self.sent,
                                wall_seconds=round(time.time() - self.episode["started_unix"], 1))
            self._save()

    def reset(self):
        self._finish("reset")
        self.state, self.sent, self.episode, self.folder, self.instruction = None, 0, None, None, None

    def _begin(self):
        cell = (os.environ.get("WORLDRUA_CELL") or "").split()
        self.folder = _episode_dir()
        self.episode = {
            "schema": "worldrua.episode/stub",
            "task": self.cfg.get("task_name"),
            "instruction": self.instruction,
            "cell": dict(zip(("task", "seed", "layout"), [cell[0], int(cell[1]), int(cell[2])])) if len(cell) == 3 else None,
            "commit": os.environ.get("WORLDRUA_COMMIT"),
            "store_version": None,
            "episode_id": os.environ.get("WORLDRUA_EPISODE_ID"),
            "started": _now(),
            "started_unix": time.time(),
            "ended": None,
            "ended_unix": None,
            "status": "running",
            "planning_rounds": 0,
            "tokens": {"input": 0, "cached": 0, "output": 0, "reasoning": 0},
            "control_steps": 0,
            "end": None,
            "end_reason": None,
            "wall_seconds": 0.0,
        }
        self._save()

    def update_obs(self, obs):
        state = obs["state"]
        self.state = {key: np.asarray(state[key], dtype=np.float32).reshape(-1).copy() for key in KEYS}
        if self.instruction is None:
            self.instruction = obs.get("instruction", obs.get("instructions"))

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("one environment per policy server")
        self.update_obs(obs_list[0])

    def get_action(self):
        if self.state is None:
            raise RuntimeError("update_obs is required before get_action")
        if self.episode is None:
            self._begin()
            if self.folder is not None:
                _write(self.folder / "rounds" / "000" / "round.json",
                       {"observation": 0, "units_shown": [], "submitted": [], "note": "stub: both arms hold still"})
        self.sent += self.chunk
        return [{key: value.copy() for key, value in self.state.items()} for _ in range(self.chunk)]

    def get_action_batch(self, env_idx_list=None):
        return [self.get_action()]

    def on_trial_end(self, result=None):
        self._finish("budget")
