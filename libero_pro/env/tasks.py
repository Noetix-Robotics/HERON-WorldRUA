"""LIBERO-Pro suites, task indices, seed ranges, and step-limit defaults (environment side only)."""
from __future__ import annotations

#: The 8 core LIBERO-Pro evaluation suites reported on the official LIBERO-Pro leaderboard
#: (8 suites x 10 tasks [0..9] x 10 seeds [0..9] = 800 episodes).
CORE_8_SUITES = (
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_object_task",
    "libero_object_swap",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_10_task",
    "libero_10_swap",
)

#: Additional LIBERO-Pro semantic (lan) and object perturbation suites (8 suites x 10 tasks).
EXTENDED_PRO_SUITES = (
    "libero_spatial_lan",
    "libero_spatial_object",
    "libero_object_lan",
    "libero_object_object",
    "libero_goal_lan",
    "libero_goal_object",
    "libero_10_lan",
    "libero_10_object",
)

#: Standard unperturbed LIBERO suites (usable for dev checks without touching LIBERO-Pro perturbation cells).
STANDARD_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
)

ALL_PRO_SUITES = CORE_8_SUITES + EXTENDED_PRO_SUITES
ALL_SUITES = STANDARD_SUITES + ALL_PRO_SUITES
MODES = ("dev", "evaluation")


class Refused(RuntimeError):
    """Refused suite/task/mode combination before simulator launch."""


def task_count(suite: str) -> int:
    name = (suite or "").strip().lower()
    if name not in ALL_SUITES:
        raise Refused(f"unknown LIBERO/LIBERO-Pro suite {suite!r}")
    return 90 if name == "libero_90" else 10


def default_step_limit(suite: str) -> int:
    """Default 20 Hz control-step horizon (600 = 30 s for single-stage suites, 1000 = 50 s for long-horizon libero_10*)."""
    name = (suite or "").strip().lower()
    if name.startswith("libero_10"):
        return 1000
    return 600


def guard(suite: str, task_id: int, seed: int, mode: str = "dev", *, scripted: bool = False) -> str:
    """Validate (suite, task_id, seed, mode); LIBERO-Pro perturbation suites require evaluation mode unless scripted."""
    if mode not in MODES:
        raise Refused(f"unknown mode {mode!r} (expected one of {MODES})")
    name = (suite or "").strip().lower()
    n_tasks = task_count(name)
    if not 0 <= int(task_id) < n_tasks:
        raise Refused(f"task_id {task_id} outside [0, {n_tasks - 1}] for suite {name}")
    if int(seed) < 0:
        raise Refused(f"seed must be non-negative, got {seed}")
    if name in ALL_PRO_SUITES and mode != "evaluation" and not scripted:
        raise Refused(
            f"{name} is an official LIBERO-Pro perturbation suite: pass --mode evaluation (or --codex-script for "
            "zero-token smoke checks); use standard suites (e.g. libero_spatial) for dev runs"
        )
    return name
