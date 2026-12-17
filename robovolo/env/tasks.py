"""RoboVoLo's task list and the guard every run passes (environment and experiment side only).

The 126 tasks are read from the RoboVoLo task pack's ``tasks.json`` at run time (never copied into this tree, never
given to the agent: the policy side does not import this module, and the agent's workspace cannot read the pack).
A task is named by its RoboLab task class (``tasks.json``'s ``description``, e.g. ``SwapBowlFruitsTask``), the name
RoboLab registers its environment under.

Two suites:

* ``robovolo``: the benchmark (RoboLab ``robolab/tasks/robovolo``, installed from the pack), 4 suites / 15 categories;
* ``benchmark``: RoboLab's own 120 tasks (``robolab/tasks/benchmark``): the same robot, cameras and table, used for
  bring-up and development so that no RoboVoLo task is ever developed on.

The guard: a development run (``--mode dev``) builds only ``benchmark`` tasks; ``robovolo`` tasks are built only in
an evaluation run (``--mode evaluation``), or by the scripted stand-in (no model calls) to check the platform.
The official episode length is the task class's ``episode_length_s`` (RoboLab reads it from the class; tasks.json
disagrees for 44 tasks), so the driver takes the step limit from the environment, not from this file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROBOVOLO_ROOT = Path("/mnt/sqh/workspace/RPent/data/RoboVoLo")
ROBOLAB_ROOT = Path("/mnt/sqh/workspace/RPent/data/RoboLab")
SUITES = ("robovolo", "benchmark")
MODES = ("dev", "evaluation")
NAME = re.compile(r"^[A-Z][A-Za-z0-9]*Task$")


class Refused(ValueError):
    """A task the guard refuses in this mode."""


def robovolo_tasks(root: Path = ROBOVOLO_ROOT) -> list[dict]:
    """tasks.json's entries (id, task class, category, ...), in its order."""
    data = json.loads((Path(root) / "tasks.json").read_text())
    if not isinstance(data, list):
        raise ValueError("tasks.json: expected a list of tasks")
    return data


def robovolo_names(root: Path = ROBOVOLO_ROOT) -> list[str]:
    return [str(t["description"]) for t in robovolo_tasks(root)]


def benchmark_names(root: Path = ROBOLAB_ROOT) -> list[str]:
    """RoboLab's own benchmark tasks: the task classes defined in ``robolab/tasks/benchmark/*.py``."""
    names = []
    for path in sorted((Path(root) / "robolab" / "tasks" / "benchmark").glob("*.py")):
        names += re.findall(r"^class\s+([A-Z][A-Za-z0-9]*Task)\s*\(", path.read_text(errors="replace"), re.M)
    return names


def suite_of(task: str, robovolo: list[str] | None = None, benchmark: list[str] | None = None) -> str:
    if not NAME.match(str(task)):
        raise Refused(f"{task!r} is not a RoboLab task class name")
    if task in (robovolo if robovolo is not None else robovolo_names()):
        return "robovolo"
    if task in (benchmark if benchmark is not None else benchmark_names()):
        return "benchmark"
    raise Refused(f"{task!r} is in neither RoboVoLo's 126 tasks nor RoboLab's benchmark")


def guard(task: str, mode: str = "dev", *, scripted: bool = False, robovolo: list[str] | None = None,
          benchmark: list[str] | None = None) -> str:
    """The task's suite, or Refused: a RoboVoLo task with the model only in an evaluation run."""
    if mode not in MODES:
        raise Refused(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
    suite = suite_of(task, robovolo, benchmark)
    if suite == "robovolo" and mode != "evaluation" and not scripted:
        raise Refused(f"{task} is a RoboVoLo benchmark task: only an evaluation run (or the scripted stand-in) builds it")
    return suite
