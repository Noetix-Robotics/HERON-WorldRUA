"""The task text of a RoboVoLo episode: the instruction is the whole task statement.

RoboVoLo's evaluator sends no task description with the observation, and none is written for its tasks here: no text
about any task is stored in this repository, on any platform (worldrua/base/task_text.py). So the text names only
what holds for every RoboVoLo task.
"""

from __future__ import annotations

SOURCE = "robovolo: the instruction only"


def brief() -> dict:
    """``{'source', 'text', 'sha256', 'characters'}`` in the shape worldrua.base.task_text gives."""
    text = ("No task description is given on this platform (RoboVoLo); the instruction is the whole statement of the "
            "task. The benchmark judges success at every control step and ends the episode at the first success; a "
            "placed object usually has to be released (the gripper open and away from it) to count.")
    return {"source": SOURCE, "text": text, "sha256": None, "characters": 0}
