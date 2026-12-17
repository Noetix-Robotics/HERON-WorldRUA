"""The task text of a RoboTwin 2.0 episode: the instruction is the whole task statement.

RoboTwin 2.0's evaluator sends no task description with the observation, and none is written for its tasks here: no text
about any task is stored in this repository, on any platform (worldrua/base/task_text.py). So the text names only
what holds for every RoboTwin 2.0 task.
"""

from __future__ import annotations

SOURCE = "robotwin: the instruction only"


def brief() -> dict:
    """``{'source', 'text', 'sha256', 'characters'}`` in the shape worldrua.base.task_text gives."""
    text = ("No task description is given on this platform (RoboTwin 2.0); the instruction is the whole statement of the "
            "task. The benchmark judges success during the motion and ends the episode at the first success; there is "
            "no partial score.")
    return {"source": SOURCE, "text": text, "sha256": None, "characters": 0}
