"""Task brief for RoboCasa 365: only the episode instruction, zero task-specific hints."""
from __future__ import annotations

SOURCE = "robocasa: the instruction only"


def brief() -> dict:
    text = (
        "No extra task description is given on this platform (RoboCasa 365); the instruction sentence defines the "
        "task in a household kitchen scene (counters, sinks, cabinets, drawers, appliances). Counter and fixture "
        "heights vary across scenes; measure 3D surfaces and articulated handles from the calibrated multi-view RGB "
        "observations rather than assuming a fixed table z."
    )
    return {"source": SOURCE, "text": text, "sha256": None, "characters": 0}
