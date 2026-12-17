"""Task brief for LIBERO-Pro: only the episode instruction, zero task-specific hints."""
from __future__ import annotations

SOURCE = "libero_pro: the instruction only"


def brief() -> dict:
    text = (
        "No extra task description is given on this platform (LIBERO-Pro); the instruction is the whole statement "
        "of the task. Success is checked continuously by the simulator from physical state (no partial score; the "
        "episode ends at the first success or at the step limit). Always compute 3D coordinates from the calibrated "
        "camera matrices in the current observation rather than assuming canonical viewpoints or initial poses."
    )
    return {"source": SOURCE, "text": text, "sha256": None, "characters": 0}
