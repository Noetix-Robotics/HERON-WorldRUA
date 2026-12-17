"""Where things are, for the tests that read the tree's own files.

The same tests run in two layouts: the WorldRUA repository (the RoboDojo policy shell in ``robodojo/policy``, the
other platforms' shells beside it) and the XPolicyLab submission (``policy/WorldRUA``: the shell's files and the
package ``worldrua`` side by side, nothing of the other platforms).
"""
from __future__ import annotations

import os
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
#: The name the tests use for the RoboDojo policy shell's folder, whatever the layout.
SHELL_PREFIX = "robodojo/policy"
IN_REPOSITORY = (TREE / SHELL_PREFIX / "model.py").is_file()
SHELL = TREE / SHELL_PREFIX if IN_REPOSITORY else TREE
#: What install.sh and the episodes leave behind, and Python's caches: not part of the tree.
LEFT_OUT = {"__pycache__", "runtime", "runs", ".pytest_cache", ".git"}
#: In the XPolicyLab layout the shell's folder is the tree itself; these folders in it are not the shell.
NOT_THE_SHELL = {"worldrua", "tests", "docs", "third_party"}


def path_of(name: str) -> Path:
    """The file a repository-relative name stands for in this layout."""
    if not IN_REPOSITORY and (name == SHELL_PREFIX or name.startswith(SHELL_PREFIX + "/")):
        return TREE / name[len(SHELL_PREFIX):].lstrip("/")
    return TREE / name


def files(prefix: str) -> list[str]:
    """Every file under a folder (or the one file), by repository-relative name: what is on disk, tracked or not,
    so that a file added but not yet committed is seen too. Nothing when this layout does not have the folder."""
    base = path_of(prefix)
    if base.is_file():
        return [prefix]
    if not base.is_dir():
        return []
    found = []
    for folder, folders, names in os.walk(base):
        at_top = Path(folder) == base
        skip = LEFT_OUT | (NOT_THE_SHELL if at_top and prefix == SHELL_PREFIX and not IN_REPOSITORY else set())
        folders[:] = sorted(d for d in folders if d not in skip)
        for name in sorted(names):
            if name.endswith((".pyc", ".pyo")):
                continue
            relative = (Path(folder) / name).relative_to(base).as_posix()
            found.append(f"{prefix}/{relative}")
    return found
