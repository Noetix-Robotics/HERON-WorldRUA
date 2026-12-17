"""The cell book: which cell each run folder holds.

A cell's folder is ``R/runs/<label>/ep-<12 hex>``, a random id, so that the paths an episode's processes
are given (the record directory, the experience spec) name no task, seed or layout. Which cell a folder
holds is written outside ``runs/``, one file per folder::

    R/book/<label>/<folder>.json  {"folder", "label", "cell", "task", "seed", "layout", "booked", ...}

The dispatcher claims a cell's folder before it launches the runner, and the runner's claim finds the same
entry. Claims take a lock on the label's book, so two processes never book one cell twice.
After RPent's cell book (rpent/lab/cellbook.py), with the folder prefix ``ep-``.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from worldrua.lab.cells import Cell

PREFIX = "ep-"
FOLDER = re.compile(rf"^{re.escape(PREFIX)}[0-9a-f]{{12}}$")
LABEL = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def check_label(label: str) -> str:
    if not LABEL.match(label or ""):
        raise ValueError(f"bad label {label!r}: lower-case letters, digits and _, starting with a letter")
    return label


def book_dir(root: Path | str, label: str) -> Path:
    return Path(root) / "book" / check_label(label)


def runs_dir(root: Path | str, label: str) -> Path:
    return Path(root) / "runs" / check_label(label)


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (temporary file and rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@contextmanager
def _locked(root: Path | str, label: str) -> Iterator[None]:
    folder = book_dir(root, label)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read(root: Path | str, label: str, folder: str) -> dict[str, Any] | None:
    data = read_json(book_dir(root, label) / f"{folder}.json")
    return data if isinstance(data, dict) else None


def entries(root: Path | str, label: str) -> list[dict[str, Any]]:
    folder = book_dir(root, label)
    found = []
    for path in sorted(folder.glob(f"{PREFIX}*.json")) if folder.is_dir() else []:
        data = read_json(path)
        if isinstance(data, dict):
            found.append(data)
    return found


def find(root: Path | str, label: str, cell: Cell) -> str | None:
    for entry in entries(root, label):
        if entry.get("cell") == cell.key and entry.get("folder"):
            return str(entry["folder"])
    return None


def update(root: Path | str, label: str, folder: str, **fields: Any) -> dict[str, Any]:
    if not FOLDER.match(folder):
        raise ValueError(f"bad folder name {folder!r}")
    entry = read(root, label, folder) or {"folder": folder, "label": label}
    entry.update(fields)
    write_json(book_dir(root, label) / f"{folder}.json", entry)
    return entry


def claim(root: Path | str, label: str, cell: Cell, **fields: Any) -> str:
    """The cell's folder: the one the book holds, else a new random one, booked at once."""
    with _locked(root, label):
        existing = find(root, label, cell)
        if existing is not None:
            return existing
        while True:
            folder = PREFIX + secrets.token_hex(6)
            if read(root, label, folder) is None and not (runs_dir(root, label) / folder).exists():
                break
        update(root, label, folder, cell=cell.key, task=cell.task, seed=cell.seed, layout=cell.layout,
               booked=time.strftime("%Y-%m-%dT%H:%M:%S"), **fields)
        return folder
