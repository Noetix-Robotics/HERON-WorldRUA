"""Cells, task sets and the guards every lab tool applies before it starts an episode.

A cell is one official RoboDojo episode: a task configuration (a board task or its ``_random`` twin), an
evaluation seed (the layout set: 0, 1 or 2) and a layout id within that seed. Cell files hold one
``task seed layout`` line per cell; ``#`` starts a comment.

Development cells are seeds 0-2 x layouts 10-19 of each configuration (30 per configuration). Three files
list held-out cells that no development, practice or evaluation run may touch:

* ``/root/ext/lb_runs/fresh_heldout_cells.txt`` (the second held-out layout, used by the leaderboard runs),
* ``/root/ext/lb_runs/third_heldout_cells.txt`` (the third: WorldRUA's confirmation cells, DESIGN section 7),
* ``/mnt/sqh/workspace/RPent-RSI/cvpr/analysis/heldout_cells_1106.txt`` (all four held-out layouts).

:class:`HeldOutGuard` refuses every cell of those files, except in confirmation mode, where every cell must
be a confirmation cell (the third file) and nothing else runs. :func:`check_role` refuses the eight Open
tasks outside the evaluation phase (DESIGN section 7: they take part in no development and no practice).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

#: The capability dimensions of RoboDojo's board and their tasks (scripts/internal/summarize_result.py).
DIMENSIONS: dict[str, tuple[str, ...]] = {
    "Generalization": (
        "stack_bowls", "push_T", "pack_objects_into_box", "fold_clothes", "hang_mugs", "sweep_blocks",
        "pour_liquid_into_cup", "make_toast", "arrange_largest_number", "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones", "stack_blocks",
    ),
    "Precision": (
        "fasten_screws", "plug_in_charger", "insert_tubes", "pour_balls_into_vase", "play_Xylophone",
        "deposit_coin", "insert_key", "build_tower",
    ),
    "Long-Horizon": (
        "put_bottles_into_dustbin", "fill_pen_holder", "classify_objects", "play_tic_tac_toe",
        "fill_egg_holder", "organize_table", "make_kong", "play_stacking_toy",
    ),
    "Memory": (
        "cover_blocks", "match_and_pick_from_conveyor", "swap_blocks", "swap_T", "press_by_number",
        "imitate_sorting_sequence",
    ),
    "Open": (
        "align_blocks", "general_pickup", "stack_blocks_by_language", "solve_equation",
        "classify_objects_by_language", "pick_from_conveyor_by_image", "store_tools_in_toolbox",
        "pour_by_language",
    ),
}
#: The eight Open tasks (DESIGN section 7): final evaluation only.
OPEN_TASKS: frozenset[str] = frozenset(DIMENSIONS["Open"])
GENERALIZATION: frozenset[str] = frozenset(DIMENSIONS["Generalization"])
BOARD_TASKS: tuple[str, ...] = tuple(task for tasks in DIMENSIONS.values() for task in tasks)
DIMENSION_OF: dict[str, str] = {task: dim for dim, tasks in DIMENSIONS.items() for task in tasks}
#: Every configuration RoboDojo evaluates: the 42 board tasks and the 12 ``_random`` twins.
CONFIGS: tuple[str, ...] = BOARD_TASKS + tuple(f"{task}_random" for task in DIMENSIONS["Generalization"])

DEV_SEEDS: tuple[int, ...] = (0, 1, 2)
DEV_LAYOUTS: tuple[int, ...] = tuple(range(10, 20))

HELDOUT_FILES: dict[str, str] = {
    "fresh": "/root/ext/lb_runs/fresh_heldout_cells.txt",
    "third": "/root/ext/lb_runs/third_heldout_cells.txt",
    "heldout_1106": "/mnt/sqh/workspace/RPent-RSI/cvpr/analysis/heldout_cells_1106.txt",
}
#: The list confirmation runs draw from (DESIGN section 7: the third held-out layout).
CONFIRMATION_LIST = "third"

MODES = ("dev", "confirmation")
ROLES = ("practice", "evaluation")

_TASK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class CellError(ValueError):
    """A malformed cell or cell file."""


class GuardError(RuntimeError):
    """A cell a guard refuses; the message lists every refused cell."""


@dataclass(frozen=True, order=True)
class Cell:
    task: str
    seed: int
    layout: int

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not _TASK.match(self.task):
            raise CellError(f"bad task name {self.task!r}")
        for name in ("seed", "layout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CellError(f"bad {name} {value!r} for {self.task}")

    @property
    def key(self) -> str:
        """``robodojo/<task>/s<seed>/l<layout>``: the cell as reports name it."""
        return f"robodojo/{self.task}/s{self.seed}/l{self.layout}"

    @property
    def line(self) -> str:
        return f"{self.task} {self.seed} {self.layout}"

    @property
    def base(self) -> str:
        return base_task(self.task)

    def as_dict(self) -> dict[str, object]:
        return {"task": self.task, "seed": self.seed, "layout": self.layout}

    @classmethod
    def of(cls, value: object) -> "Cell":
        """A cell from a Cell, a ``(task, seed, layout)`` sequence, a mapping or a ``task seed layout`` line."""
        if isinstance(value, Cell):
            return value
        if isinstance(value, str):
            parts = value.split()
            if len(parts) != 3:
                raise CellError(f"expected 'task seed layout', got {value!r}")
            value = parts
        if isinstance(value, Mapping):
            return cls(str(value["task"]), _int(value["seed"]), _int(value["layout"]))
        if isinstance(value, Sequence) and len(value) == 3:
            return cls(str(value[0]), _int(value[1]), _int(value[2]))
        raise CellError(f"not a cell: {value!r}")


def _int(value: object) -> int:
    if isinstance(value, bool):
        raise CellError(f"not an integer: {value!r}")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not re.fullmatch(r"\d+", text):
        raise CellError(f"not a non-negative integer: {value!r}")
    return int(text)


def base_task(config: str) -> str:
    """The board task of a configuration: ``push_T_random`` -> ``push_T``."""
    return config[: -len("_random")] if config.endswith("_random") else config


def is_open(config: str) -> bool:
    return base_task(config) in OPEN_TASKS


def twin(config: str) -> str | None:
    """The other configuration of a Generalization task (``push_T`` <-> ``push_T_random``), else ``None``."""
    base = base_task(config)
    if base not in GENERALIZATION:
        return None
    return base if config.endswith("_random") else f"{base}_random"


def check_known(cells: Iterable[Cell]) -> None:
    """Refuse a configuration RoboDojo does not have (a typo would otherwise run nothing or the wrong task)."""
    unknown = sorted({cell.task for cell in cells if cell.task not in CONFIGS})
    if unknown:
        raise GuardError(f"unknown RoboDojo configuration(s): {', '.join(unknown)}")


def parse_cells(text: str, *, source: str = "<cells>") -> list[Cell]:
    """Every cell of a cell file, in order. A line that is neither blank, a comment nor a cell is an error."""
    cells = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            cells.append(Cell.of(line))
        except CellError as error:
            raise CellError(f"{source}:{number}: {error}") from None
    return cells


def read_cells(path: str | os.PathLike[str]) -> list[Cell]:
    path = Path(path)
    return parse_cells(path.read_text(encoding="utf-8"), source=str(path))


def write_cells(path: str | os.PathLike[str], cells: Iterable[Cell], header: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {line}" for line in header.splitlines() if line.strip()]
    lines += [Cell.of(cell).line for cell in cells]
    temporary = path.with_name(f".{path.name}.tmp{os.getpid()}")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def dev_cells(task: str, seeds: Sequence[int] = DEV_SEEDS, layouts: Sequence[int] = DEV_LAYOUTS) -> list[Cell]:
    """The development cells of one configuration (seeds 0-2 x layouts 10-19 by default)."""
    return [Cell(task, int(seed), int(layout)) for seed in seeds for layout in layouts]


def is_dev(cell: Cell) -> bool:
    return cell.seed in DEV_SEEDS and cell.layout in DEV_LAYOUTS


class HeldOutGuard:
    """The held-out cell lists, read once; :meth:`check` refuses what a mode may not run.

    A list that cannot be read makes the guard refuse to exist: a guard without its list would let every
    cell through.
    """

    def __init__(self, files: Mapping[str, str | os.PathLike[str]] | None = None,
                 confirmation: str = CONFIRMATION_LIST) -> None:
        files = dict(HELDOUT_FILES if files is None else files)
        if confirmation not in files:
            raise GuardError(f"the confirmation list {confirmation!r} is not among the held-out files")
        self.files = {name: Path(path) for name, path in files.items()}
        self.confirmation = confirmation
        self.lists: dict[str, frozenset[Cell]] = {}
        for name, path in self.files.items():
            try:
                self.lists[name] = frozenset(read_cells(path))
            except OSError as error:
                raise GuardError(f"held-out list {name} unreadable ({path}): {error}") from None
            if not self.lists[name]:
                raise GuardError(f"held-out list {name} ({path}) is empty")

    def lists_of(self, cell: Cell) -> list[str]:
        """The names of the held-out lists that hold ``cell``."""
        return [name for name, cells in self.lists.items() if cell in cells]

    def is_heldout(self, cell: Cell) -> bool:
        return any(cell in cells for cells in self.lists.values())

    def violations(self, cells: Iterable[Cell], mode: str = "dev") -> list[str]:
        if mode not in MODES:
            raise GuardError(f"unknown mode {mode!r} (one of {', '.join(MODES)})")
        found = []
        for cell in cells:
            cell = Cell.of(cell)
            if mode == "confirmation":
                if cell not in self.lists[self.confirmation]:
                    found.append(f"{cell.line}: not a confirmation cell ({self.files[self.confirmation]})")
            else:
                names = self.lists_of(cell)
                if names:
                    found.append(f"{cell.line}: held out ({', '.join(names)})")
        return found

    def check(self, cells: Iterable[Cell], mode: str = "dev") -> None:
        """Raise :class:`GuardError` unless ``mode`` may run every cell.

        ``dev``: no cell of any held-out list. ``confirmation`` (only when explicitly asked for): every cell
        is in the confirmation list.
        """
        found = self.violations(cells, mode)
        if found:
            shown = "; ".join(found[:12]) + (f"; ... ({len(found)} cells)" if len(found) > 12 else "")
            raise GuardError(f"refused in {mode} mode: {shown}")


def check_role(cells: Iterable[Cell], role: str) -> None:
    """Refuse the Open tasks outside the evaluation phase (DESIGN section 7)."""
    if role not in ROLES:
        raise GuardError(f"unknown role {role!r} (one of {', '.join(ROLES)})")
    if role == "evaluation":
        return
    opened = sorted({cell.task for cell in cells if is_open(cell.task)})
    if opened:
        raise GuardError(f"Open task(s) outside the evaluation phase ({role}): {', '.join(opened)}")


def guard(cells: Iterable[Cell], *, mode: str = "dev", role: str = "practice",
          heldout: HeldOutGuard | None = None) -> list[Cell]:
    """Every check at once (known configuration, held-out lists, Open tasks); the cells when all pass."""
    cells = [Cell.of(cell) for cell in cells]
    check_known(cells)
    check_role(cells, role)
    (heldout or HeldOutGuard()).check(cells, mode)
    return cells
