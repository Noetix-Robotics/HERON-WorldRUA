"""Cell parsing, task sets and the guards (held-out lists, Open tasks, unknown configurations)."""

from pathlib import Path

import pytest

from worldrua.lab import cells as C
from worldrua.lab.cells import Cell, CellError, GuardError, HeldOutGuard


def test_cell_files_parse_strictly(tmp_path):
    text = "# header\n\ndeposit_coin 0 10  # trailing comment\npush_T_random 2 19\n"
    assert C.parse_cells(text) == [Cell("deposit_coin", 0, 10), Cell("push_T_random", 2, 19)]
    for bad in ("deposit_coin 0\n", "deposit_coin 0 10 extra\n", "deposit_coin zero 10\n", "deposit_coin 0 -1\n",
                "deposit-coin 0 10\n"):
        with pytest.raises(CellError):
            C.parse_cells(bad, source="x.txt")
    path = tmp_path / "c.txt"
    C.write_cells(path, [Cell("insert_key", 1, 12), ("deposit_coin", 0, 10)], header="two cells")
    assert C.read_cells(path) == [Cell("insert_key", 1, 12), Cell("deposit_coin", 0, 10)]
    assert Cell("insert_key", 1, 12).key == "robodojo/insert_key/s1/l12"
    assert Cell.of({"task": "insert_key", "seed": "1", "layout": 12}) == Cell("insert_key", 1, 12)
    with pytest.raises(CellError):
        Cell("insert_key", True, 3)


def test_task_sets():
    assert len(C.BOARD_TASKS) == 42 and len(C.CONFIGS) == 54
    assert C.OPEN_TASKS == {"align_blocks", "general_pickup", "stack_blocks_by_language", "solve_equation",
                            "classify_objects_by_language", "pick_from_conveyor_by_image", "store_tools_in_toolbox",
                            "pour_by_language"}
    assert C.base_task("push_T_random") == "push_T" and C.twin("push_T") == "push_T_random"
    assert C.twin("push_T_random") == "push_T" and C.twin("deposit_coin") is None
    assert C.is_open("align_blocks") and not C.is_open("deposit_coin")


def test_dev_cells():
    cells = C.dev_cells("deposit_coin")
    assert len(cells) == 30 and len(set(cells)) == 30
    assert {c.seed for c in cells} == {0, 1, 2} and {c.layout for c in cells} == set(range(10, 20))
    assert all(C.is_dev(c) for c in cells) and not C.is_dev(Cell("deposit_coin", 0, 20))


def _lists(tmp_path):
    files = {}
    for name, lines in {"fresh": ["deposit_coin 0 51", "insert_key 1 2"],
                        "third": ["deposit_coin 0 52", "align_blocks 1 3"],
                        "heldout_1106": ["deposit_coin 0 51", "deposit_coin 0 52", "deposit_coin 0 53",
                                         "insert_key 1 2", "align_blocks 1 3"]}.items():
        files[name] = tmp_path / f"{name}.txt"
        files[name].write_text("\n".join(lines) + "\n")
    return files


def test_heldout_guard_refuses_every_list_outside_confirmation(tmp_path):
    guard = HeldOutGuard(_lists(tmp_path))
    for cell in (Cell("deposit_coin", 0, 51), Cell("deposit_coin", 0, 52), Cell("deposit_coin", 0, 53),
                 Cell("insert_key", 1, 2)):
        with pytest.raises(GuardError, match="held out"):
            guard.check([Cell("deposit_coin", 0, 10), cell], mode="dev")
    guard.check([Cell("deposit_coin", 0, 10), Cell("insert_key", 2, 19)], mode="dev")


def test_confirmation_mode_runs_only_confirmation_cells(tmp_path):
    guard = HeldOutGuard(_lists(tmp_path))
    guard.check([Cell("deposit_coin", 0, 52), Cell("align_blocks", 1, 3)], mode="confirmation")
    for cell in (Cell("deposit_coin", 0, 51), Cell("deposit_coin", 0, 53), Cell("deposit_coin", 0, 10)):
        with pytest.raises(GuardError, match="not a confirmation cell"):
            guard.check([cell], mode="confirmation")
    with pytest.raises(GuardError, match="unknown mode"):
        guard.check([Cell("deposit_coin", 0, 10)], mode="confirm")


def test_guard_without_its_lists_refuses_to_exist(tmp_path):
    files = _lists(tmp_path)
    files["third"] = tmp_path / "missing.txt"
    with pytest.raises(GuardError, match="unreadable"):
        HeldOutGuard(files)
    (tmp_path / "empty.txt").write_text("# nothing\n")
    files["third"] = tmp_path / "empty.txt"
    with pytest.raises(GuardError, match="empty"):
        HeldOutGuard(files)


def test_open_tasks_only_in_evaluation(tmp_path):
    guard = HeldOutGuard(_lists(tmp_path))
    with pytest.raises(GuardError, match="Open task"):
        C.guard([Cell("align_blocks", 0, 10)], role="practice", heldout=guard)
    with pytest.raises(GuardError, match="Open task"):
        C.guard([Cell("pour_by_language", 0, 10)], role="practice", heldout=guard)
    assert C.guard([Cell("align_blocks", 0, 10)], role="evaluation", heldout=guard)
    with pytest.raises(GuardError, match="unknown RoboDojo configuration"):
        C.guard([Cell("deposit_coins", 0, 10)], role="evaluation", heldout=guard)


REAL = [Path(p) for p in C.HELDOUT_FILES.values()]


@pytest.mark.skipif(not all(p.is_file() for p in REAL), reason="the held-out lists are not on this machine")
def test_real_heldout_lists():
    guard = HeldOutGuard()
    assert {name: len(cells) for name, cells in guard.lists.items()} == {"fresh": 158, "third": 157,
                                                                         "heldout_1106": 648}
    every_dev = [cell for task in C.CONFIGS for cell in C.dev_cells(task)]
    guard.check(every_dev, mode="dev")  # no development cell is held out
    for name, cells in guard.lists.items():
        sample = sorted(cells)[:3]
        with pytest.raises(GuardError):
            guard.check(sample, mode="dev")
    guard.check(sorted(guard.lists["third"]), mode="confirmation")
    with pytest.raises(GuardError):
        guard.check(sorted(guard.lists["fresh"])[:1], mode="confirmation")
