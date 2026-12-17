"""The RoboVoLo batch runner (robovolo/batch.py): its cell list, the slots, skipping done cells, its commands."""

import argparse

from worldrua.lab import book
from robovolo import batch
from robovolo.lab import VoloCell


def test_cells_come_from_tasks_or_a_file_in_order_without_repeats(tmp_path):
    cells = tmp_path / "cells.txt"
    cells.write_text("SwapBowlFruitsTask 2  # a comment\nReverseBlockTowerTask\n\nSwapBowlFruitsTask 2\n")
    assert batch.read_cells(["BananaInBowlTask"], str(cells), [0, 1]) == [
        ("SwapBowlFruitsTask", 2), ("ReverseBlockTowerTask", 0), ("ReverseBlockTowerTask", 1),
        ("BananaInBowlTask", 0), ("BananaInBowlTask", 1)]


def test_slots_interleave_the_gpus():
    assert batch.slots(["0", "1"], 3) == ["0", "1", "0", "1", "0", "1"]


def test_a_cell_with_an_outcome_is_done(tmp_path):
    assert not batch.done(tmp_path, "b1", "BananaInBowlTask", 0)
    folder = book.claim(tmp_path, "b1", VoloCell("BananaInBowlTask", 0, "benchmark"))
    record = book.runs_dir(tmp_path, "b1") / folder / "record"
    record.mkdir(parents=True)
    assert not batch.done(tmp_path, "b1", "BananaInBowlTask", 0)
    (record / "outcome.json").write_text("{}")
    assert batch.done(tmp_path, "b1", "BananaInBowlTask", 0) and not batch.done(tmp_path, "b1", "BananaInBowlTask", 1)


def test_the_lab_command_carries_the_cap_the_account_and_the_mode():
    args = argparse.Namespace(root="/r", label="b1", mode="evaluation", role="evaluation", codex_home="/h/b",
                              codex_script=None, video=True, env=["WORLDRUA_MAX_PLANS=40"])
    command = batch.lab_command(args, "SwapBowlFruitsTask", 2, "1", 6)
    assert command[1:3] == ["-m", "robovolo.lab"] and "--max-simulators" in command and command[command.index("--max-simulators") + 1] == "6"
    assert command[command.index("--codex-home") + 1] == "/h/b" and "--video" in command
    assert command[command.index("--gpu") + 1] == "1" and command[command.index("--mode") + 1] == "evaluation"
    assert command[-2:] == ["--env", "WORLDRUA_MAX_PLANS=40"]
    assert batch.main(["--root", "/r", "--label", "b1", "--gpus", "0", "--tasks", "X"]) == 4  # neither home nor script
