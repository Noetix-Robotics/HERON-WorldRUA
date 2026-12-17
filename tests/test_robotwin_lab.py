"""The RoboTwin episode runner (robotwin/lab.py): its refusals, the cell and its folder, the processes' settings."""

from pathlib import Path

from worldrua.lab import book
from robotwin import lab


def run(tmp_path, *extra):
    argv = ["--root", str(tmp_path / "root"), "--label", "t1", "--task", "stack_blocks_two", "--seed", "0", "--gpu", "3",
            "--codex-script", str(tmp_path / "script.json"), *extra]
    return lab.main(argv)


def test_a_withheld_task_gpu_seven_or_an_ambiguous_planner_are_refused_before_anything_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "running_simulators", lambda: 0)
    assert run(tmp_path, "--task", "handover_block") == lab.EXIT_REFUSED
    assert run(tmp_path, "--gpu", "7") == lab.EXIT_REFUSED
    assert run(tmp_path, "--codex-home", "/nonexistent/home") == lab.EXIT_REFUSED
    monkeypatch.setattr(lab, "running_simulators", lambda: 2)
    assert run(tmp_path) == lab.EXIT_REFUSED
    assert not (tmp_path / "root").exists()


def test_the_cell_names_its_episode_and_its_folder_names_nothing(tmp_path):
    cell = lab.TwinCell("place_empty_cup", 1, 4, "demo_randomized")
    assert cell.key == "robotwin/demo_randomized/place_empty_cup/s1/k4" and cell.line == "place_empty_cup 1 4"
    folder = book.claim(tmp_path, "t1", cell)
    assert book.FOLDER.match(folder) and "cup" not in folder
    assert book.claim(tmp_path, "t1", cell) == folder  # the same cell finds the same folder
    variables = lab.server_variables(cell, tmp_path / "runs" / "t1" / folder, label="t1", folder=folder, role="practice",
                                     codex_home=None, codex_script=str(tmp_path / "s.json"))
    assert variables["WORLDRUA_EPISODE_DIR"].endswith(f"/runs/t1/{folder}/record")
    assert "cup" not in variables["WORLDRUA_EPISODE_DIR"] and "CODEX_HOME" not in variables
    assert variables["WORLDRUA_CODEX_SCRIPT"].endswith("s.json")


def test_the_processes_get_m1s_graphics_libraries_and_no_inherited_worldrua_settings(monkeypatch):
    monkeypatch.setenv("WORLDRUA_CODEX_HOME", "/somewhere/else")
    monkeypatch.setenv("CODEX_HOME", "/somewhere/else")
    env = lab.process_env({"PATH": "/usr/bin", "WORLDRUA_CODEX_HOME": "/x", "CODEX_HOME": "/x", "PYTHONPATH": "/y"},
                          gpu="5", pythonpath=["/tree"])
    assert env["CUDA_VISIBLE_DEVICES"] == "5" and env["PYTHONPATH"] == "/tree" and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "WORLDRUA_CODEX_HOME" not in env and "CODEX_HOME" not in env
    if Path("/mnt/sqh/rsi/nv580gl").is_dir():
        assert env["LD_LIBRARY_PATH"].split(":")[0] == "/mnt/sqh/rsi/nv580gl"


def test_running_simulators_counts_robotwin_drivers_only(tmp_path):
    proc = tmp_path / "proc"
    for pid, argv in ((101, ["python", "-m", lab.DRIVER, "--task", "x"]), (102, ["python", "-m", "robotwin.policy.serve"]),
                      (103, ["python", "-m", lab.DRIVER])):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (proc / "self").mkdir()
    assert lab.running_simulators(proc) == 2
