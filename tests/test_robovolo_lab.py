"""The RoboVoLo episode runner (robovolo/lab.py): its refusals, the cell and its folder, the processes' settings."""

from pathlib import Path

from worldrua.lab import book
from robovolo import lab


def run(tmp_path, *extra):
    argv = ["--root", str(tmp_path / "root"), "--label", "t1", "--task", "BananaInBowlTask", "--gpu", "0",
            "--codex-script", str(tmp_path / "script.json"), *extra]
    return lab.main(argv)


def test_a_robovolo_task_with_the_model_a_gpu_not_ours_or_an_ambiguous_planner_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "running_simulators", lambda: 0)
    assert lab.ALLOWED_GPUS == tuple("01234567")  # any GPU of the machine; --allowed-gpus narrows it
    assert run(tmp_path, "--gpu", "8") == lab.EXIT_REFUSED
    assert run(tmp_path, "--gpu", "3", "--allowed-gpus", "0,1") == lab.EXIT_REFUSED
    assert run(tmp_path, "--codex-home", "/nonexistent/home") == lab.EXIT_REFUSED
    argv = ["--root", str(tmp_path / "root"), "--label", "t1", "--task", "SwapBowlFruitsTask", "--gpu", "0",
            "--codex-home", "/nonexistent/home"]
    assert lab.main(argv) == lab.EXIT_REFUSED  # a RoboVoLo task with the model outside an evaluation
    monkeypatch.setattr(lab, "running_simulators", lambda: 2)
    assert run(tmp_path) == lab.EXIT_REFUSED  # the cap: 2 RoboLab simulators by default
    monkeypatch.setattr(lab, "running_simulators", lambda: 5)
    assert run(tmp_path, "--max-simulators", "5") == lab.EXIT_REFUSED
    assert not (tmp_path / "root").exists()


def test_the_cell_names_its_episode_and_its_folder_names_nothing(tmp_path):
    cell = lab.VoloCell("SwapBowlFruitsTask", 2)
    assert cell.key == "robovolo/robovolo/SwapBowlFruitsTask/k2" and cell.line == "SwapBowlFruitsTask 0 2"
    folder = book.claim(tmp_path, "t1", cell)
    assert book.FOLDER.match(folder) and "Swap" not in folder
    assert book.claim(tmp_path, "t1", cell) == folder
    variables = lab.server_variables(cell, tmp_path / "runs" / "t1" / folder, label="t1", folder=folder, role="practice",
                                     codex_home=None, codex_script=str(tmp_path / "s.json"))
    assert variables["WORLDRUA_EPISODE_DIR"].endswith(f"/runs/t1/{folder}/record")
    assert "Swap" not in variables["WORLDRUA_EPISODE_DIR"] and "CODEX_HOME" not in variables
    assert variables["WORLDRUA_JOINT_SPEED_RAD_S"] == lab.JOINT_SPEED_RAD_S == "2.0"


def test_the_processes_get_m1s_graphics_libraries_and_no_inherited_worldrua_settings():
    env = lab.process_env({"PATH": "/usr/bin", "WORLDRUA_CODEX_HOME": "/x", "CODEX_HOME": "/x", "PYTHONPATH": "/y"},
                          gpu="1", pythonpath=["/tree"])
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["PYTHONPATH"] == "/tree" and env["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert "WORLDRUA_CODEX_HOME" not in env and "CODEX_HOME" not in env
    if Path("/mnt/sqh/rsi/nv580gl").is_dir():
        assert env["LD_LIBRARY_PATH"].split(":")[0] == "/mnt/sqh/rsi/nv580gl"


def test_running_simulators_counts_robovolo_drivers_only(tmp_path):
    proc = tmp_path / "proc"
    for pid, argv in ((101, ["python", "-m", lab.DRIVER, "--task", "x"]), (102, ["python", "-m", "robovolo.policy.serve"]),
                      (103, ["python", "-m", "robotwin.env.driver"])):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    assert lab.running_simulators(proc) == 1
