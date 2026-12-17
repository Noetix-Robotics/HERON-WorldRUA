"""The run_python workspace: persistence, limits, isolation (worldrua.planner.sandbox)."""

import sys
import time

import pytest

from worldrua.planner.sandbox import Sandbox


@pytest.fixture
def sandbox(tmp_path):
    box = Sandbox(tmp_path / "work", sys.executable, memory_limit_mib=2048)
    yield box
    box.close()


def run(box, code, tmp_path, name="log"):
    out = box.execute(code, tmp_path / name, time.time() + 60)
    head, _, body = out.partition("\n")
    import json

    return json.loads(head), body


def test_variables_persist_between_calls_and_files_stay_in_the_workspace(sandbox, tmp_path):
    meta, body = run(sandbox, "import numpy as np\nx = np.arange(4)\nopen('note.txt', 'w').write('hi')\nprint(x.sum())", tmp_path)
    assert meta["returncode"] == 0 and body.strip().startswith("6")
    meta, body = run(sandbox, "print(x * 2, open('note.txt').read())", tmp_path, "log2")
    assert meta["namespace_preserved"] and "[0 2 4 6] hi" in body
    assert (sandbox.work / "note.txt").read_text() == "hi"


@pytest.mark.parametrize("code, word", [
    ("print(open('/etc/hostname').read() if False else open('/root/.bashrc').read())", "readable"),
    ("import os; print(os.listdir('/mnt'))", "listable"),
    ("import subprocess; subprocess.run(['true'])", "subprocess"),
    ("import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)", "socket"),
    ("import os; os.remove('/tmp/should_not_exist_worldrua')", "changes stay"),
])
def test_the_workspace_refuses_files_outside_it_subprocesses_and_the_network(sandbox, tmp_path, code, word):
    meta, body = run(sandbox, code, tmp_path)
    assert meta["returncode"] == 1 and meta["error_type"] == "PermissionError" and word in meta["error"]


def test_a_runaway_calculation_is_stopped_and_the_kernel_restarts(sandbox, tmp_path, monkeypatch):
    import worldrua.planner.sandbox as module

    monkeypatch.setattr(module, "EXECUTION_LIMIT_S", 2.0)
    meta, body = run(sandbox, "y = 1\nwhile True: pass", tmp_path)
    assert meta["returncode"] == 124 and meta["kernel_reset"]
    meta, body = run(sandbox, "print('alive', 'y' in globals())", tmp_path, "log2")
    assert meta["returncode"] == 0 and "alive False" in body and meta["variables_lost"]


def test_the_environment_carries_no_proxy_or_credentials(sandbox, tmp_path):
    meta, body = run(sandbox, "import os; print(sorted(k for k in os.environ if 'PROXY' in k.upper() or 'KEY' in k.upper() or 'CODEX' in k.upper()))", tmp_path)
    assert body.strip().startswith("[]")


def test_paths_resolve_inside_the_workspace_only(sandbox):
    (sandbox.work / "crops").mkdir()
    assert sandbox.resolve("crops/a.png") == sandbox.work / "crops" / "a.png"
    assert sandbox.resolve("/work/crops/a.png") == sandbox.work / "crops" / "a.png"
    with pytest.raises(ValueError):
        sandbox.resolve("../outside.png")


def test_opencv_reads_and_writes_inside_the_workspace_only(sandbox, tmp_path):
    """OpenCV opens files in C, past Python's audit hook: its image functions follow the same file rule, and what
    parses files by name (FileStorage) or streams them is not available."""
    pytest.importorskip("cv2")
    outside = tmp_path / "outside.json"
    outside.write_text('{"task": "a-secret-name", "seed": 3}')
    picture = tmp_path / "outside.png"
    meta, body = run(sandbox, "import cv2, numpy as np\nok = cv2.imwrite('a.png', np.zeros((4, 4, 3), np.uint8))\n"
                              "print(ok, cv2.imread('a.png').shape)", tmp_path)
    assert meta["returncode"] == 0 and "True (4, 4, 3)" in body
    for name, code in (("read", f"cv2.imread({str(picture)!r})"), ("write", f"cv2.imwrite({str(picture)!r}, np.zeros((4, 4, 3), np.uint8))"),
                       ("parse", f"cv2.FileStorage({str(outside)!r}, 0)"), ("video", f"cv2.VideoCapture({str(picture)!r})")):
        meta, body = run(sandbox, "import cv2, numpy as np\n" + code, tmp_path, "log_" + name)
        assert meta["returncode"] != 0 and "PermissionError" in body and "a-secret-name" not in body, (name, body)
    assert not picture.exists()
