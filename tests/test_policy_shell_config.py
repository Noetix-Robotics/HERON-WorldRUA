"""The policy shells' settings: deploy.yml, then overrides, then WORLDRUA_* environment variables; and the
planner's model with the codex program that reaches it."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from worldrua.planner import codex as codex_module

TREE = Path(__file__).resolve().parents[1]
SHELLS = ("robodojo", "robotwin", "robovolo", "libero_pro", "robocasa")


@pytest.fixture()
def shell(monkeypatch):
    for name in ("WORLDRUA_CODEX_BIN", "WORLDRUA_MODEL", "WORLDRUA_REASONING_EFFORT", "WORLDRUA_CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("worldrua_robodojo_policy_model", TREE / "robodojo/policy/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_settings_name_the_planner_model_and_a_codex_program_that_reaches_it(shell):
    cfg = shell.load_config({})
    assert cfg["model"] == codex_module.DEFAULT_MODEL == "gpt-6.2-astra" and cfg["reasoning_effort"] == "high"
    # The account serves this model only to codex 0.170.0 or newer; the bundled program (null) is older.
    assert cfg["codex_bin"] and "0.170.0" in cfg["codex_bin"]


@pytest.mark.parametrize("name", SHELLS)
def test_every_shell_names_the_same_model_and_program(name):
    """One default in three files and one constant: they must not drift apart."""
    cfg = yaml.safe_load((TREE / name / "policy/deploy.yml").read_text())
    reference = yaml.safe_load((TREE / "robodojo/policy/deploy.yml").read_text())
    assert cfg["model"] == codex_module.DEFAULT_MODEL
    assert cfg["codex_bin"] == reference["codex_bin"] and cfg["reasoning_effort"] == reference["reasoning_effort"]


def test_the_codex_program_and_the_model_can_be_set_from_the_environment(shell, monkeypatch):
    monkeypatch.setenv("WORLDRUA_CODEX_BIN", "/opt/codex-new/bin/codex")
    monkeypatch.setenv("WORLDRUA_MODEL", "some-newer-model")
    cfg = shell.load_config({})
    assert cfg["codex_bin"] == "/opt/codex-new/bin/codex" and cfg["model"] == "some-newer-model"
    assert cfg["reasoning_effort"] == "high"  # untouched


def test_the_planner_process_is_given_the_codex_program(shell, monkeypatch, tmp_path):
    """What load_config read reaches the planner: the shell writes it into the planner's own settings file."""
    monkeypatch.setenv("WORLDRUA_CODEX_BIN", "/opt/codex-new/bin/codex")
    cfg = shell.load_config({})
    started = {}

    class Quiet:
        pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(shell.subprocess, "Popen", lambda args, **kwargs: started.update(args=args, kwargs=kwargs) or Quiet())
    process = shell.PlannerProcess(cfg, tmp_path)
    try:
        written = json.loads((tmp_path / "planner_config.json").read_text())
        assert written["codex_bin"] == "/opt/codex-new/bin/codex" and written["model"] == codex_module.DEFAULT_MODEL
    finally:
        process.log.close()


def test_a_named_codex_program_that_is_missing_stops_the_planner_with_the_reason(tmp_path):
    """The default names a program by path; on a machine without it the planner must say so at once."""
    missing = tmp_path / "codex-9.9.9" / "bin" / "codex"
    with pytest.raises(RuntimeError) as error:
        codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path,
                                  codex_bin=str(missing))
    assert str(missing) in str(error.value) and "WORLDRUA_CODEX_BIN" in str(error.value)
    present = tmp_path / "codex"
    present.write_text("#!/bin/sh\n")
    present.chmod(0o755)
    planner = codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path,
                                        codex_bin=str(present))
    assert planner.codex_bin == str(present) and planner.model == codex_module.DEFAULT_MODEL


def test_settings_that_name_files_are_relative_to_the_shells_folder(shell, tmp_path, monkeypatch):
    """The shipped defaults name what install.sh puts under runtime/; nothing names a machine's own path."""
    raw = yaml.safe_load((TREE / "robodojo/policy/deploy.yml").read_text())
    for key in ("codex_bin", "agent_python", "run_root"):
        assert not str(raw[key]).startswith("/"), f"{key} names an absolute path: {raw[key]}"
    deploy = tmp_path / "deploy.yml"
    deploy.write_text("codex_bin: runtime/x/bin/codex\nagent_python: python3\nrun_root: runs\napi_key_file: ~/key\n"
                      "sandbox_python: /abs/python\n")
    (tmp_path / "runtime" / "x" / "bin").mkdir(parents=True)
    cfg = shell.load_config({}, deploy)
    assert cfg["codex_bin"] == str(tmp_path / "runtime/x/bin/codex")
    assert cfg["agent_python"] == "python3"  # a bare program name is left for PATH
    assert cfg["run_root"] == str(tmp_path / "runs") and cfg["sandbox_python"] == "/abs/python"
    assert cfg["api_key_file"] == str(Path.home() / "key")
    monkeypatch.setenv("WORLDRUA_CODEX_BIN", "/opt/codex/bin/codex")
    assert shell.load_config({}, deploy)["codex_bin"] == "/opt/codex/bin/codex"


def test_another_shell_finds_the_runtime_of_the_robodojo_shell(shell, tmp_path):
    """One runtime for the tree: a shell without a runtime/ folder of its own uses the RoboDojo shell's."""
    (tmp_path / "own").mkdir()
    assert shell.resolve_path("own", tmp_path) == str(tmp_path / "own")  # beside the other shell: its own
    assert shell.resolve_path("./model.py", tmp_path) == str(shell.POLICY_DIR / "./model.py")  # only beside this one
    assert shell.resolve_path("nowhere/at/all", tmp_path) == str(tmp_path / "nowhere/at/all")


def test_the_package_worldrua_is_found_in_both_layouts(shell):
    """In the repository the shell lies in robodojo/policy; in the XPolicyLab layout the package lies beside it."""
    assert shell.TREE == TREE and (shell.TREE / "worldrua" / "__init__.py").is_file()
