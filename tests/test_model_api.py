"""Reaching the planner's model with an API key instead of an account login: where the key is read, where it may
and may not go, and how an endpoint's own name for the model keeps the model's request settings."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from worldrua.planner import codex as codex_module
from worldrua.planner.codex import API_PROVIDER, DEFAULT_API_KEY_ENV, ModelApi

TREE = Path(__file__).resolve().parents[1]
SECRET = "sk-test-0123456789abcdefghij"
API_VARIABLES = ("WORLDRUA_API_BASE_URL", "WORLDRUA_API_MODEL", "WORLDRUA_API_KEY_ENV", "WORLDRUA_API_KEY_FILE",
                 "WORLDRUA_API_KEY", "WORLDRUA_CODEX_HOME", "WORLDRUA_MODEL", "WORLDRUA_CODEX_BIN")


@pytest.fixture()
def shell(monkeypatch):
    for name in API_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("worldrua_robodojo_policy_model_api", TREE / "robodojo/policy/model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_codex_program(folder: Path, slugs=("gpt-6.2-astra", "gpt-6-astra")) -> Path:
    """A stand-in for the codex program: ``debug models`` prints a catalog, as the real one does."""
    catalog = {"models": [{"slug": slug, "context_window": 272000, "tool_mode": "code_mode_only",
                           "apply_patch_tool_type": "freeform", "default_reasoning_level": "low"} for slug in slugs]}
    program = folder / "codex"
    # ``debug models`` prints the catalog; ``exec`` answers as the model would, or fails as an endpoint would.
    program.write_text("#!/bin/sh\nif [ \"$1\" = exec ]; then\n  if [ -n \"$FAKE_CODEX_FAILS\" ]; then echo 'ERROR: Model is not "
                       "available for this group' >&2; exit 1; fi\n  echo OK; exit 0\nfi\ncat <<'CATALOG'\n" + json.dumps(catalog)
                       + "\nCATALOG\n")
    program.chmod(0o755)
    return program


def test_without_an_endpoint_the_planner_uses_an_account_login():
    assert ModelApi.from_config({}) is None
    assert ModelApi.from_config({"api_base_url": None, "api_model": "x"}) is None
    assert ModelApi.from_config({"api_base_url": "  "}) is None


def test_model_access_says_which_way_is_used_whatever_else_is_set():
    settings = {"api_base_url": "https://api.example.com/v1", "api_model": "vendor/model-x", "codex_home": "/homes/a"}
    assert ModelApi.from_config({**settings, "model_access": "api"}).base_url == "https://api.example.com/v1"
    assert ModelApi.from_config({**settings, "model_access": "account"}) is None
    assert ModelApi.from_config(settings) is not None  # no word on it: an endpoint that is set is used
    with pytest.raises(RuntimeError) as error:
        ModelApi.from_config({"model_access": "api"})
    assert "api_base_url" in str(error.value)
    with pytest.raises(ValueError):
        ModelApi.from_config({**settings, "model_access": "something-else"})


def test_the_settings_give_the_endpoint_the_variable_and_the_endpoints_name_for_the_model():
    api = ModelApi.from_config({"api_base_url": "https://api.example.com/v1/", "api_model": "vendor/model-x"})
    assert api == ModelApi("https://api.example.com/v1", DEFAULT_API_KEY_ENV, None, "vendor/model-x")
    other = ModelApi.from_config({"api_base_url": "https://api.example.com/v1", "api_key_env": "MY_KEY",
                                  "api_key_file": "/somewhere/key"})
    assert (other.key_env, other.key_file, other.model) == ("MY_KEY", "/somewhere/key", None)


def test_the_key_is_read_from_the_variable_or_else_from_the_file(tmp_path):
    key_file = tmp_path / "api-key"
    key_file.write_text(SECRET + "\n")
    api = ModelApi("https://api.example.com/v1", key_file=str(key_file))
    assert api.key({}) == SECRET and api.key_source({}) == "file"
    assert api.key({DEFAULT_API_KEY_ENV: " other-key "}) == "other-key"
    assert api.key_source({DEFAULT_API_KEY_ENV: "other-key"}) == "environment"


def test_a_missing_key_stops_the_planner_and_names_the_variable(tmp_path):
    api = ModelApi("https://api.example.com/v1", key_file=str(tmp_path / "no-such-file"))
    with pytest.raises(RuntimeError) as error:
        api.key({})
    assert DEFAULT_API_KEY_ENV in str(error.value) and "api_key_file" in str(error.value)
    assert api.key_source({}) is None


def test_what_is_recorded_about_the_api_never_holds_the_key(tmp_path):
    key_file = tmp_path / "api-key"
    key_file.write_text(SECRET)
    api = ModelApi("https://api.example.com/v1", key_file=str(key_file), model="vendor/model-x")
    text = json.dumps([api.record({}), api.record({DEFAULT_API_KEY_ENV: SECRET}), api.overrides()])
    assert SECRET not in text
    assert api.record({})["key_from"] == "file" and api.record({DEFAULT_API_KEY_ENV: SECRET})["key_from"] == "environment"


def test_the_provider_is_named_to_codex_with_the_variables_name_not_the_key():
    overrides = ModelApi("https://api.example.com/v1", key_env="MY_KEY").overrides()
    assert f'model_provider="{API_PROVIDER}"' in overrides
    assert f'model_providers.{API_PROVIDER}.base_url="https://api.example.com/v1"' in overrides
    assert f'model_providers.{API_PROVIDER}.env_key="MY_KEY"' in overrides
    assert f'model_providers.{API_PROVIDER}.wire_api="responses"' in overrides


def test_the_codex_child_gets_only_the_key_it_is_meant_to_use(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-lying-around")
    monkeypatch.setenv("CODEX_API_KEY", "another")
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, "an-inherited-key")
    account = codex_module.codex_environment("/homes/a")
    assert account["CODEX_HOME"] == "/homes/a"
    assert not {"OPENAI_API_KEY", "CODEX_API_KEY", DEFAULT_API_KEY_ENV} & set(account)
    with_key = codex_module.codex_environment("/scratch/home", api_key=("MY_KEY", SECRET))
    assert with_key["MY_KEY"] == SECRET and with_key["CODEX_HOME"] == "/scratch/home"
    assert not {"OPENAI_API_KEY", "CODEX_API_KEY", DEFAULT_API_KEY_ENV} & set(with_key)


def test_an_endpoints_own_name_for_the_model_keeps_the_models_request_settings(tmp_path):
    program = fake_codex_program(tmp_path)
    path = codex_module.model_catalog_without_patch_tool(str(program), tmp_path / "catalog", dict(os.environ),
                                                         alias=("vendor/gpt-6.2-astra", "gpt-6.2-astra"))
    models = {m["slug"]: m for m in json.loads(path.read_text())["models"]}
    assert set(models) == {"gpt-6.2-astra", "gpt-6-astra", "vendor/gpt-6.2-astra"}
    known, named = dict(models["gpt-6.2-astra"]), dict(models["vendor/gpt-6.2-astra"])
    known.pop("slug"), named.pop("slug")
    assert named == known and named["apply_patch_tool_type"] is None and named["tool_mode"] == "code_mode_only"


def test_a_model_the_codex_program_has_no_settings_for_is_refused_instead_of_asked_with_other_settings(tmp_path):
    program = fake_codex_program(tmp_path, slugs=("gpt-6-astra",))
    with pytest.raises(RuntimeError) as error:
        codex_module.model_catalog_without_patch_tool(str(program), tmp_path / "catalog", dict(os.environ),
                                                      alias=("vendor/gpt-6.2-astra", "gpt-6.2-astra"))
    assert "gpt-6.2-astra" in str(error.value) and "api_model" in str(error.value)
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    with pytest.raises(RuntimeError):
        codex_module.model_catalog_without_patch_tool(str(broken), tmp_path / "catalog", dict(os.environ),
                                                      alias=("vendor/x", "gpt-6-astra"))
    # Without another name nothing changes: an unreadable catalog only leaves the patch tool offered.
    assert codex_module.model_catalog_without_patch_tool(str(broken), tmp_path / "catalog", dict(os.environ)) is None


def test_the_planner_asks_for_the_model_by_the_endpoints_name(tmp_path):
    program = fake_codex_program(tmp_path)
    api = ModelApi("https://api.example.com/v1", model="vendor/gpt-6.2-astra")
    planner = codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path,
                                        codex_bin=str(program), api=api)
    assert planner.model == "gpt-6.2-astra" and planner.request_model == "vendor/gpt-6.2-astra"
    same = codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path,
                                     codex_bin=str(program), api=ModelApi("https://api.example.com/v1"))
    assert same.request_model == same.model == codex_module.DEFAULT_MODEL
    account = codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=tmp_path,
                                        codex_bin=str(program), codex_home="/homes/a")
    assert account.api is None and account.request_model == account.model


def test_starting_with_an_api_reads_no_login_and_records_no_key(tmp_path, monkeypatch):
    """What the planner hands to the codex SDK and writes down, with a stand-in for the SDK."""
    import sys
    import types

    started = {}

    class Config:
        def __init__(self, **kwargs):
            started.update(kwargs)

    class Codex:
        def __init__(self, config):
            self.config = config

        def close(self):
            started["closed"] = True

    monkeypatch.setitem(sys.modules, "openai_codex", types.SimpleNamespace(CodexConfig=Config, Codex=Codex))
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, SECRET)
    monkeypatch.setenv("CODEX_HOME", "/homes/the-callers-own-login")
    program = fake_codex_program(tmp_path)
    log_dir = tmp_path / "planner"
    api = ModelApi("https://api.example.com/v1", model="vendor/gpt-6.2-astra")
    planner = codex_module.CodexPlanner(mcp_url="http://127.0.0.1:1/mcp", workdir=tmp_path, log_dir=log_dir,
                                        codex_bin=str(program), api=api).start()
    home = started["env"]["CODEX_HOME"]
    try:
        assert home != "/homes/the-callers-own-login" and Path(home).is_dir() and not any(Path(home).iterdir())
        assert started["env"][DEFAULT_API_KEY_ENV] == SECRET
        overrides = list(started["config_overrides"])
        assert f'model_provider="{API_PROVIDER}"' in overrides
        assert any(o.startswith("model_catalog_json=") for o in overrides)
        record = json.loads((log_dir / "codex_policy.json").read_text())
        assert record["model_access"] == "api" and record["request_model"] == "vendor/gpt-6.2-astra"
        assert record["model"] == "gpt-6.2-astra" and record["api"]["key_from"] == "environment"
        written = "".join(path.read_text() for path in log_dir.rglob("*") if path.is_file())
        assert SECRET not in written
    finally:
        planner.close()
    assert not Path(home).exists()  # the home made for the episode is removed with it


def test_the_policy_shell_reads_the_api_settings_from_the_environment(shell, monkeypatch):
    assert shell.load_config({}).get("api_key_env") in (None, DEFAULT_API_KEY_ENV)
    monkeypatch.setenv("WORLDRUA_API_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("WORLDRUA_API_MODEL", "vendor/model-x")
    monkeypatch.setenv("WORLDRUA_API_KEY_FILE", "/somewhere/key")
    cfg = shell.load_config({})
    assert (cfg["api_base_url"], cfg["api_model"], cfg["api_key_file"]) == ("https://api.example.com/v1", "vendor/model-x",
                                                                        "/somewhere/key")


def test_the_policy_shell_passes_the_key_on_and_writes_only_its_variables_name(shell, monkeypatch, tmp_path):
    monkeypatch.setenv("WORLDRUA_API_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, SECRET)
    cfg = shell.load_config({})
    started = {}

    class Quiet:
        pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(shell.subprocess, "Popen", lambda args, **kwargs: started.update(args=args, kwargs=kwargs) or Quiet())
    process = shell.PlannerProcess(cfg, tmp_path)
    try:
        assert started["kwargs"]["env"][DEFAULT_API_KEY_ENV] == SECRET
        text = (tmp_path / "planner_config.json").read_text()
        assert SECRET not in text
        written = json.loads(text)
        assert written["api_base_url"] == "https://api.example.com/v1"
    finally:
        process.log.close()


def test_without_an_endpoint_the_policy_shell_passes_no_key_on(shell, monkeypatch, tmp_path):
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, SECRET)
    monkeypatch.setenv("WORLDRUA_CODEX_HOME", "/homes/a")
    cfg = shell.load_config({})
    cfg["model_access"] = "account"
    cfg["api_base_url"] = "https://api.example.com/v1"  # set, but the login is what this run uses
    started = {}

    class Quiet:
        pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(shell.subprocess, "Popen", lambda args, **kwargs: started.update(args=args, kwargs=kwargs) or Quiet())
    process = shell.PlannerProcess(cfg, tmp_path)
    try:
        assert DEFAULT_API_KEY_ENV not in started["kwargs"]["env"]
        assert started["kwargs"]["env"]["CODEX_HOME"] == "/homes/a"
    finally:
        process.log.close()


@pytest.fixture()
def check_api(monkeypatch):
    for name in API_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("worldrua_check_api", TREE / "robodojo/policy/check_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_api_check_asks_once_with_the_planners_settings_and_never_prints_the_key(check_api, tmp_path, monkeypatch):
    program = fake_codex_program(tmp_path)
    settings = {"model_access": "api", "api_base_url": "https://api.example.com/v1", "api_model": "vendor/gpt-6.2-astra",
                "model": "gpt-6.2-astra", "codex_bin": str(program)}
    ok, message = check_api.check(settings)
    assert not ok and DEFAULT_API_KEY_ENV in message  # no key anywhere: said so, nothing was asked
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, SECRET)
    ok, message = check_api.check(settings)
    assert ok and "vendor/gpt-6.2-astra" in message and "environment" in message and SECRET not in message
    monkeypatch.setenv("FAKE_CODEX_FAILS", "1")
    ok, message = check_api.check(settings)
    assert not ok and "not available" in message and SECRET not in message


def test_the_api_check_says_when_there_is_nothing_to_check_or_no_program(check_api, tmp_path, monkeypatch):
    monkeypatch.setenv(DEFAULT_API_KEY_ENV, SECRET)
    ok, message = check_api.check({"model_access": "account", "api_base_url": "https://api.example.com/v1"})
    assert not ok and "account" in message
    ok, message = check_api.check({"model_access": "api", "api_base_url": "https://api.example.com/v1",
                                   "codex_bin": str(tmp_path / "missing" / "codex")})
    assert not ok and "does not exist" in message
    program = fake_codex_program(tmp_path, slugs=("gpt-6-astra",))
    ok, message = check_api.check({"model_access": "api", "api_base_url": "https://api.example.com/v1", "model": "gpt-6.2-astra",
                                   "api_model": "vendor/gpt-6.2-astra", "codex_bin": str(program)})
    assert not ok and "no settings for the model" in message


def test_the_shipped_settings_reach_the_model_with_a_key_and_ship_no_key(shell):
    cfg = shell.load_config({})
    api = ModelApi.from_config(cfg)
    assert cfg["model_access"] == "api" and api is not None and api.base_url.startswith("https://")
    assert api.key_env == DEFAULT_API_KEY_ENV and api.key_file is None
    shipped = (TREE / "robodojo/policy/deploy.yml").read_text()
    assert "sk-" not in shipped and "Bearer " not in shipped
