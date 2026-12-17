"""Shared model-access CLI helpers (--codex-home | --codex-script | --api / --api-key-file) for WorldRUA lab & batch runners."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from worldrua.planner import codex as planner_codex

DEFAULT_API_BASE_URL = "https://www.astorieai.com/v1"
DEFAULT_API_MODEL = planner_codex.DEFAULT_MODEL
DEFAULT_API_KEY_ENV = planner_codex.DEFAULT_API_KEY_ENV


def add_access_args(parser: argparse.ArgumentParser) -> None:
    """Register mutually exclusive model-access flags on a ``lab`` or ``batch`` parser."""
    parser.add_argument("--codex-home", default=None, help="Codex CLI login home directory (account mode).")
    parser.add_argument("--codex-script", default=None, help="Scripted stand-in JSON (0 model calls).")
    parser.add_argument(
        "--api",
        action="store_true",
        help="Reach the planner model via an OpenAI-Responses-compatible API endpoint instead of a codex account.",
    )
    parser.add_argument(
        "--api-key-file",
        default=None,
        help="Path to a mode-0600 file holding the API key (implies --api; never written to logs or records).",
    )
    parser.add_argument(
        "--api-base-url",
        default=DEFAULT_API_BASE_URL,
        help=f"Responses API base URL when --api / --api-key-file is used (default: {DEFAULT_API_BASE_URL}).",
    )
    parser.add_argument(
        "--api-model",
        default=None,
        help="Endpoint model identifier when different from WORLDRUA_MODEL (default: deploy.yml api_model / model).",
    )


def uses_api(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "api", False) or getattr(args, "api_key_file", None))


def env_lookup(args: argparse.Namespace, key: str, base_env: dict[str, str] | None = None) -> str | None:
    for item in getattr(args, "env", None) or []:
        if isinstance(item, tuple) and len(item) == 2 and item[0] == key:
            return str(item[1])
        if isinstance(item, str):
            k, sep, v = item.partition("=")
            if sep and k.strip() == key:
                return v.strip()
    env = os.environ if base_env is None else base_env
    val = env.get(key)
    return val.strip() if val else None


def validate_access(args: argparse.Namespace, base_env: dict[str, str] | None = None) -> tuple[bool, str]:
    """Verify exactly one of account, scripted, or API mode is configured and its key source exists."""
    has_home = bool(getattr(args, "codex_home", None))
    has_script = bool(getattr(args, "codex_script", None))
    has_api = uses_api(args)
    chosen = int(has_home) + int(has_script) + int(has_api)
    if chosen != 1:
        return False, "give exactly one of --codex-home (account), --codex-script (scripted), or --api / --api-key-file (API)"
    if has_api:
        key_file = getattr(args, "api_key_file", None) or env_lookup(args, "WORLDRUA_API_KEY_FILE", base_env)
        if key_file:
            p = Path(key_file).expanduser()
            if not p.is_file() or not p.read_text().strip():
                return False, f"API key file missing or empty: {p}"
        elif not env_lookup(args, DEFAULT_API_KEY_ENV, base_env):
            return False, f"--api requires --api-key-file FILE or {DEFAULT_API_KEY_ENV} in the environment"
        base_url = getattr(args, "api_base_url", None) or env_lookup(args, "WORLDRUA_API_BASE_URL", base_env) or DEFAULT_API_BASE_URL
        if not str(base_url).strip():
            return False, "--api requires a non-empty --api-base-url"
    return True, "ok"


def server_access_variables(args: argparse.Namespace, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment variables telling the policy server how to reach the model (never logs or leaks the key)."""
    out: dict[str, str] = {}
    codex_script = getattr(args, "codex_script", None)
    codex_home = getattr(args, "codex_home", None)
    if codex_script:
        out["WORLDRUA_CODEX_SCRIPT"] = str(Path(codex_script).resolve())
        return out
    if codex_home:
        out["CODEX_HOME"] = out["WORLDRUA_CODEX_HOME"] = str(codex_home)
        out["WORLDRUA_MODEL_ACCESS"] = "account"
        return out
    if uses_api(args):
        env = os.environ if base_env is None else base_env
        out["WORLDRUA_MODEL_ACCESS"] = "api"
        out["WORLDRUA_API_BASE_URL"] = str(getattr(args, "api_base_url", None) or DEFAULT_API_BASE_URL).strip()
        api_model = getattr(args, "api_model", None)
        if api_model:
            out["WORLDRUA_API_MODEL"] = str(api_model).strip()
        key_file = getattr(args, "api_key_file", None)
        if key_file:
            out["WORLDRUA_API_KEY_FILE"] = str(Path(key_file).expanduser().resolve())
        elif env.get(DEFAULT_API_KEY_ENV):
            out[DEFAULT_API_KEY_ENV] = env[DEFAULT_API_KEY_ENV]
    return out


def forward_access_cli(args: argparse.Namespace) -> list[str]:
    """CLI tokens forwarding a ``batch`` runner's model-access flags to its ``lab`` subprocess."""
    if getattr(args, "codex_home", None):
        return ["--codex-home", str(args.codex_home)]
    if getattr(args, "codex_script", None):
        return ["--codex-script", str(args.codex_script)]
    if uses_api(args):
        tokens = ["--api"]
        if getattr(args, "api_key_file", None):
            tokens += ["--api-key-file", str(Path(args.api_key_file).expanduser().resolve())]
        if getattr(args, "api_base_url", None):
            tokens += ["--api-base-url", str(args.api_base_url)]
        if getattr(args, "api_model", None):
            tokens += ["--api-model", str(args.api_model)]
        return tokens
    return []


def access_tag(args: argparse.Namespace) -> str | None:
    """Non-secret provenance tag for ``outcome.json['codex_home']``."""
    if getattr(args, "codex_home", None):
        return Path(args.codex_home).name
    if uses_api(args):
        return "api"
    return None
