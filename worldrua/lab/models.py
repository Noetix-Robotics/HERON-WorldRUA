"""Which planner model an evaluation root runs, through which codex program, and whether a codex home's account
offers that model.

    python -m worldrua.lab.models --home H --model M [--codex-bin B]

prints one line, ``model: offered (M, home a)``, ``model: missing (M, home a; offered: ...)`` or
``model: unknown (M, home a: ...)``, and exits 0: the dispatcher's model pre-flight runs it on the host that owns
the home (``codex debug models`` opens the home's state databases), with the codex program the planner starts
(``--codex-bin``; without it the one bundled with this interpreter's environment). The program matters: an account
lists a newer model only to a newer codex. No model call is made and no quota is used.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from worldrua.planner.codex import offered_models

#: ``model: <name>`` in the policy shell's deploy.yml (the planner's model unless WORLDRUA_MODEL overrides it).
_DEPLOY_MODEL = re.compile(r"^model:\s*['\"]?([^\s'\"#]+)", re.M)
#: ``codex_bin: <program>`` there (the codex program the planner starts unless WORLDRUA_CODEX_BIN overrides it).
_DEPLOY_CODEX_BIN = re.compile(r"^codex_bin:\s*['\"]?([^\s'\"#]+)", re.M)


def _deploy_value(eval_root: str | Path, policy: str, pattern: re.Pattern) -> str | None:
    deploy = Path(eval_root) / "XPolicyLab" / "policy" / policy / "deploy.yml"
    try:
        match = pattern.search(deploy.read_text(encoding="utf-8"))
    except OSError:
        return None
    return match.group(1) if match else None


def planner_model(eval_root: str | Path, policy: str, env: dict[str, str] | None = None) -> str | None:
    """The model an evaluation root's planner uses: ``WORLDRUA_MODEL`` in ``env``, else the policy shell's
    deploy.yml ``model``; ``None`` when neither says."""
    if env and env.get("WORLDRUA_MODEL"):
        return str(env["WORLDRUA_MODEL"])
    return _deploy_value(eval_root, policy, _DEPLOY_MODEL)


def planner_codex_bin(eval_root: str | Path, policy: str, env: dict[str, str] | None = None) -> str | None:
    """The codex program an evaluation root's planner starts: ``WORLDRUA_CODEX_BIN`` in ``env``, else the policy
    shell's deploy.yml ``codex_bin``; ``None`` when neither names one (the program bundled with the planner's
    Python environment)."""
    if env and env.get("WORLDRUA_CODEX_BIN"):
        return str(env["WORLDRUA_CODEX_BIN"])
    value = _deploy_value(eval_root, policy, _DEPLOY_CODEX_BIN)
    return None if value in (None, "null", "~", "None") else value


def model_line(model: str, home: str, codex_bin: str | None = None, timeout_s: float = 60.0) -> str:
    """The pre-flight's line for one home and model."""
    name = Path(home).name
    slugs = offered_models(home, codex_bin, timeout_s)
    if slugs is None:
        return f"model: unknown ({model}, home {name}: the account's models could not be read)"
    if model in slugs:
        return f"model: offered ({model}, home {name})"
    return f"model: missing ({model}, home {name}; offered: {', '.join(slugs) or 'none'})"


def parse_line(text: str) -> bool | None:
    """``True`` offered, ``False`` missing, ``None`` unknown, from the pre-flight's output."""
    match = re.search(r"model:\s*(offered|missing|unknown)", text or "")
    if not match:
        return None
    return {"offered": True, "missing": False}.get(match.group(1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", required=True, help="The codex home (CODEX_HOME) whose account is asked.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--codex-bin", default=None,
                        help="The codex program the planner starts (default: the one bundled with this environment).")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    args = parser.parse_args(argv)
    print(model_line(args.model, args.home, args.codex_bin, args.timeout_s), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
