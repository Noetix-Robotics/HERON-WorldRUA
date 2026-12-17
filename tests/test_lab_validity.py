"""Infrastructure endings get no verdict: the record's ending, failed model turns, outcomes read either way, the
listing tool, and the model pre-flight's pieces (the account's models, the root's model, the probe line)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from worldrua.lab import models, validity
from worldrua.planner import codex as codex_module

MODEL_ERROR = ('planner_error: {"type":"error","status":400,"error":{"type":"invalid_request_error","message":"The '
               "'gpt-6-astra' model is not supported when using Codex with a ChatGPT account.\",\"code\":\"model_not_found\"}}")


def cell(root: Path, label: str, folder: str, *, end="budget", reason="task_control_step_limit", rounds=(),
         outcome: dict | None = None, end_json: str | None = None, episode_json: bool = True) -> Path:
    """A dispatcher cell folder: ``runs/<label>/<folder>/record`` with episode.json, END.json, rounds and outcome."""
    record = root / "runs" / label / folder / "record"
    record.mkdir(parents=True)
    if episode_json:
        meta = {"task": "stack_bowls", "cell": {"task": "stack_bowls", "seed": 1, "layout": 15}, "status": "final",
                "end": end, "end_reason": reason}
        (record / "episode.json").write_text(json.dumps(meta))
    if end_json is not None:
        (record / "END.json").write_text(json.dumps({"reason": end_json, "final": True}))
    for index, codex in enumerate(rounds, start=1):
        folder_path = record / "rounds" / f"{index:03d}"
        folder_path.mkdir(parents=True)
        (folder_path / "round.json").write_text(json.dumps({"round": index, "codex": codex}))
    data = outcome if outcome is not None else {
        "cell": {"task": "stack_bowls", "seed": 1, "layout": 15}, "label": label, "evaluated": True, "success": False,
        "score": 0.15, "official": {"layout_id": 15, "success": False, "score": 0.15}, "codex_home": "a"}
    (record / "outcome.json").write_text(json.dumps(data))
    return record.parent


OK = {"status": "completed", "error": None}
FAILED = {"status": "failed", "error": "stream disconnected", "error_kind": "other"}


def test_endings_that_are_not_the_agents(tmp_path):
    planner = cell(tmp_path, "b04", "ep-1", end="error", reason=MODEL_ERROR)
    assert validity.planner_failure(planner).startswith("planner_error")
    budget = cell(tmp_path, "b04", "ep-2")
    assert validity.planner_failure(budget) is None
    finished = cell(tmp_path, "b04", "ep-3", end="finish", reason="client_closed", rounds=[OK, OK, OK])
    assert validity.planner_failure(finished) is None
    gave_up = cell(tmp_path, "b04", "ep-4", end="end_attempt", reason="abandoned")
    assert validity.planner_failure(gave_up) is None
    # an unknown reason the base mapped to its "error" mode
    other = cell(tmp_path, "b04", "ep-5", end="error", reason="something_new")
    assert validity.planner_failure(other) == "end error: something_new"
    # only END.json (episode.json lacks the ending)
    usage = cell(tmp_path, "b04", "ep-6", episode_json=False, end_json="planner_usage_limit")
    assert validity.planner_failure(usage) == "planner_usage_limit"
    # model turns failing in the last rounds although the episode ran into a budget
    turns = cell(tmp_path, "b04", "ep-7", end="budget", reason="planning_round_limit", rounds=[OK, FAILED, FAILED])
    assert validity.planner_failure(turns).startswith("planner_turns_failed: the last 2 rounds")
    one = cell(tmp_path, "b04", "ep-8", end="budget", reason="planning_round_limit", rounds=[OK, OK, FAILED])
    assert validity.planner_failure(one) is None  # one failed turn at the end is not a planner that cannot work
    assert validity.failed_tail(validity.record_folder(turns)) == (2, "stream disconnected")


def test_outcomes_are_read_with_the_rule(tmp_path):
    planner = cell(tmp_path, "b04", "ep-1", end="error", reason=MODEL_ERROR)
    raw = json.loads((planner / "record" / "outcome.json").read_text())
    seen = validity.effective_outcome(raw, planner / "record")
    assert seen["evaluated"] is False and seen["success"] is None and seen["score"] is None and seen["official"] is None
    assert seen["no_verdict"].startswith("planner_error")
    assert seen["discarded_verdict"] == {"success": False, "score": 0.15}
    assert seen["discarded_official"]["layout_id"] == 15
    valid = cell(tmp_path, "b04", "ep-2")
    raw_valid = json.loads((valid / "record" / "outcome.json").read_text())
    assert validity.effective_outcome(raw_valid, valid / "record") is raw_valid
    assert validity.effective_outcome(None, valid / "record") is None
    # an outcome the runner already discarded is left as it is
    assert validity.effective_outcome(seen, planner / "record") is seen


def test_the_listing_tool(tmp_path, capsys):
    cell(tmp_path, "b04", "ep-1", end="error", reason=MODEL_ERROR)
    cell(tmp_path, "b04", "ep-2")
    discarded = validity.discard({"cell": {"task": "cover_blocks", "seed": 2, "layout": 15}, "label": "b03",
                                  "evaluated": True, "success": False, "score": 0.0, "codex_home": "a"}, MODEL_ERROR)
    cell(tmp_path, "b03", "ep-3", end="error", reason=MODEL_ERROR, outcome=discarded)
    rows = validity.planner_failures(tmp_path)
    assert [(row["label"], row["folder"]) for row in rows] == [("b03", "ep-3"), ("b04", "ep-1")]
    assert rows[0]["scored_as"] == {"success": False, "score": 0.0} and rows[0]["task"] == "cover_blocks"
    assert rows[1]["codex_home"] == "a" and rows[1]["seed"] == 1 and rows[1]["reason"].startswith("planner_error")
    assert validity.planner_failures(tmp_path, ["b04"]) == [rows[1]]
    assert validity.main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert out.out.count("\n") == 2 and "b04 stack_bowls 1 15 ep-1 home a scored success=False score=0.15" in out.out
    assert "2 attempt(s) ended in an infrastructure failure" in out.err
    assert validity.main(["--root", str(tmp_path), "--json", "--label", "b03"]) == 0
    assert json.loads(capsys.readouterr().out.strip())["folder"] == "ep-3"


def fake_codex(tmp_path: Path, payload: str, code: int = 0) -> str:
    """A codex binary whose ``debug models`` prints ``payload`` (and records the CODEX_HOME it was given)."""
    path = tmp_path / "fake_codex"
    path.write_text(f"#!/bin/bash\n[[ \"$1 $2\" == \"debug models\" ]] || exit 9\n"
                    f"echo \"$CODEX_HOME\" > {tmp_path}/home_seen\ncat <<'JSON'\n{payload}\nJSON\nexit {code}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_the_accounts_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-pass")
    catalog = json.dumps({"models": [{"slug": "gpt-6-luna"}, {"slug": "gpt-5.6-terra"}, {"display_name": "x"}]})
    binary = fake_codex(tmp_path, catalog)
    assert codex_module.offered_models("/homes/a", binary) == ["gpt-6-luna", "gpt-5.6-terra"]
    assert (tmp_path / "home_seen").read_text().strip() == "/homes/a"
    assert codex_module.model_offered("gpt-6-astra", "/homes/a", binary) is False
    assert codex_module.model_offered("gpt-6-luna", "/homes/a", binary) is True
    assert codex_module.offered_models("/homes/a", fake_codex(tmp_path, catalog, code=1)) is None
    assert codex_module.offered_models("/homes/a", fake_codex(tmp_path, "not json")) is None
    assert codex_module.model_offered("gpt-6-luna", "/homes/a", str(tmp_path / "missing_binary")) is None
    assert "must-not-pass" not in json.dumps(codex_module.codex_environment("/homes/a").get("OPENAI_API_KEY", ""))


def test_the_pre_flight_line_and_the_roots_model(tmp_path, capsys):
    catalog = json.dumps({"models": [{"slug": "gpt-6-astra"}, {"slug": "gpt-6-luna"}]})
    binary = fake_codex(tmp_path, catalog)
    assert models.model_line("gpt-6-astra", "/homes/c", binary) == "model: offered (gpt-6-astra, home c)"
    assert models.model_line("gpt-7", "/homes/c", binary).startswith("model: missing (gpt-7, home c; offered: gpt-6-astra")
    assert models.model_line("gpt-7", "/homes/c", str(tmp_path / "none")).startswith("model: unknown (gpt-7, home c")
    assert models.parse_line("model: offered (x, home a)") is True
    assert models.parse_line("noise\nmodel: missing (x, home a; offered: y)\n") is False
    assert models.parse_line("model: unknown (x)") is None and models.parse_line("") is None
    assert models.main(["--home", "/homes/c", "--model", "gpt-6-luna", "--codex-bin", binary]) == 0
    assert capsys.readouterr().out.strip() == "model: offered (gpt-6-luna, home c)"
    shell = tmp_path / "root" / "XPolicyLab" / "policy" / "WorldRUA"
    shell.mkdir(parents=True)
    (shell / "deploy.yml").write_text("policy_name: WorldRUA\nmodel: gpt-6-astra   # the planner\nreasoning_effort: high\n")
    assert models.planner_model(tmp_path / "root", "WorldRUA") == "gpt-6-astra"
    assert models.planner_model(tmp_path / "root", "WorldRUA", {"WORLDRUA_MODEL": "gpt-6-luna"}) == "gpt-6-luna"
    assert models.planner_model(tmp_path / "root", "Other") is None
    assert os.environ.get("WORLDRUA_MODEL") is None


def test_the_roots_codex_program(tmp_path):
    """The program the planner of an evaluation root starts: the environment's, else the shell's deploy.yml."""
    shell = tmp_path / "root" / "XPolicyLab" / "policy" / "WorldRUA"
    shell.mkdir(parents=True)
    (shell / "deploy.yml").write_text("model: gpt-new\n# the program\ncodex_bin: /opt/codex-1/bin/codex   # fixed copy\n")
    assert models.planner_codex_bin(tmp_path / "root", "WorldRUA") == "/opt/codex-1/bin/codex"
    assert models.planner_codex_bin(tmp_path / "root", "WorldRUA", {"WORLDRUA_CODEX_BIN": "/x/codex"}) == "/x/codex"
    assert models.planner_codex_bin(tmp_path / "root", "WorldRUA", {"WORLDRUA_MODEL": "m"}) == "/opt/codex-1/bin/codex"
    (shell / "deploy.yml").write_text("model: gpt-old\ncodex_bin: null\n")
    assert models.planner_codex_bin(tmp_path / "root", "WorldRUA") is None  # the bundled program
    (shell / "deploy.yml").write_text("model: gpt-old\n")
    assert models.planner_codex_bin(tmp_path / "root", "WorldRUA") is None
    assert models.planner_codex_bin(tmp_path / "root", "Other") is None
