"""Whether an episode's official verdict counts: an infrastructure ending gets no verdict.

An episode whose planner could not work still runs to its step limit and RoboDojo still scores it, but that
score says nothing about the agent. Typical causes: the model turns failed (``planner_error``, e.g. the account
stopped offering the model), the account hit its usage limit, the network or the tool host was lost, the planner
process or the base died, or the episode was stopped from outside. Such an attempt gets no verdict: the runner
writes ``evaluated: false`` (the official result kept as ``discarded_official``) and exits 2, and the dispatcher
runs the cell again. Outcomes written before this rule are read the same way (:func:`effective_outcome`).

The record shows the ending (DESIGN section 6): episode.json's ``end`` / ``end_reason`` (the base's END_MODES:
``finish``, ``budget`` and ``end_attempt`` are the agent's endings, anything else is ``error``), else END.json's
``reason``; and model turns that failed in every one of the last rounds (``rounds/NNN/round.json`` ``codex``).

    python -m worldrua.lab.validity --root R [--root R2 ...] [--label L] [--json]

lists the attempts of dispatcher roots whose episodes ended that way (read only), so their cells can be run again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from worldrua.lab import book

RECORD = "record"
#: End reasons that are not the agent's (planner, account, network, base or operator).
INFRA_END_PREFIXES = ("planner_error", "planner_usage_limit", "planner_network_lost", "planner_tools_unavailable",
                      "planner_exited", "policy_error", "external_stop", "observation_workspace_error", "harness_stop")
#: The base's end modes for the agent's own endings (finished, a budget ran out, it gave up).
AGENT_END_MODES = ("finish", "budget", "end_attempt")
#: Failed model turns in every one of the last this-many rounds (and at least one) mean the planner could not work.
MIN_FAILED_TAIL = 2


def _read(path: Path) -> dict[str, Any]:
    data = book.read_json(path)
    return data if isinstance(data, dict) else {}


def record_folder(path: Path) -> Path:
    """A cell folder's ``record/``, or the folder itself when it is a record folder."""
    path = Path(path)
    return path / RECORD if (path / RECORD).is_dir() else path


def episode_end(record: Path) -> tuple[str | None, str | None]:
    """(end mode, end reason) of a record: episode.json's ``end`` and ``end_reason``, else END.json's reason."""
    meta = _read(record / "episode.json")
    mode = meta.get("end")
    reason = meta.get("end_reason")
    if not reason:
        reason = _read(record / "END.json").get("reason")
    return (str(mode) if mode else None), (str(reason) if reason else None)


def failed_tail(record: Path) -> tuple[int, str | None]:
    """How many of the last planning rounds in a row had a failed model turn, and the last turn's error."""
    rounds = record / "rounds"
    folders = sorted((path for path in rounds.iterdir() if path.is_dir()), key=lambda p: p.name) if rounds.is_dir() else []
    count, error = 0, None
    for folder in reversed(folders):
        codex = _read(folder / "round.json").get("codex")
        codex = codex if isinstance(codex, dict) else {}
        if codex.get("status") == "failed" or codex.get("error"):
            count += 1
            error = error or (str(codex.get("error") or "") or None)
            continue
        break
    return count, error


def planner_failure(record: Path) -> str | None:
    """Why a record's episode cannot have a verdict (an infrastructure ending), or ``None`` when it can."""
    record = record_folder(record)
    mode, reason = episode_end(record)
    if reason and reason.startswith(INFRA_END_PREFIXES):
        return reason[:300]
    if mode and mode not in AGENT_END_MODES:
        return f"end {mode}: {reason or 'no reason recorded'}"[:300]
    count, error = failed_tail(record)
    if count >= MIN_FAILED_TAIL:
        return f"planner_turns_failed: the last {count} rounds, {error or 'no error text'}"[:300]
    return None


def discard(outcome: dict[str, Any], failure: str) -> dict[str, Any]:
    """The outcome with its official verdict set aside: no verdict, the reason, and what the verdict was."""
    return {**outcome, "evaluated": False, "success": None, "score": None, "official": None,
            "no_verdict": failure, "discarded_official": outcome.get("official"),
            "discarded_verdict": {"success": outcome.get("success"), "score": outcome.get("score")}}


def effective_outcome(outcome: dict[str, Any] | None, record: Path) -> dict[str, Any] | None:
    """The outcome as the dispatcher, the runner and the reports read it: a verdict of an infrastructure ending
    is discarded (:func:`discard`), whoever wrote it."""
    if not outcome or not outcome.get("evaluated") or outcome.get("no_verdict"):
        return outcome
    failure = planner_failure(record)
    return outcome if failure is None else discard(outcome, failure)


def attempt_row(cell_dir: Path, label: str | None = None) -> dict[str, Any] | None:
    """One attempt that ended in an infrastructure failure (``None`` when its verdict counts or there is none)."""
    record = record_folder(cell_dir)
    raw = _read(record / "outcome.json")
    if raw.get("no_verdict"):
        failure = str(raw["no_verdict"])
        verdict = raw.get("discarded_verdict") or {}
    elif raw:
        failure = planner_failure(record)
        verdict = {"success": raw.get("success"), "score": raw.get("score")} if raw.get("evaluated") else {}
    else:
        failure, verdict = planner_failure(record), {}
    if failure is None:
        return None
    cell = raw.get("cell") or {}
    if not cell:
        meta = _read(record / "episode.json")
        cell = meta.get("cell") if isinstance(meta.get("cell"), dict) else {}
    return {"label": label or raw.get("label"), "task": cell.get("task"), "seed": cell.get("seed"),
            "layout": cell.get("layout"), "folder": Path(cell_dir).name, "codex_home": raw.get("codex_home"),
            "scored_as": verdict, "reason": failure}


def planner_failures(root: Path, labels: list[str] | None = None) -> list[dict[str, Any]]:
    """Every attempt under ``root/runs/<label>/`` whose episode ended in an infrastructure failure."""
    runs = Path(root) / "runs"
    names = labels or (sorted(path.name for path in runs.iterdir() if path.is_dir()) if runs.is_dir() else [])
    found = []
    for label in names:
        folder = runs / label
        for cell_dir in sorted(folder.iterdir()) if folder.is_dir() else []:
            if cell_dir.is_dir():
                row = attempt_row(cell_dir, label)
                if row is not None:
                    found.append({"root": str(root), **row})
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, help="A dispatcher root (repeatable).")
    parser.add_argument("--label", action="append", default=None, help="Only these labels (repeatable).")
    parser.add_argument("--json", action="store_true", help="One JSON object per attempt.")
    args = parser.parse_args(argv)
    rows = [row for root in args.root for row in planner_failures(Path(root), args.label)]
    for row in rows:
        if args.json:
            print(json.dumps(row, ensure_ascii=False))
            continue
        scored = row["scored_as"]
        scored_text = (f"scored success={scored.get('success')} score={scored.get('score')}" if scored
                       else "no official verdict")
        print(f"{row['label']} {row['task']} {row['seed']} {row['layout']} {row['folder']} "
              f"home {row['codex_home'] or '-'} {scored_text}: {row['reason'][:120]}")
    print(f"{len(rows)} attempt(s) ended in an infrastructure failure", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
