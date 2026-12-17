"""Reports: the board formula, proficiency curves, the carry ratio, paired tests and bootstrap intervals.

    python -m worldrua.lab.report board --results R/results.jsonl [--label L] [--key success|score]
    python -m worldrua.lab.report root --root R [--json]        # every label of a dispatcher root

Board formula (RoboDojo ``scripts/internal/summarize_result.py``, as ``board()`` of
/mnt/sqh/rsi/exp/leaderboard_base/analyze_lb.py implements it; the logic is copied here, that file is not
imported): per seed, a task's value is its success rate (Generalization tasks: the base and ``_random``
configurations weighted equally, and only when both have data); a dimension is the mean of its tasks with
data at that seed; the overall is the mean of the dimensions with data at that seed; each is reported as
mean and population standard deviation over the seeds with data. Where analyze_lb has one episode per
(configuration, seed), a configuration's value at a seed here is the mean over its episodes at that seed
(the official board pools 25 + 25 or 50 episodes the same way); with one episode each the two agree.
A seed without any data is left out (analyze_lb would divide by zero).

``agent_track`` is the same average without the Open dimension: the Agent Track of the official board is ranked
by it (Agent Track Rules of 2026-11-14). ``overall`` keeps the Open dimension, as the other tracks do.

Statistics: the exact two-sided sign test on discordant pairs, percentile bootstrap intervals that resample
tasks (each task's cells move together), the geometric mean of cost ratios, and the carry ratio
``(A_x - A0 on unseen tasks) / (A_x - A0 on practised tasks)`` with a bootstrap over tasks (CVPR
pre-registration addendum 2026-11-08, section 3).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from worldrua.lab.cells import DIMENSIONS, GENERALIZATION, base_task
from worldrua.lab.validity import effective_outcome

SEEDS = (0, 1, 2)
#: Dimensions the Agent Track average leaves out.
AGENT_TRACK_WITHOUT = ("Open",)
DRAWS = 4000


# -- the board -----------------------------------------------------------------------------------------------------

def _verdict_rows(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if isinstance(row.get("success"), bool)]


def config_seed_values(rows: Iterable[Mapping[str, Any]], key: str = "success") -> dict[tuple[str, int], float]:
    """``{(configuration, seed): mean of key}`` over the rows that carry a verdict."""
    sums: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in _verdict_rows(rows):
        value = row.get(key)
        if key == "score" and value is None:
            value = 1.0 if row["success"] else 0.0
        sums[(str(row["task"]), int(row["seed"]))].append(float(value))
    return {cell: sum(values) / len(values) for cell, values in sums.items()}


def _mean_std(values: Sequence[float]) -> tuple[float, float] | None:
    if not values:
        return None
    return statistics.mean(values), (statistics.pstdev(values) if len(values) > 1 else 0.0)


def board_from_values(values: Mapping[tuple[str, int], float], seeds: Sequence[int] = SEEDS) -> dict[str, Any]:
    """The board from ``{(configuration, seed): value in [0, 1]}`` (see the module docstring)."""
    per_seed: dict[int, dict[str, float]] = {}
    overall_by_seed: dict[int, float] = {}
    agent_by_seed: dict[int, float] = {}
    for seed in seeds:
        dims: dict[str, float] = {}
        for dim, tasks in DIMENSIONS.items():
            task_values = []
            for task in tasks:
                if task in GENERALIZATION:
                    a, b = values.get((task, seed)), values.get((f"{task}_random", seed))
                    if a is None or b is None:
                        continue
                    task_values.append((a + b) / 2 * 100)
                else:
                    a = values.get((task, seed))
                    if a is None:
                        continue
                    task_values.append(a * 100)
            if task_values:
                dims[dim] = sum(task_values) / len(task_values)
        if dims:
            per_seed[seed] = dims
            overall_by_seed[seed] = sum(dims.values()) / len(dims)
            kept = [value for dim, value in dims.items() if dim not in AGENT_TRACK_WITHOUT]
            if kept:
                agent_by_seed[seed] = sum(kept) / len(kept)
    out: dict[str, Any] = {"overall": _mean_std(list(overall_by_seed.values())),
                           "agent_track": _mean_std(list(agent_by_seed.values()))}
    for dim in DIMENSIONS:
        out[dim] = _mean_std([dims[dim] for dims in per_seed.values() if dim in dims])
    out["seeds"] = {seed: {"overall": overall_by_seed[seed], **per_seed[seed]} for seed in per_seed}
    return out


def board(rows: Iterable[Mapping[str, Any]], key: str = "success", seeds: Sequence[int] = SEEDS) -> dict[str, Any]:
    """The official overview numbers from episode rows (``task``, ``seed``, ``success``, ``score``)."""
    rows = list(rows)
    out = board_from_values(config_seed_values(rows, key), seeds)
    verdicts = _verdict_rows(rows)
    out["episodes"] = len(verdicts)
    out["configs"] = len({(row["task"], int(row["seed"])) for row in verdicts})
    return out


def format_board(result: Mapping[str, Any]) -> str:
    def cell(stat: Any) -> str:
        return "-" if stat is None else f"{stat[0]:.2f} ±{stat[1]:.2f}"

    parts = [f"Agent Track (without Open) {cell(result.get('agent_track'))}", f"overall {cell(result['overall'])}"]
    parts += [f"{dim} {cell(result.get(dim))}" for dim in DIMENSIONS]
    return "; ".join(parts) + f" ({result.get('episodes', '?')} episodes)"


def load_results(path: str | Path, label: str | None = None, last_per: tuple[str, ...] = ("label", "task", "seed")
                 ) -> list[dict[str, Any]]:
    """Rows of a dispatcher's results.jsonl with a verdict; the last row per ``last_per`` key wins."""
    kept: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("success") is None or (label is not None and row.get("label") != label):
            continue
        kept[tuple(row.get(k) for k in last_per)] = row
    return list(kept.values())


# -- statistics ----------------------------------------------------------------------------------------------------

def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on the discordant pairs (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def cell_key(row: Mapping[str, Any]) -> tuple[str, int, int]:
    return str(row["task"]), int(row["seed"]), int(row["layout"])


def paired(first: Iterable[Mapping[str, Any]], second: Iterable[Mapping[str, Any]]
           ) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Pairs of verdict rows on the same cell (the last row of a cell wins on either side)."""
    a = {cell_key(row): row for row in _verdict_rows(first)}
    b = {cell_key(row): row for row in _verdict_rows(second)}
    return [(a[key], b[key]) for key in sorted(set(a) & set(b))]


def paired_summary(first: Iterable[Mapping[str, Any]], second: Iterable[Mapping[str, Any]],
                   draws: int = DRAWS, seed: int = 20261109) -> dict[str, Any]:
    """Both / first only / second only / neither, the sign test, and the success-rate difference with a
    bootstrap interval over tasks."""
    pairs = paired(first, second)
    both = sum(1 for a, b in pairs if a["success"] and b["success"])
    first_only = sum(1 for a, b in pairs if a["success"] and not b["success"])
    second_only = sum(1 for a, b in pairs if not a["success"] and b["success"])
    diff = (sum(a["success"] for a, _ in pairs) - sum(b["success"] for _, b in pairs)) / len(pairs) if pairs else None
    low, high = bootstrap_pairs(pairs, draws=draws, seed=seed) if pairs else (None, None)
    return {"pairs": len(pairs), "both": both, "first_only": first_only, "second_only": second_only,
            "neither": len(pairs) - both - first_only - second_only, "sign_p": sign_test(first_only, second_only),
            "rate_diff": diff, "rate_diff_ci": (low, high)}


def _percentile_interval(values: list[float], level: float = 0.95) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    values = sorted(values)
    tail = (1 - level) / 2
    low = values[min(len(values) - 1, int(tail * len(values)))]
    high = values[max(0, int((1 - tail) * len(values)) - 1)]
    return low, high


def bootstrap_pairs(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], draws: int = DRAWS,
                    seed: int = 20261109) -> tuple[float | None, float | None]:
    """95 % interval of (first success rate - second success rate), resampling tasks with their cells."""
    by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for a, b in pairs:
        by_task[str(a["task"])].append((float(a["success"]), float(b["success"])))
    tasks = sorted(by_task)
    if not tasks:
        return None, None
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        drawn = [pair for task in rng.choices(tasks, k=len(tasks)) for pair in by_task[task]]
        samples.append(sum(a - b for a, b in drawn) / len(drawn))
    return _percentile_interval(samples)


def geo_ratio(pairs: Sequence[tuple[float, float]], draws: int = DRAWS, seed: int = 7) -> tuple[float, float, float]:
    """Geometric mean of b/a over positive pairs, with a 95 % bootstrap interval."""
    logs = [math.log(b / a) for a, b in pairs if a and b and a > 0 and b > 0]
    if not logs:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    boots = sorted(statistics.mean(rng.choices(logs, k=len(logs))) for _ in range(draws))
    low, high = _percentile_interval(boots)
    return math.exp(statistics.mean(logs)), math.exp(low), math.exp(high)


def task_rates(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Success rate per configuration over its verdict rows."""
    found: dict[str, list[float]] = defaultdict(list)
    for row in _verdict_rows(rows):
        found[str(row["task"])].append(float(row["success"]))
    return {task: sum(values) / len(values) for task, values in found.items()}


def _macro(rates: Mapping[str, float], tasks: Iterable[str]) -> float | None:
    values = [rates[task] for task in tasks if task in rates]
    return sum(values) / len(values) if values else None


def carry_ratio(arm: Iterable[Mapping[str, Any]], control: Iterable[Mapping[str, Any]], practised: Iterable[str],
                unseen: Iterable[str], draws: int = DRAWS, seed: int = 20261109) -> dict[str, Any]:
    """``(arm - control on unseen tasks) / (arm - control on practised tasks)``, rates macro-averaged over tasks.

    The interval resamples the practised and the unseen tasks (each set with replacement); draws whose
    denominator is not positive leave the ratio undefined and are counted, not used.
    """
    arm_rates, control_rates = task_rates(arm), task_rates(control)
    practised = sorted(t for t in set(practised) if t in arm_rates and t in control_rates)
    unseen = sorted(t for t in set(unseen) if t in arm_rates and t in control_rates)

    def ratio(p_tasks: Sequence[str], u_tasks: Sequence[str]) -> tuple[float | None, float | None, float | None]:
        gain_p = None if not p_tasks else _macro(arm_rates, p_tasks) - _macro(control_rates, p_tasks)
        gain_u = None if not u_tasks else _macro(arm_rates, u_tasks) - _macro(control_rates, u_tasks)
        if gain_p is None or gain_u is None or gain_p <= 0:
            return gain_p, gain_u, None
        return gain_p, gain_u, gain_u / gain_p

    gain_p, gain_u, value = ratio(practised, unseen)
    samples, undefined = [], 0
    if practised and unseen:
        rng = random.Random(seed)
        for _ in range(draws):
            _, _, drawn = ratio(rng.choices(practised, k=len(practised)), rng.choices(unseen, k=len(unseen)))
            if drawn is None:
                undefined += 1
            else:
                samples.append(drawn)
    return {"ratio": value, "gain_practised": gain_p, "gain_unseen": gain_u, "ci": _percentile_interval(samples),
            "undefined_draws": undefined, "draws": draws if practised and unseen else 0,
            "practised_tasks": len(practised), "unseen_tasks": len(unseen)}


# -- episode records -----------------------------------------------------------------------------------------------

#: Where each measure sits in the base's episode.json (DESIGN section 6; worldrua/base/records.py writes
#: ``started``/``ended`` ISO times with their unix twins, ``end`` = finish / end_attempt / budget / error,
#: ``status`` final once the episode is over); the first key present wins.
RECORD_KEYS: dict[str, tuple[str, ...]] = {
    "planning_rounds": ("planning_rounds", "rounds_used", "n_rounds"),
    "control_steps": ("control_steps", "steps"),
    "started_at": ("started", "started_at", "start_time"),
    "ended_at": ("ended", "ended_at", "end_time"),
    "ended_by": ("end", "ended_by", "end_reason"),
}
TOKEN_KINDS = ("input", "cached", "output", "reasoning")
RECORD = "record"


def _first(data: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if data.get(key) is not None:
            return data[key]
    return None


def _seconds_between(start: Any, end: Any) -> float | None:
    try:
        return (datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds()
    except (TypeError, ValueError):
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def episode_wall_s(record: Mapping[str, Any]) -> float | None:
    """The episode's own wall time: ``wall_seconds``, else ended - started (unix, then ISO)."""
    if record.get("wall_seconds") is not None:
        return float(record["wall_seconds"])
    if record.get("started_unix") is not None and record.get("ended_unix") is not None:
        return float(record["ended_unix"]) - float(record["started_unix"])
    return _seconds_between(_first(record, RECORD_KEYS["started_at"]), _first(record, RECORD_KEYS["ended_at"]))


def episode_row(cell_dir: Path, book: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One episode as the reports read it: the cell, the official outcome and the record's costs.

    ``cell_dir`` is a cell folder (``runs/<label>/ep-...``, its record in ``record/``) or a record folder.
    """
    folder = cell_dir / RECORD if (cell_dir / RECORD).is_dir() else cell_dir
    # A verdict of an episode that ended in an infrastructure failure does not count (worldrua.lab.validity).
    outcome = effective_outcome(_read_json(folder / "outcome.json") or {}, folder) or {}
    record = _read_json(folder / "episode.json") or {}
    cell = dict(outcome.get("cell") or {})
    if book:
        cell = {"task": book.get("task"), "seed": book.get("seed"), "layout": book.get("layout"), **cell}
    row: dict[str, Any] = {
        "task": cell.get("task"), "seed": cell.get("seed"), "layout": cell.get("layout"),
        "folder": cell_dir.name, "label": outcome.get("label") or (book or {}).get("label"),
        "evaluated": bool(outcome.get("evaluated")), "unstable": bool(outcome.get("unstable")),
        "success": outcome.get("success") if outcome.get("evaluated") else None,
        "score": outcome.get("score") if outcome.get("evaluated") else None,
        "record": bool(record),
        "end_reason": outcome.get("end_reason") or record.get("end_reason"),
        "no_verdict": outcome.get("no_verdict"),
    }
    for name, keys in RECORD_KEYS.items():
        row[name] = _first(record, keys)
    if row["planning_rounds"] is None and (folder / "rounds").is_dir():
        row["planning_rounds"] = sum(1 for path in (folder / "rounds").iterdir() if path.is_dir())
    tokens = record.get("tokens") if isinstance(record.get("tokens"), Mapping) else {}
    for kind in TOKEN_KINDS:
        value = tokens.get(kind, record.get(f"{kind}_tokens"))
        row[f"tokens_{kind}"] = None if value is None else float(value)
    wall = episode_wall_s(record)
    row["wall_s"] = wall if wall is not None else outcome.get("elapsed_s")
    row["cell_wall_s"] = outcome.get("elapsed_s")
    return row


def root_episodes(root: Path, label: str) -> list[dict[str, Any]]:
    """Every booked cell of one label of a dispatcher root (``R/book/<label>``, ``R/runs/<label>``)."""
    rows = []
    book_dir = Path(root) / "book" / label
    for path in sorted(book_dir.glob("*.json")) if book_dir.is_dir() else []:
        entry = _read_json(path)
        if not entry or not entry.get("folder"):
            continue
        rows.append(episode_row(Path(root) / "runs" / label / str(entry["folder"]), entry))
    return rows


def root_labels(root: Path) -> list[str]:
    folder = Path(root) / "book"
    return sorted(path.name for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []


COSTS = ("planning_rounds", "tokens_input", "control_steps", "wall_s")


def proficiency(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Success and the cost per success of one group of episodes (one practice round of one arm).

    ``median_<cost>``: the median over successful episodes; ``per_success_<cost>``: the cost of every
    episode of the group (failures included) divided by the number of successes.
    """
    judged = _verdict_rows(rows)
    wins = [row for row in judged if row["success"]]
    out: dict[str, Any] = {"episodes": len(judged), "successes": len(wins),
                           "success_rate": len(wins) / len(judged) if judged else None}
    for cost in COSTS:
        won = [float(row[cost]) for row in wins if row.get(cost) is not None]
        spent = [float(row[cost]) for row in judged if row.get(cost) is not None]
        out[f"median_{cost}"] = statistics.median(won) if won else None
        out[f"per_success_{cost}"] = sum(spent) / len(wins) if wins and len(spent) == len(judged) else None
    return out


def format_proficiency(name: str, stats: Mapping[str, Any]) -> str:
    def num(value: Any, scale: float = 1.0, digits: int = 0) -> str:
        return "-" if value is None else f"{value / scale:.{digits}f}"

    rate = "-" if stats["success_rate"] is None else f"{100 * stats['success_rate']:.0f} %"
    return (f"| {name} | {stats['episodes']} | {stats['successes']} | {rate} | "
            f"{num(stats['median_planning_rounds'], digits=1)} / {num(stats['per_success_planning_rounds'], digits=1)} | "
            f"{num(stats['median_tokens_input'], 1e6, 2)} / {num(stats['per_success_tokens_input'], 1e6, 2)} | "
            f"{num(stats['median_control_steps'])} / {num(stats['per_success_control_steps'])} | "
            f"{num(stats['median_wall_s'], 60, 1)} / {num(stats['per_success_wall_s'], 60, 1)} |")


PROFICIENCY_HEADER = ("| Group | Episodes | Successes | Rate | Planning rounds (median on successes / per success) | "
                      "Input tokens M | Control steps | Wall min |\n|---|---|---|---|---|---|---|---|")


def group_by(rows: Iterable[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], Any]) -> dict[Any, list]:
    out: dict[Any, list] = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return dict(out)


def root_report(root: Path) -> dict[str, Any]:
    """Per label of a dispatcher root: counts, proficiency and the (partial) board."""
    out = {}
    for label in root_labels(root):
        rows = root_episodes(root, label)
        out[label] = {"booked": len(rows), "unstable": sum(r["unstable"] for r in rows),
                      "proficiency": proficiency(rows), "board": board(rows), "board_score": board(rows, "score")}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("board", help="the board of a results.jsonl (last verdict per label, task and seed)")
    b.add_argument("--results", required=True)
    b.add_argument("--label", default=None)
    b.add_argument("--key", choices=("success", "score"), default="success")
    b.add_argument("--all-episodes", action="store_true", help="keep every verdict (one per cell), not one per seed")
    r = sub.add_parser("root", help="every label of a dispatcher root")
    r.add_argument("--root", required=True)
    r.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "board":
        last = ("label", "task", "seed", "layout") if args.all_episodes else ("label", "task", "seed")
        rows = load_results(args.results, args.label, last)
        print(format_board(board(rows, args.key)))
        return 0
    report = root_report(Path(args.root))
    if args.json:
        print(json.dumps(report, indent=1, default=str))
        return 0
    print(PROFICIENCY_HEADER)
    for label, data in report.items():
        print(format_proficiency(label, data["proficiency"]))
    for label, data in report.items():
        print(f"{label}: booked {data['booked']}, unstable {data['unstable']}; SR {format_board(data['board'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
