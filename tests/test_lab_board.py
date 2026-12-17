"""The board formula (against analyze_lb.py's board() on a recorded results.jsonl) and the statistics."""

import ast
import json
import math
import statistics
from pathlib import Path

import pytest

from worldrua.lab import cells, report

ANALYZE = Path("/mnt/sqh/rsi/exp/leaderboard_base/analyze_lb.py")
RESULTS = Path("/root/ext/lb_runs/fresh_cand3/results.jsonl")


def analyze_lb_board():
    """analyze_lb.py's board() and its tables, taken from the source (the module itself imports another tree)."""
    tree = ast.parse(ANALYZE.read_text())
    keep = [node for node in tree.body
            if (isinstance(node, ast.Assign) and any(getattr(t, "id", None) in ("SEEDS", "DIMENSIONS", "GEN")
                                                     for t in node.targets))
            or (isinstance(node, ast.FunctionDef) and node.name == "board")]
    namespace = {"statistics": statistics}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(ANALYZE), "exec"), namespace)  # noqa: S102
    return namespace["board"]


def analyze_lb_rows():
    rows = {}
    for line in RESULTS.read_text().splitlines():
        row = json.loads(line)
        if row.get("success") is not None:
            rows[(row["task"], int(row["seed"]))] = row
    return rows


@pytest.mark.skipif(not (ANALYZE.is_file() and RESULTS.is_file()), reason="recorded results not on this machine")
@pytest.mark.parametrize("key", ["success", "score"])
def test_board_matches_analyze_lb(key):
    theirs = analyze_lb_board()(analyze_lb_rows(), key)
    mine = report.board(report.load_results(RESULTS), key)
    assert set(theirs) <= set(mine)
    for name, (mean, std) in theirs.items():
        assert mine[name][0] == pytest.approx(mean, abs=1e-9), name
        assert mine[name][1] == pytest.approx(std, abs=1e-9), name


@pytest.mark.skipif(not RESULTS.is_file(), reason="recorded results not on this machine")
def test_board_recorded_values():
    rows = report.load_results(RESULTS)
    assert len(rows) == 158
    sr, score = report.board(rows, "success"), report.board(rows, "score")
    assert sr["overall"][0] == pytest.approx(55.8333333, abs=1e-6)
    assert sr["overall"][1] == pytest.approx(5.8134582, abs=1e-6)
    assert score["overall"][0] == pytest.approx(63.7361111, abs=1e-6)
    assert sr["Memory"] == (100.0, 0.0)


def _row(task, seed, success, layout=10, score=None):
    return {"task": task, "seed": seed, "layout": layout, "success": success,
            "score": (1.0 if success else 0.0) if score is None else score}


def test_board_synthetic():
    rows = [_row("deposit_coin", 0, True), _row("deposit_coin", 0, False, 11),  # 50 % at seed 0
            _row("deposit_coin", 1, True),
            _row("push_T", 0, True), _row("push_T_random", 0, False),  # Gen: (1 + 0) / 2
            _row("stack_bowls", 0, True),  # no _random twin: left out
            _row("cover_blocks", 2, False, score=0.4)]
    result = report.board(rows)
    seeds = result["seeds"]
    assert seeds[0]["Precision"] == 50.0 and seeds[0]["Generalization"] == 50.0
    assert seeds[0]["overall"] == 50.0
    assert seeds[1] == {"overall": 100.0, "Precision": 100.0}
    assert seeds[2] == {"overall": 0.0, "Memory": 0.0}
    assert result["overall"][0] == pytest.approx(50.0) and result["overall"][1] == pytest.approx(statistics.pstdev([50, 100, 0]))
    assert result["Long-Horizon"] is None and result["Open"] is None
    assert report.board(rows, "score")["seeds"][2]["Memory"] == pytest.approx(40.0)
    assert result["episodes"] == 7
    empty = report.board([_row("deposit_coin", 0, None)])
    assert empty["overall"] is None and empty["episodes"] == 0


def test_agent_track_average_leaves_the_open_dimension_out():
    """The Agent Track of the official board is ranked by the average without the Open dimension."""
    open_task = sorted(cells.OPEN_TASKS)[0]
    rows = [_row("deposit_coin", 0, True),                      # Precision 100 at seed 0
            _row("cover_blocks", 0, False),                     # Memory 0 at seed 0
            _row(open_task, 0, False),                          # Open 0 at seed 0
            _row("deposit_coin", 1, True), _row(open_task, 1, False),
            _row(open_task, 2, True)]                           # seed 2 has Open data only
    result = report.board(rows)
    assert result["seeds"][0]["overall"] == pytest.approx(100 / 3)
    assert result["overall"][0] == pytest.approx((100 / 3 + 50 + 100) / 3)
    # Without Open: seed 0 is (100 + 0) / 2, seed 1 is 100, seed 2 has nothing left and is left out.
    assert result["agent_track"][0] == pytest.approx(75.0)
    assert result["agent_track"][1] == pytest.approx(statistics.pstdev([50, 100]))
    assert report.format_board(result).startswith("Agent Track (without Open) 75.00 ")
    only_open = report.board([_row(open_task, 0, True)])
    assert only_open["agent_track"] is None and only_open["overall"][0] == 100.0
    assert "Agent Track (without Open) -" in report.format_board(only_open)


def test_sign_test_and_pairs():
    assert report.sign_test(0, 0) == 1.0
    assert report.sign_test(5, 0) == pytest.approx(0.0625)
    assert report.sign_test(10, 2) == pytest.approx(2 * 79 / 4096)
    assert report.sign_test(2, 10) == report.sign_test(10, 2)
    a = [_row("deposit_coin", 0, True, 10), _row("deposit_coin", 0, True, 11), _row("insert_key", 0, False, 10),
         _row("insert_key", 1, True, 12), _row("insert_key", 2, None, 13)]
    b = [_row("deposit_coin", 0, False, 10), _row("deposit_coin", 0, True, 11), _row("insert_key", 0, True, 10),
         _row("insert_key", 1, False, 12), _row("build_tower", 0, True, 10)]
    stats = report.paired_summary(a, b, draws=500)
    assert (stats["pairs"], stats["both"], stats["first_only"], stats["second_only"], stats["neither"]) == (4, 1, 2, 1, 0)
    assert stats["rate_diff"] == pytest.approx(0.25)
    low, high = stats["rate_diff_ci"]
    assert low <= 0.25 <= high
    assert report.paired_summary(a, b, draws=500)["rate_diff_ci"] == stats["rate_diff_ci"]  # seeded


def test_carry_ratio():
    def arm(rates):
        rows = []
        for task, (wins, n) in rates.items():
            rows += [_row(task, 0, i < wins, 10 + i) for i in range(n)]
        return rows

    ferry = arm({"deposit_coin": (8, 10), "insert_key": (8, 10), "align_blocks": (5, 10), "build_tower": (5, 10)})
    a0 = arm({"deposit_coin": (4, 10), "insert_key": (4, 10), "align_blocks": (3, 10), "build_tower": (3, 10)})
    carry = report.carry_ratio(ferry, a0, ["deposit_coin", "insert_key"], ["align_blocks", "build_tower"], draws=300)
    assert carry["gain_practised"] == pytest.approx(0.4) and carry["gain_unseen"] == pytest.approx(0.2)
    assert carry["ratio"] == pytest.approx(0.5)
    assert carry["ci"][0] == pytest.approx(0.5) and carry["ci"][1] == pytest.approx(0.5)
    none = report.carry_ratio(a0, ferry, ["deposit_coin"], ["align_blocks"], draws=50)
    assert none["ratio"] is None and none["undefined_draws"] == 50


def test_geo_ratio_and_proficiency():
    g, low, high = report.geo_ratio([(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)], draws=200)
    assert g == pytest.approx(2.0) and low == pytest.approx(2.0) and high == pytest.approx(2.0)
    assert math.isnan(report.geo_ratio([])[0])
    rows = [dict(_row("deposit_coin", 0, True), planning_rounds=4, tokens_input=1e6, control_steps=100, wall_s=60),
            dict(_row("deposit_coin", 0, True, 11), planning_rounds=6, tokens_input=3e6, control_steps=300, wall_s=180),
            dict(_row("deposit_coin", 0, False, 12), planning_rounds=10, tokens_input=4e6, control_steps=300, wall_s=360)]
    stats = report.proficiency(rows)
    assert stats["episodes"] == 3 and stats["successes"] == 2 and stats["success_rate"] == pytest.approx(2 / 3)
    assert stats["median_planning_rounds"] == 5 and stats["per_success_planning_rounds"] == 10
    assert stats["per_success_tokens_input"] == pytest.approx(4e6)
    assert report.format_proficiency("r1", stats).startswith("| r1 | 3 | 2 | 67 % |")


def test_episode_row_reads_record_and_outcome(tmp_path):
    cell = tmp_path / "ep-0123456789ab"
    record = cell / "record"
    (record / "rounds" / "000").mkdir(parents=True)
    (record / "rounds" / "001").mkdir()
    (record / "episode.json").write_text(json.dumps({  # the keys of worldrua/base/records.py
        "started": "2026-11-09T10:00:00+0800", "ended": "2026-11-09T10:05:00+0800", "end": "finish",
        "status": "final", "tokens": {"input": 1000, "cached": 800, "output": 50, "reasoning": 20},
        "control_steps": 240}))
    (record / "outcome.json").write_text(json.dumps({
        "cell": {"task": "deposit_coin", "seed": 0, "layout": 10}, "label": "r1", "evaluated": True,
        "success": True, "score": 1.0, "elapsed_s": 420.0}))
    row = report.episode_row(cell)
    assert (row["task"], row["seed"], row["layout"], row["success"]) == ("deposit_coin", 0, 10, True)
    assert row["planning_rounds"] == 2 and row["control_steps"] == 240 and row["wall_s"] == 300.0
    assert row["tokens_input"] == 1000.0 and row["tokens_reasoning"] == 20.0 and row["cell_wall_s"] == 420.0
    assert row["ended_by"] == "finish"
    data = json.loads((record / "episode.json").read_text())
    data.update(wall_seconds=250.5)
    (record / "episode.json").write_text(json.dumps(data))
    assert report.episode_row(cell)["wall_s"] == 250.5
    (record / "outcome.json").write_text(json.dumps({"cell": {"task": "deposit_coin", "seed": 0, "layout": 10},
                                                     "evaluated": False, "success": None}))
    assert report.episode_row(cell)["success"] is None
    assert report.episode_row(record)["task"] == "deposit_coin"  # a record folder itself
