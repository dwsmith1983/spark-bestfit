"""Tests for the Spark canary benchmark comparison."""

import json
from pathlib import Path

import pytest

from spark_canary import __main__ as cli
from spark_canary.bench import (
    REGRESSION_RATIO,
    Comparison,
    compare,
    compare_passes,
    load_passes,
    regressions,
    to_confirm,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "spark_canary"
BASELINE_FILES = [FIXTURES / "bench-base-1.json", FIXTURES / "bench-base-2.json"]
TARGET_FILES = [FIXTURES / "bench-target-1.json", FIXTURES / "bench-target-2.json"]
PREFIX = "tests/benchmarks/test_benchmark_x.py::TestX::"
TOGETHER = PREFIX + "test_fit_together"
TOGETHER_100K = PREFIX + "test_fit_together_100k"
# Median seconds per pass (baseline, target) of the benchmark in issue #190: only the second target pass ran slow.
ISSUE_190_PASSES = [(1.691, 1.699), (1.661, 1.981), (2.122, 2.087)]


def _status(baseline: float, target: float) -> str:
    return Comparison("t", baseline, target).status


def _write_bench(path: Path, rounds: dict[str, list[float]]) -> Path:
    entries = [{"fullname": name, "stats": {"data": data}} for name, data in rounds.items()]
    path.write_text(json.dumps({"benchmarks": entries}))
    return path


def _ratio_passes(ratios: tuple[float, ...]) -> list[tuple[dict, dict]]:
    """One in-memory pass per ratio: benchmark ``t`` at 1.0 s on the baseline and ``ratio`` s on the target."""
    return [({"t": [1.0]}, {"t": [ratio]}) for ratio in ratios]


def _write_passes(tmp_path: Path, pairs: list[tuple[dict, dict]]) -> tuple[list[Path], list[Path]]:
    """Write ``bench-base-N.json`` and ``bench-target-N.json`` for each ``(baseline, target)`` pair, N from 1."""
    baseline = [_write_bench(tmp_path / f"bench-base-{n}.json", b) for n, (b, _) in enumerate(pairs, start=1)]
    target = [_write_bench(tmp_path / f"bench-target-{n}.json", t) for n, (_, t) in enumerate(pairs, start=1)]
    return baseline, target


def test_load_passes_reads_each_pass_pair():
    passes = load_passes(BASELINE_FILES, TARGET_FILES)

    assert [base[TOGETHER] for base, _ in passes] == [[1.0, 1.1], [0.9]]
    assert [target[TOGETHER] for _, target in passes] == [[1.5, 1.6], [1.4]]
    assert PREFIX + "test_only_baseline" in passes[0][0]
    assert PREFIX + "test_only_target" in passes[0][1]


def test_load_passes_pairs_by_pass_number(tmp_path):
    baseline = [_write_bench(tmp_path / f"bench-base-{n}.json", {"t": [float(n)]}) for n in (3, 1)]
    target = [_write_bench(tmp_path / f"bench-target-{n}.json", {"t": [n + 0.5]}) for n in (1, 2, 3)]

    passes = load_passes(baseline, target)

    assert passes == [({"t": [1.0]}, {"t": [1.5]}), ({"t": [3.0]}, {"t": [3.5]})]


def test_load_passes_rejects_name_without_pass_number(tmp_path):
    bad = _write_bench(tmp_path / "bench-base.json", {"t": [1.0]})

    with pytest.raises(ValueError, match="bench-base.json"):
        load_passes([bad], [FIXTURES / "bench-target-1.json"])


def test_load_passes_rejects_two_files_for_one_pass(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _write_bench(tmp_path / "a" / "bench-base-1.json", {"t": [1.0]})
    second = _write_bench(tmp_path / "b" / "bench-base-1.json", {"t": [1.0]})

    with pytest.raises(ValueError, match="bench-base-1.json"):
        load_passes([first, second], [FIXTURES / "bench-target-1.json"])


def test_load_passes_rejects_missing_data(tmp_path):
    bad = tmp_path / "bench_no_data-1.json"
    bad.write_text(json.dumps({"benchmarks": [{"fullname": TOGETHER, "stats": {"mean": 1.0}}]}))

    with pytest.raises(ValueError, match="bench_no_data-1.json"):
        load_passes([bad], [FIXTURES / "bench-target-1.json"])


def test_load_passes_rejects_empty_data(tmp_path):
    bad = tmp_path / "bench_empty-1.json"
    bad.write_text(json.dumps({"benchmarks": [{"fullname": TOGETHER, "stats": {"data": []}}]}))

    with pytest.raises(ValueError, match="bench_empty-1.json"):
        load_passes([FIXTURES / "bench-base-1.json"], [bad])


def test_load_passes_rejects_unreadable_json(tmp_path):
    bad = tmp_path / "bench_truncated-1.json"
    bad.write_text('{"benchmarks": [')

    with pytest.raises(ValueError, match="bench_truncated-1.json"):
        load_passes([bad], [FIXTURES / "bench-target-1.json"])


@pytest.mark.parametrize(
    ("label", "entry"),
    [
        ("null_stats", {"fullname": TOGETHER, "stats": None}),
        ("text_round", {"fullname": TOGETHER, "stats": {"data": [1.0, "fast"]}}),
        ("null_round", {"fullname": TOGETHER, "stats": {"data": [1.0, None]}}),
        ("data_not_list", {"fullname": TOGETHER, "stats": {"data": "1.0"}}),
        ("no_fullname", {"stats": {"data": [1.0]}}),
        ("zero_round", {"fullname": TOGETHER, "stats": {"data": [1.0, 0.0]}}),
        ("negative_round", {"fullname": TOGETHER, "stats": {"data": [1.0, -1.0]}}),
        ("nan_round", {"fullname": TOGETHER, "stats": {"data": [1.0, float("nan")]}}),
        ("infinite_round", {"fullname": TOGETHER, "stats": {"data": [1.0, float("inf")]}}),
    ],
)
def test_load_passes_rejects_malformed_entries(tmp_path, label, entry):
    bad = tmp_path / f"bench_{label}-1.json"
    bad.write_text(json.dumps({"benchmarks": [entry]}))

    with pytest.raises(ValueError, match=f"bench_{label}-1.json"):
        load_passes([bad], [FIXTURES / "bench-target-1.json"])


def test_load_passes_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_passes([FIXTURES / "bench-base-1.json"], [tmp_path / "bench-target-1.json"])


@pytest.mark.parametrize("pass_count", [2, 3])
def test_one_slow_target_pass_is_not_a_regression(tmp_path, pass_count):
    pairs = [({"t": [base]}, {"t": [target]}) for base, target in ISSUE_190_PASSES[:pass_count]]

    [row] = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    assert len(row.pass_ratios) == pass_count
    assert row.status == "ok"


def test_pooled_medians_are_kept_for_the_table(tmp_path):
    pairs = [({"t": [base]}, {"t": [target]}) for base, target in ISSUE_190_PASSES]

    [row] = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    assert (row.baseline_median, row.target_median) == (1.691, 1.981)
    assert row.target_median / row.baseline_median > REGRESSION_RATIO
    assert row.ratio == pytest.approx(1.699 / 1.691)


def test_uniform_slowdown_is_a_regression(tmp_path):
    pairs = [({"t": [base, base]}, {"t": [base * 1.15, base * 1.15]}) for base in (1.0, 1.3, 0.9)]

    [row] = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    assert row.pass_ratios == pytest.approx((1.15, 1.15, 1.15))
    assert row.status == "regression"


def test_pass_ratios_skip_passes_without_the_benchmark(tmp_path):
    pairs = [
        ({"t": [1.0], "u": [2.0]}, {"t": [1.0], "u": [2.0]}),
        ({"t": [1.0], "u": [2.0]}, {"t": [1.5], "u": [3.0]}),
        ({"t": [1.0]}, {"t": [1.5]}),
    ]

    rows = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    by_name = {row.name: row for row in rows}
    assert by_name["t"].pass_ratios == (1.0, 1.5, 1.5)
    assert by_name["u"].pass_ratios == (1.0, 1.5)
    assert by_name["t"].status == "regression"


def test_benchmark_on_one_side_only_is_missing(tmp_path):
    pairs = [({"a": [1.0], "only_base": [1.0]}, {"a": [1.0], "only_target": [2.0]})]

    rows = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    by_name = {row.name: row for row in rows}
    assert [row.name for row in rows] == ["a", "only_base", "only_target"]
    assert by_name["a"].status == "ok"
    assert by_name["only_base"].status == "missing"
    assert by_name["only_base"].pass_ratios == ()
    assert by_name["only_target"].status == "missing"
    assert by_name["only_target"].pass_ratios == ()


def test_benchmark_without_a_shared_pass_is_missing(tmp_path):
    pairs = [({"t": [1.0]}, {}), ({}, {"t": [2.0]})]

    [row] = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    assert (row.baseline_median, row.target_median) == (1.0, 2.0)
    assert row.pass_ratios == ()
    assert row.ratio is None
    assert row.status == "missing"


@pytest.mark.parametrize(("ratios", "status"), [((1.01, 1.25), "ok"), ((1.15, 1.18), "regression")])
def test_two_pass_regression_needs_both_passes_slow(tmp_path, ratios, status):
    pairs = [({"t": [1.0], "u": [1.0]}, {"t": [ratio], "u": [1.0]}) for ratio in ratios]
    pairs.append(({"u": [1.0]}, {"u": [1.0]}))

    rows = compare_passes(load_passes(*_write_passes(tmp_path, pairs)))

    [row] = [row for row in rows if row.name == "t"]
    assert row.pass_ratios == pytest.approx(ratios)
    assert row.status == status


@pytest.mark.parametrize(
    ("ratios", "status"),
    [
        ((1.05, 1.20), "ok"),
        ((1.05, 1.20, 1.15), "regression"),
        ((1.05, 1.20, 1.00), "ok"),
        ((1.2,), "regression"),
        ((0.85, 1.0), "ok"),
        ((0.85, 0.88), "speedup"),
        ((0.70, 1.0), "ok"),
    ],
)
def test_status_needs_more_than_half_of_the_passes(ratios, status):
    [row] = compare_passes(_ratio_passes(ratios))

    assert row.status == status


def test_confirmation_uses_the_median_and_filing_the_lower_median():
    rows = compare_passes(_ratio_passes((1.05, 1.20)))
    pooled = [Comparison("p", 1.0, 1.2), Comparison("q", 1.0, 1.05), Comparison("r", None, 2.0)]

    assert to_confirm(rows) == ["t"]
    assert to_confirm(compare_passes(_ratio_passes((1.0, 1.15)))) == []
    assert regressions(rows) == []
    assert to_confirm(pooled) == ["p"]


def test_pass_with_a_file_on_one_side_only_is_not_judged(tmp_path):
    baseline, target = _write_passes(tmp_path, [({"t": [1.0]}, {"t": [5.0]})] + _ratio_passes((1.2, 1.0)))
    target[0].unlink()

    [row] = compare_passes(load_passes(baseline, target[1:]))

    assert row.pass_ratios == (1.2, 1.0)
    assert row.status == "ok"


def test_ratio_is_lower_median_of_pass_ratios():
    row = Comparison("t", 1.0, 2.0, (1.0, 1.05, 1.2, 1.5))

    assert row.ratio == 1.05
    assert row.status == "ok"


def test_ratio_boundary():
    assert _status(1.0, 1.10) == "ok"
    assert _status(1.0, 1.1001) == "regression"
    assert _status(1.0, 0.90) == "ok"
    assert _status(1.0, 0.8999) == "speedup"


def test_uses_median_not_mean():
    [row] = compare({"t": [1, 1, 1, 10]}, {"t": [1.05] * 4})

    assert row.baseline_median == 1
    assert row.status == "ok"


def test_missing_side_reported():
    rows = compare({"a": [1.0], "only_base": [1.0]}, {"a": [1.0], "only_target": [1.0]})

    by_name = {row.name: row for row in rows}
    assert [row.name for row in rows] == ["a", "only_base", "only_target"]
    assert by_name["only_base"].status == "missing"
    assert by_name["only_base"].ratio is None
    assert by_name["only_base"].target_median is None
    assert by_name["only_target"].status == "missing"
    assert by_name["only_target"].baseline_median is None


def test_regressions_lists_names():
    rows = compare({"slow": [1.0], "same": [1.0], "fast": [1.0]}, {"slow": [2.0], "same": [1.0], "fast": [0.5]})

    assert regressions(rows) == ["slow"]


def test_regressions_returns_full_node_ids():
    rows = compare_passes(load_passes(BASELINE_FILES, TARGET_FILES))

    assert regressions(rows) == [TOGETHER]


def test_comparison_json_round_trip():
    rows = (
        Comparison("n", 1.0, 1.5, (1.4, 1.6)),
        Comparison("e", 1.0, 2.0, ()),
        Comparison("m", None, 2.0),
        Comparison("o", 3.0, None),
    )
    for row in rows:
        data = row.to_json()

        assert data == {
            "name": row.name,
            "baseline_median": row.baseline_median,
            "target_median": row.target_median,
            "pass_ratios": None if row.pass_ratios is None else list(row.pass_ratios),
        }
        assert Comparison.from_json(json.loads(json.dumps(data))) == row


@pytest.mark.parametrize("extra", [{}, {"pass_ratios": None}])
def test_comparison_from_json_without_pass_ratios(extra):
    row = Comparison.from_json({"name": "n", "baseline_median": 1.0, "target_median": 1.5, **extra})

    assert row == Comparison("n", 1.0, 1.5)
    assert row.pass_ratios is None
    assert row.ratio == 1.5


def test_comparison_from_json_with_empty_pass_ratios_is_missing():
    row = Comparison.from_json({"name": "n", "baseline_median": 1.0, "target_median": 1.5, "pass_ratios": []})

    assert row.pass_ratios == ()
    assert row.status == "missing"


def test_compare_cli_writes_rows_and_prints_regressions(tmp_path, capsys):
    out = tmp_path / "comparison.json"
    args = ["compare", "--baseline", *map(str, BASELINE_FILES), "--target", *map(str, TARGET_FILES)]
    args += ["--baseline-version", "4.0.1", "--target-version", "4.1.0", "--out", str(out)]

    exit_code = cli.main(args)

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [TOGETHER]
    assert captured.err.splitlines() == [f"regression in more than half of the passes: {TOGETHER}"]
    result = json.loads(out.read_text())
    assert result["baseline"] == "4.0.1"
    assert result["target"] == "4.1.0"
    assert result["skipped"] is None
    rows = [Comparison.from_json(row) for row in result["rows"]]
    assert rows == compare_passes(load_passes(BASELINE_FILES, TARGET_FILES))


def test_compare_cli_missing_side_file_raises(tmp_path):
    args = ["compare", "--baseline", str(BASELINE_FILES[0]), "--target", str(tmp_path / "bench-target-1.json")]

    with pytest.raises(FileNotFoundError):
        cli.main(args + ["--out", str(tmp_path / "comparison.json")])


def test_compare_skip_writes_marker(tmp_path, capsys):
    out = tmp_path / "comparison.json"

    exit_code = cli.main(["compare", "--skip", "no common Python", "--target-version", "4.1.0", "--out", str(out)])

    assert exit_code == 0
    assert capsys.readouterr().out == ""
    result = json.loads(out.read_text())
    assert result == {"baseline": None, "target": "4.1.0", "skipped": "no common Python", "python": None, "rows": []}


def test_compare_cli_without_a_shared_pass_writes_skip(tmp_path, capsys):
    out = tmp_path / "comparison.json"
    args = ["compare", "--baseline", str(BASELINE_FILES[0]), "--target", str(TARGET_FILES[1])]

    exit_code = cli.main(args + ["--target-version", "4.1.0", "--out", str(out)])

    assert exit_code == 0
    assert capsys.readouterr().out == ""
    result = json.loads(out.read_text())
    assert result["skipped"] == "no benchmark pass produced results on both sides"
    assert result["rows"] == []


def test_compare_cli_prints_ids_to_confirm_beyond_filed_regressions(tmp_path, capsys):
    baseline, target = _write_passes(tmp_path, _ratio_passes((1.05, 1.20)))
    out = tmp_path / "comparison.json"
    args = ["compare", "--baseline", *map(str, baseline), "--target", *map(str, target), "--out", str(out)]

    assert cli.main(args) == 0

    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["t"]
    assert captured.err == ""
    [row] = [Comparison.from_json(row) for row in json.loads(out.read_text())["rows"]]
    assert row.status == "ok"


def test_compare_cli_notes_passes_with_one_side_only(tmp_path, capsys):
    args = ["compare", "--baseline", *map(str, BASELINE_FILES), "--target", str(TARGET_FILES[1])]

    assert cli.main(args + ["--out", str(tmp_path / "comparison.json")]) == 0

    assert "pass 1 has results on one side only and was not compared" in capsys.readouterr().err


def test_compare_cli_with_empty_benchmarks_writes_skip(tmp_path, capsys):
    baseline, target = _write_passes(tmp_path, [({}, {})])
    out = tmp_path / "comparison.json"
    args = ["compare", "--baseline", *map(str, baseline), "--target", *map(str, target), "--out", str(out)]

    assert cli.main(args) == 0

    assert capsys.readouterr().out == ""
    result = json.loads(out.read_text())
    assert result["skipped"] == "no benchmark pass produced results on both sides"
    assert result["rows"] == []


def test_compare_cli_records_python(tmp_path):
    out = tmp_path / "comparison.json"
    args = ["compare", "--baseline", str(BASELINE_FILES[0]), "--target", str(TARGET_FILES[0])]

    assert cli.main(args + ["--python", "3.12", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["python"] == "3.12"

    assert cli.main(["compare", "--skip", "x", "--python", "", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["python"] is None


def test_compare_cli_requires_both_sides_without_skip(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["compare", "--baseline", str(BASELINE_FILES[0]), "--out", str(tmp_path / "c.json")])

    assert exc.value.code == 2
