"""Compare pytest-benchmark results between a baseline and a target PySpark release."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

REGRESSION_RATIO = 1.10
SPEEDUP_RATIO = 0.90

Status = Literal["regression", "speedup", "ok", "missing"]
Rounds = dict[str, list[float]]

PASS_NUMBER = re.compile(r"-(\d+)\.json$")


def load_passes(baseline_files: list[Path], target_files: list[Path]) -> list[tuple[Rounds, Rounds]]:
    """``(baseline rounds, target rounds)`` per pass, in pass order.

    Files pair up by the pass number that ends their name (``bench-base-2.json`` with ``bench-target-2.json``).
    A file whose pass has no file on the other side is not read. A name without a pass number, or two files
    with the same pass number on one side, raises ``ValueError``. Loading errors are those of ``_load_file``.
    """
    baseline = _files_by_pass(baseline_files)
    target = _files_by_pass(target_files)
    shared = sorted(baseline.keys() & target.keys())
    return [(_load_file(baseline[number]), _load_file(target[number])) for number in shared]


def unpaired_passes(baseline_files: list[Path], target_files: list[Path]) -> list[int]:
    """Pass numbers with a file on one side only. ``load_passes`` leaves those files unread."""
    return sorted(_files_by_pass(baseline_files).keys() ^ _files_by_pass(target_files).keys())


def _files_by_pass(paths: list[Path]) -> dict[int, Path]:
    by_pass: dict[int, Path] = {}
    for path in paths:
        match = PASS_NUMBER.search(path.name)
        if match is None:
            raise ValueError(f"{path}: file name does not end in -<pass number>.json")
        number = int(match.group(1))
        if number in by_pass:
            raise ValueError(f"{path}: pass {number} already has {by_pass[number]}")
        by_pass[number] = path
    return by_pass


def _load_file(path: Path) -> Rounds:
    """Per-round timings (``stats.data``) of each benchmark in one ``--benchmark-json`` file.

    A missing file raises ``FileNotFoundError``; a file that is not valid JSON, or has a benchmark
    without a ``fullname`` or without numeric round data, raises ``ValueError`` naming the file.
    """
    try:
        benchmarks = json.loads(path.read_text())["benchmarks"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not a pytest-benchmark JSON file ({exc!r})") from exc
    rounds: Rounds = {}
    for bench in benchmarks:
        name, values = _bench_rounds(path, bench)
        rounds.setdefault(name, []).extend(values)
    return rounds


def _bench_rounds(path: Path, bench: Any) -> tuple[str, list[float]]:
    """``(fullname, round timings)`` of one ``benchmarks`` entry; ``ValueError`` naming ``path`` when malformed."""
    name = bench.get("fullname") if isinstance(bench, dict) else None
    if not isinstance(name, str) or not name:
        raise ValueError(f"{path}: benchmark entry without a fullname")
    stats = bench.get("stats")
    data = stats.get("data") if isinstance(stats, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: benchmark {name} has no stats.data (run with --benchmark-json)")
    try:
        values = [float(value) for value in data]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: benchmark {name} has non-numeric rounds ({exc!r})") from exc
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError(f"{path}: benchmark {name} has a round that is not a positive finite time")
    return name, values


@dataclass(frozen=True)
class Comparison:
    """Median timing of one benchmark on each side; ``None`` when that side did not run it.

    For a row not built from passes, ``pass_ratios`` is ``None`` and the ratio is target median over baseline
    median whatever average is asked for.

    A row built from passes holds one ratio (target median over baseline median) for each pass that ran the
    benchmark on both sides. Its ``ratio`` is their lower median, so "regression" needs more than half of those
    passes over ``REGRESSION_RATIO`` (both of two, two of three). "speedup" uses their upper median, so it needs
    more than half of the passes under ``SPEEDUP_RATIO``. One odd pass decides neither. With no such pass the
    ratio is ``None`` and the status is "missing", even when both medians are set.
    """

    name: str
    baseline_median: float | None
    target_median: float | None
    pass_ratios: tuple[float, ...] | None = None

    def ratio_by(self, average: Callable[[Sequence[float]], float]) -> float | None:
        """``average`` of the per-pass ratios, or the ratio of the medians for a row not built from passes."""
        if self.pass_ratios is not None:
            return average(self.pass_ratios) if self.pass_ratios else None
        if self.baseline_median is None or self.target_median is None:
            return None
        return self.target_median / self.baseline_median

    @property
    def ratio(self) -> float | None:
        return self.ratio_by(statistics.median_low)

    @property
    def status(self) -> Status:
        ratio = self.ratio
        if ratio is None:
            return "missing"
        if ratio > REGRESSION_RATIO:
            return "regression"
        upper = self.ratio_by(statistics.median_high)
        if upper is not None and upper < SPEEDUP_RATIO:
            return "speedup"
        return "ok"

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "baseline_median": self.baseline_median,
            "target_median": self.target_median,
            "pass_ratios": None if self.pass_ratios is None else list(self.pass_ratios),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Comparison:
        pass_ratios = d.get("pass_ratios")
        return cls(
            name=d["name"],
            baseline_median=d["baseline_median"],
            target_median=d["target_median"],
            pass_ratios=None if pass_ratios is None else tuple(pass_ratios),
        )


def _median(rounds: list[float] | None) -> float | None:
    return statistics.median(rounds) if rounds else None


def compare(baseline: Rounds, target: Rounds) -> list[Comparison]:
    """One row per benchmark that ran on either side, sorted by name."""
    return [
        Comparison(name, _median(baseline.get(name)), _median(target.get(name)))
        for name in sorted(baseline.keys() | target.keys())
    ]


def compare_passes(passes: list[tuple[Rounds, Rounds]]) -> list[Comparison]:
    """``compare`` over the rounds of every pass pooled, with each row's per-pass ratios attached."""
    rows = compare(_pool(base for base, _ in passes), _pool(target for _, target in passes))
    return [replace(row, pass_ratios=_pass_ratios(row.name, passes)) for row in rows]


def _pool(sides: Iterable[Rounds]) -> Rounds:
    pooled: Rounds = {}
    for rounds in sides:
        for name, values in rounds.items():
            pooled.setdefault(name, []).extend(values)
    return pooled


def _pass_ratios(name: str, passes: list[tuple[Rounds, Rounds]]) -> tuple[float, ...]:
    return tuple(
        statistics.median(target[name]) / statistics.median(base[name])
        for base, target in passes
        if name in base and name in target
    )


def regressions(comparisons: Iterable[Comparison]) -> list[str]:
    """Full pytest node ids of the benchmarks that regressed."""
    return [row.name for row in comparisons if row.status == "regression"]


def to_confirm(comparisons: Iterable[Comparison]) -> list[str]:
    """Full pytest node ids whose median per-pass ratio is over ``REGRESSION_RATIO``.

    This is looser than ``regressions``: the median is never below the lower median, so every regression is
    listed. With two passes the median is their average, so one slow pass is rerun only when it is slow enough
    to outweigh the other.
    """
    return [row.name for row in comparisons if (row.ratio_by(statistics.median) or 0.0) > REGRESSION_RATIO]
