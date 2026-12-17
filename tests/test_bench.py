"""The latency bench: percentile math and per-ticket timing.

Hand-checked numbers, no graph needed — the bench's statistics must
be right before its README numbers mean anything.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "bench", Path(__file__).resolve().parent.parent / "scripts" / "bench.py"
)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def test_percentile_is_nearest_rank():
    samples = [10.0, 20.0, 30.0, 40.0]  # deliberately unsorted below
    assert bench.percentile([40.0, 10.0, 30.0, 20.0], 50) == 20.0
    assert bench.percentile(samples, 95) == 40.0
    assert bench.percentile(samples, 100) == 40.0
    assert bench.percentile([7.5], 50) == 7.5
    with pytest.raises(ValueError):
        bench.percentile([], 50)
    with pytest.raises(ValueError):
        bench.percentile(samples, 0)


def test_summarize_reports_median_p95_max_and_throughput():
    summary = bench.summarize([10.0] * 19 + [100.0])
    assert summary["tickets"] == 20
    assert summary["median_ms"] == 10.0
    assert summary["p95_ms"] == 10.0  # nearest-rank: 19th of 20
    assert summary["max_ms"] == 100.0
    assert summary["mean_ms"] == 14.5
    assert summary["tickets_per_second"] == round(20 / 0.29, 1)


def test_time_passes_counts_follow_up_as_its_own_ticket():
    seen: list[tuple[str, str]] = []
    tickets = [("where is my order?", "what is the tracking number?"), ("return policy?", None)]
    samples = bench.time_passes(lambda text, tid: seen.append((text, tid)), tickets, passes=2)
    # 3 turns per pass x 2 passes; follow-up shares its ticket's thread.
    assert len(samples) == 6
    assert seen[0][1] == seen[1][1]
    assert seen[0][1] != seen[3][1]  # fresh thread next pass
    assert all(sample >= 0 for sample in samples)
