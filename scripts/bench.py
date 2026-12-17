"""Latency bench: per-ticket wall time of the deterministic offline path.

Usage:
    python scripts/bench.py                # 5 passes over the 28 eval tickets
    python scripts/bench.py --passes 10 --json results/bench.json

What this measures: the parts this repo owns — triage rules, routing,
order lookup, BM25 + heading-rerank retrieval, draft templates, and
deterministic verification — running the keyword agent in-process, no
API key, no network. A follow-up turn counts as its own ticket (it is
a separate graph run in production too).

What it does NOT measure: live Gemini latency or cost per ticket.
Those depend on the provider and quota, and stay "not measured" in
the README until a live run is recorded. Numbers here are also
machine-dependent: treat them as order-of-magnitude for the
deterministic overhead an LLM call would sit on top of, not as a
benchmark claim.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


def percentile(samples_ms: list[float], pct: float) -> float:
    """Nearest-rank percentile: the smallest sample at or above pct%.

    Nearest-rank (not interpolation) so every reported number is a
    latency a real ticket actually had. Empty input is a caller bug.
    """
    if not samples_ms:
        raise ValueError("percentile of no samples")
    if not 0 < pct <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct}")
    ordered = sorted(samples_ms)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]


def summarize(samples_ms: list[float]) -> dict:
    """Median / p95 / max / mean / throughput for one bench run."""
    if not samples_ms:
        raise ValueError("summarize of no samples")
    total_s = sum(samples_ms) / 1000
    return {
        "tickets": len(samples_ms),
        "median_ms": round(percentile(samples_ms, 50), 2),
        "p95_ms": round(percentile(samples_ms, 95), 2),
        "max_ms": round(max(samples_ms), 2),
        "mean_ms": round(sum(samples_ms) / len(samples_ms), 2),
        "tickets_per_second": round(len(samples_ms) / total_s, 1) if total_s else None,
    }


def time_passes(run_one: Callable[[str, str], object], tickets: Iterable[tuple[str, str | None]], passes: int) -> list[float]:
    """Time every ticket `passes` times; returns per-ticket ms samples.

    ``run_one(text, thread_id)`` runs one turn. Each pass uses fresh
    thread ids so checkpointed history from an earlier pass cannot
    leak into (or speed up) a later one; a follow-up reuses its
    ticket's thread, exactly like the eval.
    """
    tickets = list(tickets)
    samples: list[float] = []
    for _ in range(passes):
        for ticket, follow_up in tickets:
            thread_id = f"bench-{uuid.uuid4().hex[:8]}"
            for text in (ticket, follow_up):
                if text is None:
                    continue
                start = time.perf_counter()
                run_one(text, thread_id)
                samples.append((time.perf_counter() - start) * 1000)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=5, help="passes over the eval set (default 5)")
    parser.add_argument("--json", type=Path, default=None, help="also write the summary JSON here")
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be >= 1")

    from langgraph.checkpoint.memory import MemorySaver

    from app.graph import build_graph, run_ticket
    from app.llm import KeywordAgentLLM
    from app.retriever import BM25Retriever, chunk_documents, load_documents
    from app.shopdata import ShopData
    from app.tools import make_tools

    cases = json.loads((ROOT / "scripts" / "eval_cases.json").read_text())
    tickets = [(case["ticket"], case.get("follow_up")) for case in cases]

    shop = ShopData(ROOT / "data")
    retriever = BM25Retriever(chunk_documents(load_documents(ROOT / "docs")))
    tools = make_tools(shop, retriever)
    graph = build_graph(KeywordAgentLLM(), tools, shop, retriever, checkpointer=MemorySaver())

    # One untimed pass so import/JIT-style warmup costs land outside
    # the samples instead of inflating the first ticket.
    time_passes(lambda text, tid: run_ticket(graph, text, tid), tickets, passes=1)
    samples = time_passes(lambda text, tid: run_ticket(graph, text, tid), tickets, passes=args.passes)

    summary = {
        "mode": "offline keyword agent, in-process (no LLM call)",
        "eval_cases": len(cases),
        "passes": args.passes,
        **summarize(samples),
    }
    print(json.dumps(summary, indent=2))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
