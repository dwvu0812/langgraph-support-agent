"""CLI for the support-ticket triage agent.

Usage:
    python cli.py --ticket "Where is my order #1002?"
    python cli.py --ticket "What's the tracking number?" --thread <id>
    python cli.py --ticket "..." --thread-db ./threads.db --mode keyword

With GEMINI_API_KEY set (or the Gemini connector surrogate, fetched
automatically in this VM) the full LLM agent runs; without a key the
deterministic keyword agent runs instead.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

# NOTE on proxies: do NOT strip the proxy env vars here. In this VM
# the Gemini API is only reachable THROUGH the egress proxy — with the
# vars stripped the SDK's direct connection fails with
# "SSL: WRONG_VERSION_NUMBER" (verified 2026-11-28: stripped fails,
# with-proxy works instantly). An earlier version of this file stripped
# them; that was wrong and is removed.

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))

from app.graph import build_graph, run_ticket
from app.llm import AgentLLM, KeywordAgentLLM, make_llm
from app.memory import get_checkpointer
from app.retriever import BM25Retriever, chunk_documents, load_documents
from app.shopdata import ShopData
from app.tools import make_tools


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one ticket through the agent.")
    parser.add_argument("--ticket", required=True, help="Customer message.")
    parser.add_argument("--thread", default=None, help="Thread id (new one if omitted).")
    parser.add_argument("--thread-db", default="./threads.db")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--docs-dir", default="./docs")
    parser.add_argument(
        "--mode",
        choices=["auto", "gemini", "keyword"],
        default="auto",
        help="auto: Gemini when a key is available, else keyword fallback.",
    )
    args = parser.parse_args()

    shop = ShopData(args.data_dir)
    retriever = BM25Retriever(chunk_documents(load_documents(args.docs_dir)))
    tools = make_tools(shop, retriever)
    llm: AgentLLM
    if args.mode == "keyword":
        llm, mode = KeywordAgentLLM(), "keyword"
    else:
        llm, mode = make_llm(tools)
        if args.mode == "gemini" and mode != "gemini":
            print("ERROR: --mode gemini needs GEMINI_API_KEY.", file=sys.stderr)
            return 2

    thread_id = args.thread or str(uuid.uuid4())
    with get_checkpointer(args.thread_db) as checkpointer:
        graph = build_graph(llm, tools, shop, retriever, checkpointer=checkpointer)
        state = run_ticket(graph, args.ticket, thread_id)

    print(f"mode: {mode} | thread: {thread_id}")
    print(f"intent: {state.get('intent')} | urgency: {state.get('urgency')} | route: {state.get('route')}")
    print(f"escalated: {state.get('escalated')} | retries: {state.get('retries')} | verified: {(state.get('verification') or {}).get('passed')}")
    print(f"reply: {state.get('draft')}")
    if state.get("handoff"):
        print("handoff: " + json.dumps(state["handoff"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
