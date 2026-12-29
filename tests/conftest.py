"""Shared fixtures: a stub LLM so the whole suite runs without a key.

``FakeLLM`` implements the same :class:`AgentLLM` protocol as the
Gemini implementation, but deterministically:
- triage: the real keyword rules from ``app.llm``.
- draft: the real keyword templates, unless a failure mode is set:
  - ``fail_first_draft``: the first draft is deliberately wrong
    (no order id, no status) so the verify node fails once and the
    graph retries — proves the retry loop.
  - ``always_fail_draft``: every draft is wrong — proves the retry
    cap (max 2) is respected.
  - ``tool_call_first``: the first draft asks the agent to call
    ``get_product_info`` — proves the ReAct loop (draft -> tools ->
    draft) works.
  - ``empty_first_draft`` / ``always_empty_draft``: the draft carries
    no text at all, like a safety-blocked Gemini candidate — proves
    an empty draft fails verification and retries instead of being
    dressed up with citation tags and passing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import MemorySaver

import main as app_main
from app.graph import build_graph
from app.llm import keyword_draft, keyword_triage
from app.retriever import BM25Retriever, chunk_documents, load_documents
from app.shopdata import ShopData
from app.state import AgentState, TriageResult
from app.tools import make_tools

ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    """Deterministic stand-in for the LLM (see module docstring)."""

    def __init__(
        self,
        fail_first_draft: bool = False,
        always_fail_draft: bool = False,
        tool_call_first: bool = False,
        empty_first_draft: bool = False,
        always_empty_draft: bool = False,
    ) -> None:
        self.fail_first_draft = fail_first_draft
        self.always_fail_draft = always_fail_draft
        self.tool_call_first = tool_call_first
        self.empty_first_draft = empty_first_draft
        self.always_empty_draft = always_empty_draft
        self.draft_calls = 0
        self.triage_calls = 0

    def triage(self, text: str, history: list[BaseMessage]) -> TriageResult:
        self.triage_calls += 1
        return keyword_triage(text, history)

    def draft(self, state: AgentState) -> AIMessage:
        self.draft_calls += 1
        if self.tool_call_first and self.draft_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_product_info",
                        "args": {"query": "Tasra 26L Travel Pack"},
                        "id": "call_test_1",
                        "type": "tool_call",
                    }
                ],
            )
        if self.always_empty_draft or (
            self.empty_first_draft and self.draft_calls == 1
        ):
            return AIMessage(content="   ")
        if self.always_fail_draft:
            return AIMessage(content="Your order is on its way.")
        if self.fail_first_draft and self.draft_calls == 1:
            return AIMessage(content="Your order is on its way.")
        return keyword_draft(state)


@pytest.fixture()
def shop() -> ShopData:
    return ShopData(ROOT / "data")


@pytest.fixture()
def retriever() -> BM25Retriever:
    return BM25Retriever(chunk_documents(load_documents(ROOT / "docs")))


@pytest.fixture()
def tools(shop: ShopData, retriever: BM25Retriever) -> list:
    return make_tools(shop, retriever)


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture()
def graph(fake_llm: FakeLLM, tools: list, shop: ShopData, retriever: BM25Retriever):
    """Compiled graph with an in-memory checkpointer."""
    return build_graph(fake_llm, tools, shop, retriever, checkpointer=MemorySaver())


@pytest.fixture()
def api_client(graph, shop: ShopData, retriever: BM25Retriever):
    """TestClient with the fake agent wired in.

    Plain ``TestClient(...)`` (no ``with``) so the lifespan handler
    does NOT run — the fixture's graph is the agent under test.
    """
    from fastapi.testclient import TestClient

    app_main._agent = graph
    app_main._agent_mode = "keyword"
    app_main._shop = shop
    app_main._retriever = retriever
    client = TestClient(app_main.app)
    yield client
    client.close()
    app_main._agent = None
    app_main._agent_mode = "keyword"
    app_main._shop = None
    app_main._retriever = None
