"""Shared state for the support-ticket triage agent.

The graph is a LangGraph ``StateGraph`` over :class:`AgentState`. Every
node reads what it needs from the state and returns a partial update;
LangGraph merges the updates. ``messages`` uses the ``add_messages``
reducer, so the conversation history accumulates across turns and is
persisted by the checkpointer — that is the agent's memory.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from .shopdata import normalize_order_id

# The five things a support ticket can be. Triage must pick exactly one.
INTENTS = (
    "order_status",
    "return_refund",
    "product_question",
    "complaint",
    "out_of_scope",
)

URGENCIES = ("low", "normal", "high")


class TriageResult(BaseModel):
    """Structured output of the triage node.

    The LLM answers with this schema (never free text), so routing is a
    deterministic function of these three fields — see ``graph.py``.
    """

    intent: Literal[
        "order_status",
        "return_refund",
        "product_question",
        "complaint",
        "out_of_scope",
    ] = Field(description="What the customer is asking about.")
    urgency: Literal["low", "normal", "high"] = Field(
        description="'high' when the customer is angry, threatening a "
        "chargeback, or asking for a manager."
    )
    order_id: str | None = Field(
        default=None,
        description="Order number mentioned in the ticket or the recent "
        "conversation history, e.g. '1002'. Null when there is none.",
    )
    reason: str = Field(description="One sentence: why this intent.")

    @field_validator("order_id")
    @classmethod
    def order_id_is_canonical(cls, value: str | None) -> str | None:
        # The triage prompt shows '#1002' as the example while this
        # schema asks for '1002', so the model may return either --
        # plus padding or leading zeros. Canonicalize at the schema
        # boundary so state, the handoff packet and the not-found
        # draft ("Order #...") never carry a raw '#1002' (which
        # rendered as '##1002'), and a blank id means no id.
        return normalize_order_id(value)


class PolicySnippet(TypedDict):
    source: str
    chunk: int
    text: str
    score: float


class AgentState(TypedDict, total=False):
    """Everything the graph knows while handling one ticket/turn."""

    messages: Annotated[list[BaseMessage], add_messages]
    ticket: str
    intent: str
    urgency: str
    order_id: str | None
    # The order record from the deterministic lookup (never from the LLM).
    order: dict[str, Any] | None
    # Policy chunks retrieved for this turn (BM25 over docs/).
    policy_snippets: list[PolicySnippet]
    # The reply the customer gets.
    draft: str
    # Result of the deterministic verification node.
    verification: dict[str, Any]
    # How many times the draft failed verification and was retried.
    retries: int
    # True when the ticket was handed to a human.
    escalated: bool
    # Prompt-injection screen verdict (app/guardrail.py), set before
    # triage: blocked tickets never reach an LLM call, and the rule
    # name makes the block observable without logging ticket text.
    guardrail_blocked: bool
    guardrail_rule: str | None
    # True when the reply is a refusal of an out-of-scope ticket.
    # Structured, so clients/eval never parse the reply text to tell
    # a refusal from an answer (same contract as the sibling repos).
    refused: bool
    # Human handoff summary, only when escalated.
    handoff: dict[str, Any] | None
    # Last routing decision, for observability (e.g. "triage:order_status").
    route: str
