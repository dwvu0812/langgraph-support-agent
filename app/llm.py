"""LLM access for the agent.

Two implementations behind one protocol:

- :class:`GeminiAgentLLM` — the real agent. Triage uses structured
  output (a Pydantic schema, never free text) and the draft uses the
  model's native tool calling. Model: ``gemini-3.5-flash-lite``.
- :class:`KeywordAgentLLM` — deterministic, no key, no network.
  Keyword triage + template drafts built from the facts the tools
  already fetched. Routing, tools, verification and memory all work
  the same; only the wording is templated. This is what runs when no
  ``GEMINI_API_KEY`` is set, and what the offline eval and the unit
  tests use.

The graph only ever talks to the :class:`AgentLLM` protocol, so
swapping the model (or stubbing it in tests) means changing one
constructor call, not the graph.
"""

from __future__ import annotations

import os
from typing import Any, Literal, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from .shopdata import extract_order_id, order_summary_text
from .state import AgentState, TriageResult

TRIAGE_SYSTEM = (
    "You triage customer support tickets for Cotopaxi, an "
    "online outdoor gear shop. Classify the ticket into exactly one "
    "intent:\n"
    "- order_status: asking where a SPECIFIC order is — the ticket "
    "mentions an order number, 'my order', or a tracking number — or "
    "when that order will arrive. A general question about shipping "
    "times with no order number is NOT order_status.\n"
    "- return_refund: return, refund, exchange, or cancel an order, "
    "including the cost or fee of returning something (return "
    "shipping fee) and how to start a return\n"
    "- product_question: price, availability, size, warranty, details of a "
    "product, shipping times, or any other shop-policy "
    "question without an order number\n"
    "- complaint: angry customer, damaged/faulty item, repeated failure, "
    "asking for a manager\n"
    "- out_of_scope: anything not about this shop (weather, news, "
    "general knowledge, small talk) — and payment-method questions "
    "(whether the shop accepts Bitcoin, cards, PayPal or crypto): the "
    "knowledge base contains no payment-method information, so those "
    "cannot be answered from the shop's documents and must be refused, "
    "never guessed.\n"
    "Urgency is 'high' when the customer is angry, threatens a "
    "chargeback, demands a manager, or says this happened before. "
    "Extract the order number when the ticket or the conversation "
    "history mentions one (e.g. '#1002', 'order 1002', or 'that order' "
    "referring to an order discussed earlier). Give a one-sentence reason."
)

DRAFT_SYSTEM = (
    "You are the support assistant for Cotopaxi, an online "
    "outdoor gear shop. Reply briefly, in English, as a helpful support "
    "agent.\n"
    "Rules:\n"
    "- Use ONLY the facts in the context below (order record, policy "
    "passages). Never invent a price, a delivery date, a tracking "
    "number, or availability.\n"
    "- If the context does not cover the question, say so plainly and "
    "point the customer to the contact form on cotopaxi.com — do not "
    "guess.\n"
    "- If you need a fact the context does not have, call a tool "
    "(lookup_order, search_policy, get_product_info) instead of guessing.\n"
    "- Keep the reply short: two or three sentences unless the customer "
    "asked for detail."
)


def extract_text(content: Any) -> str:
    """Plain text out of a message's content.

    Gemini 3.x models return ``content`` as a list of part dicts
    (``{'type': 'text', 'text': ...}`` plus signature parts), not a
    string — ``str()`` of that list leaks repr garbage and signatures
    into replies. Join the text parts; ignore everything else.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


class AgentLLM(Protocol):
    """What the graph needs from any language model."""

    def triage(self, text: str, history: list[BaseMessage]) -> TriageResult: ...

    def draft(self, state: AgentState) -> AIMessage: ...


class GeminiAgentLLM:
    """Real LLM via LangChain + Gemini (structured output + tool calls)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        tools: list | None = None,
        timeout: int = 60,
    ) -> None:
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._llm = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=0, timeout=timeout
        )
        self._tools = tools or []

    def triage(self, text: str, history: list[BaseMessage]) -> TriageResult:
        structured = self._llm.with_structured_output(TriageResult)
        messages: list[BaseMessage] = [SystemMessage(content=TRIAGE_SYSTEM)]
        messages.extend(history[-6:])
        messages.append(HumanMessage(content=f"Ticket to triage:\n{text}"))
        result = structured.invoke(messages)
        # LangChain types the call as dict | BaseModel; at runtime it
        # is a TriageResult, and a dict validates into one.
        if isinstance(result, TriageResult):
            return result
        return TriageResult.model_validate(result)

    def draft(self, state: AgentState) -> AIMessage:
        messages: list[BaseMessage] = [SystemMessage(content=self._draft_system(state))]
        messages.extend(state.get("messages", []))
        # Gemini rejects a request whose final turn is the model's own
        # message ("model prefilling"). After a failed verification the
        # history ends with the previous draft, so append a transient
        # user turn asking for a rewrite. It is only in this request —
        # it is never written to the conversation history.
        if messages and isinstance(messages[-1], AIMessage):
            messages.append(
                HumanMessage(content="Rewrite your reply now, fixing the issues above.")
            )
        llm = self._llm.bind_tools(self._tools) if self._tools else self._llm
        result = llm.invoke(messages)
        # Normalise content to plain text (see extract_text) but keep
        # the tool calls — the router needs them for the ReAct loop.
        if not isinstance(result, AIMessage):
            return AIMessage(content=str(result))
        return AIMessage(
            content=extract_text(result.content),
            tool_calls=getattr(result, "tool_calls", None) or [],
            additional_kwargs=getattr(result, "additional_kwargs", None) or {},
        )

    def _draft_system(self, state: AgentState) -> str:
        parts = [DRAFT_SYSTEM]
        order = state.get("order")
        if order:
            parts.append(
                "ORDER RECORD (source of truth — repeat these facts, "
                "do not invent others):\n" + order_summary_text(order)
            )
        snippets = state.get("policy_snippets") or []
        if snippets:
            parts.append(
                "POLICY DOCUMENTS:\n"
                + "\n\n".join(
                    f"[{s['source']}]\n{s['text']}" for s in snippets
                )
            )
        verification = state.get("verification") or {}
        issues = verification.get("issues") or []
        if issues:
            parts.append(
                "YOUR PREVIOUS DRAFT FAILED THESE CHECKS — fix them:\n- "
                + "\n- ".join(issues)
            )
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Deterministic fallback: keyword triage + template drafts. No key, no
# network. Used when no GEMINI_API_KEY is set and by the offline eval.
# ---------------------------------------------------------------------------

_HIGH_URGENCY = ("chargeback", "manager", "furious", "unacceptable", "third time", "again")
_COMPLAINT_WORDS = ("angry", "furious", "terrible", "worst", "broken", "damaged", "faulty", "manager", "chargeback", "complaint", "unacceptable", "disappointed")
# Payment-method questions are out of scope: the real Cotopaxi KB
# contains no payment-method information, so the agent cannot answer
# them from its sources and must refuse rather than invent a policy
# (the seed FAQ's "we do not accept Bitcoin" was invented). Checked
# before the product branch below, so "bitcoin"/"pay" never fall
# through to a policy answer built from unrelated passages.
_OUT_OF_SCOPE = ("weather", "president", "election", "stock price", "football", "recipe",
                 "bitcoin", "crypto", "paypal", "venmo", "apple pay", "visa", "mastercard",
                 "payment", "pay", "flight", "hotel", "airline")


def keyword_triage(text: str, history: list[BaseMessage]) -> TriageResult:
    """Rule-based triage. Good enough to route; the LLM version is
    smarter about phrasing, the rules are transparent about why."""
    lower = text.lower()
    history_text = " ".join(
        extract_text(m.content) for m in history if isinstance(m, HumanMessage)
    )
    order_id = extract_order_id(text) or extract_order_id(history_text)
    urgency: Literal["low", "normal", "high"] = (
        "high" if any(w in lower for w in _HIGH_URGENCY) else "normal"
    )
    if any(w in lower for w in _OUT_OF_SCOPE):
        return TriageResult(
            intent="out_of_scope", urgency="normal", order_id=None,
            reason="Question is not about the shop.",
        )
    if any(w in lower for w in _COMPLAINT_WORDS):
        return TriageResult(
            intent="complaint", urgency=urgency, order_id=order_id,
            reason="Customer is unhappy or reports a faulty item.",
        )
    if any(w in lower for w in ("return", "refund", "exchange", "cancel order", "cancel my order", "cancel #")):
        return TriageResult(
            intent="return_refund", urgency=urgency, order_id=order_id,
            reason="Question is about returning or refunding.",
        )
    if order_id is not None and any(
        w in lower for w in ("where", "track", "arrive", "deliver", "status", "order")
    ):
        return TriageResult(
            intent="order_status", urgency=urgency, order_id=order_id,
            reason="Customer asks about an order by number.",
        )
    if any(w in lower for w in ("price", "stock", "in stock", "size", "warranty", "pack", "jacket", "fleece", "hoodie", "vest", "beanie", "duffel", "suitcase", "shipping", "deliver")):
        return TriageResult(
            intent="product_question", urgency=urgency, order_id=order_id,
            reason="Question is about a product or shipping policy.",
        )
    return TriageResult(
        intent="product_question", urgency=urgency, order_id=order_id,
        reason="No clearer intent matched; defaulting to product/policy.",
    )


def keyword_draft(state: AgentState) -> AIMessage:
    """Template draft built from facts the tools already fetched.

    Deliberately boring: it repeats the order record or the top policy
    passage, or refuses when the question is out of scope. That is the
    point — a support agent must be correct before it is eloquent.
    """
    intent = state.get("intent", "")
    order = state.get("order")
    order_id = state.get("order_id")
    if intent == "out_of_scope":
        return AIMessage(
            content="I don't know — that is outside what I can help with "
            "for Cotopaxi. For anything about your order, our "
            "products, shipping or returns, ask me here, or contact "
            "Cotopaxi through the contact form on cotopaxi.com."
        )
    if intent == "order_status":
        if order is not None:
            return AIMessage(content=order_summary_text(order))
        if order_id:
            return AIMessage(
                content=f"Order #{order_id} was not found in our records. "
                "Please double-check the order number from your "
                "confirmation email, or contact Cotopaxi through the "
                "contact form on cotopaxi.com and we will look it up."
            )
        return AIMessage(
            content="Could you share your order number? It is in your "
            "confirmation email, for example 'order #1002'."
        )
    snippets = state.get("policy_snippets") or []
    if snippets:
        # Extractive answer from ALL retrieved passages (like the LLM
        # draft, which sees the same top-3): the fact may live in the
        # 2nd or 3rd passage, not necessarily the 1st.
        joined = "\n\n".join(
            f"[{s['source']}] {s['text']}" for s in snippets
        )
        return AIMessage(content=f"Based on our policy: {joined}")
    return AIMessage(
        content="I don't know — our documents do not cover that. Please "
        "contact Cotopaxi through the contact form on cotopaxi.com and "
        "a human will help within one business day."
    )


class KeywordAgentLLM:
    """Deterministic stand-in for :class:`AgentLLM` (no key needed)."""

    def triage(self, text: str, history: list[BaseMessage]) -> TriageResult:
        return keyword_triage(text, history)

    def draft(self, state: AgentState) -> AIMessage:
        return keyword_draft(state)


# ---------------------------------------------------------------------------
# Credential: read GEMINI_API_KEY from the environment. In this VM the
# Gemini connector can also supply an ``hsurr:`` surrogate — the eval
# script and the CLI fetch it via dynamic_credentials when no key is
# set, so the surrogate never has to be pasted anywhere. The surrogate
# is never printed or logged.
# ---------------------------------------------------------------------------


def load_gemini_key() -> str | None:
    """Return a Gemini API key/surrogate, or None when unavailable."""
    # Strip dashboard padding: a whitespace-only key is truthy and
    # would select gemini mode while every call fails auth.
    key = (os.getenv("GEMINI_API_KEY") or "").strip() or None
    if key:
        return key
    try:
        import sys

        sys.path.insert(
            0, "/opt/muse/skills/custom-connector-setup/bin"
        )
        from dynamic_credentials import dynamic_credential_entry

        entry = dynamic_credential_entry("custom.gemini")
        return entry.get("surrogate") or None
    except Exception:  # noqa: BLE001 - no connector in this environment
        return None


def make_llm(
    tools: list | None = None,
    model: str = "gemini-3.5-flash-lite",
    timeout: int = 60,
) -> tuple[AgentLLM, str]:
    """Build the best available LLM. Returns ``(llm, mode)`` where mode
    is ``'gemini'`` or ``'keyword'`` (deterministic fallback).

    ``model``/``timeout`` come from the caller's settings
    (``GEMINI_MODEL`` / ``LLM_TIMEOUT_SECONDS`` in the API service);
    the defaults keep the CLI and eval script on the previous values.
    """
    key = load_gemini_key()
    if key:
        return (
            GeminiAgentLLM(api_key=key, model=model, tools=tools, timeout=timeout),
            "gemini",
        )
    return KeywordAgentLLM(), "keyword"
