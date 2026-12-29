"""The LangGraph agent: guardrail -> triage -> tools -> draft -> verify.

Nodes (8):
    guardrail       deterministic prompt-injection screen (no LLM);
                    blocked tickets end here with a plain refusal.
    triage          LLM structured output: intent + urgency + order id.
    lookup_order    deterministic order lookup (tool, no LLM).
    retrieve_policy deterministic BM25 retrieval over docs/ (tool, no LLM).
    draft_reply     LLM reply with tools bound (ReAct loop via ToolNode).
    tools           LangGraph ToolNode: executes the LLM's tool calls.
    verify_reply    deterministic checks on the draft (retry on failure).
    escalate        human handoff for angry / high-urgency tickets.

Conditional edges:
    guardrail     -> END (blocked) | triage
    triage        -> escalate | lookup_order | retrieve_policy | draft_reply
    draft_reply   -> tools (when the LLM called a tool) | verify_reply
    verify_reply  -> draft_reply (retry, max 2) | END

Memory: the graph is compiled with a checkpointer (SQLite in
production, in-memory in tests). Every turn is keyed by ``thread_id``,
so a follow-up in the same thread sees the full conversation history
and the order the customer asked about before — that is the proof the
agent remembers across turns.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, cast

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .guardrail import check_ticket
from .llm import AgentLLM, extract_text
from .retriever import BM25Retriever
from .shopdata import ShopData, extract_order_id, order_summary_text
from .state import AgentState, PolicySnippet

MAX_DRAFT_RETRIES = 2

# Words the draft must contain to prove it stated the order status.
_STATUS_WORDS: dict[str, list[str]] = {
    "processing": ["processing", "prepared", "preparing"],
    "shipped": ["shipped"],
    "out_for_delivery": ["out for delivery", "out-for-delivery"],
    "delivered": ["delivered"],
    "cancelled": ["cancelled", "canceled"],
}

# Phrases that count as a polite refusal for out-of-scope questions.
# "does not cover" is here because Gemini's natural refusal is "The
# provided context does not cover whether we accept Bitcoin" — without
# it the verify node rejected a correct refusal and retried twice.
_REFUSAL_MARKERS = (
    "don't know",
    "do not know",
    "don't have information",
    "do not have information",
    "don't have that information",
    "do not have that information",
    "not sure",
    "can't help",
    "cannot help",
    # The live model refuses out-of-scope tickets in its own words
    # ("I cannot answer that question…", "I cannot book flights") —
    # the verifier must recognise those as refusals, not failed drafts.
    "cannot answer",
    "can't answer",
    "cannot book",
    "not covered",
    "does not cover",
    "doesn't cover",
    "outside what i can help",
)

# Tracking numbers are not always digits: UPS ids are alphanumeric
# ("1Z999AA10123456784"). A digits-only scan extracted the numeric tail
# ("10123456784"), compared it against the full id, and failed every
# correct UPS draft — two wasted retries, then a correct answer shipped
# flagged unverified. Match the whole token instead: 10+ alphanumerics
# containing at least one digit (so long plain words never match).
_TRACKING_RE = re.compile(r"\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{10,}\b")


def is_refusal(intent: str, draft: str) -> bool:
    """A reply counts as refused only when triage routed the ticket
    out_of_scope AND the draft actually refuses. Intent alone would
    label a draft that answered anyway (verify failure, retries
    exhausted) as a refusal; marker words alone would label a normal
    answer that happens to say "not sure" as one."""
    return intent == "out_of_scope" and any(
        marker in draft.lower() for marker in _REFUSAL_MARKERS
    )


def build_graph(llm: AgentLLM, tools: list, shop: ShopData, retriever: BM25Retriever, checkpointer: Any = None):
    """Assemble the graph. ``llm`` follows the :class:`AgentLLM`
    protocol, so tests can pass a stub and production passes Gemini."""

    # -- nodes ---------------------------------------------------------

    # -- nodes --------------------------------------------------------

    def guardrail_node(state: AgentState) -> dict[str, Any]:
        # Screen before triage so an injection attempt costs zero
        # LLM calls and never enters retrieval or the draft prompt.
        # The refusal is a template built from no source, so it
        # carries no citations -- same contract as out-of-scope
        # refusals. It still goes into messages: the thread must
        # show the customer was answered, not silently dropped.
        result = check_ticket(state["ticket"])
        if not result.blocked:
            return {
                "guardrail_blocked": False,
                "guardrail_rule": None,
                "route": "guardrail:pass",
            }
        reply = (
            "Sorry, I can't help with that. I can help with Cotopaxi "
            "orders, returns, shipping, warranty and product questions."
        )
        return {
            "guardrail_blocked": True,
            "guardrail_rule": result.rule,
            "intent": "out_of_scope",
            "urgency": "normal",
            "order": None,
            "policy_snippets": [],
            "draft": reply,
            "messages": [AIMessage(content=reply)],
            "verification": {"passed": True, "issues": []},
            "refused": True,
            "route": f"guardrail:block:{result.rule}",
        }

    def triage_node(state: AgentState) -> dict[str, Any]:
        history = state.get("messages", [])[:-1]  # everything before this ticket
        result = llm.triage(state["ticket"], history)
        return {
            "intent": result.intent,
            "urgency": result.urgency,
            "order_id": result.order_id,
            "route": f"triage:{result.intent}/{result.urgency}",
        }

    def lookup_order_node(state: AgentState) -> dict[str, Any]:
        order_id = state.get("order_id") or extract_order_id(state["ticket"])
        order = shop.get_order(order_id) if order_id else None
        return {"order": order, "order_id": order_id, "route": "lookup_order"}

    # Intent-aware query expansion: the node knows WHY it is
    # retrieving, the raw ticket text does not always say it. A
    # return question ("Can I return a jacket...?") is dominated by
    # the rare noun ("jacket" pulls the product catalog above the
    # returns policy); adding the intent terms re-weights the query
    # toward the policy that answers it. This is query rewriting,
    # the standard fix for sparse retrieval on short queries — the
    # sibling repo covers the dense (embedding) leg instead.
    _INTENT_TERMS = {"return_refund": "return refund policy"}

    # Pronouns that mark a follow-up referring to something said
    # before ("What sizes does it come in?"). Only with one of these
    # — and only when the ticket itself names no product — is the
    # product from the conversation history added to the query.
    # Without it, a follow-up retrieves generic size advice instead
    # of the product the customer is asking about (the order-number
    # case already worked this way via triage; products did not).
    _FOLLOWUP_REFS = (" it ", " that ", " this ", " those ", " them ")

    def retrieve_policy_node(state: AgentState) -> dict[str, Any]:
        query = state["ticket"]
        extra = _INTENT_TERMS.get(state.get("intent", ""), "")
        if extra:
            query = f"{query} {extra}"
        if not shop.find_products(state["ticket"]):
            history = [
                m
                for m in state.get("messages", [])[:-1]
                if isinstance(m, HumanMessage)
            ]
            history_text = " ".join(extract_text(m.content) for m in history)
            prior = shop.find_products(history_text)
            ticket_padded = f" {state['ticket'].lower()} "
            if prior and any(ref in ticket_padded for ref in _FOLLOWUP_REFS):
                query = f"{query} {prior[0]['name']}"
        snippets = retriever.search(query, top_k=3)
        return {"policy_snippets": snippets, "route": "retrieve_policy"}

    # Sources the draft LLM fetched itself through the ReAct loop
    # (search_policy tool output, "[docs/x.md chunk N]\n<text>").
    # These are real citations too, but they only live in the tool
    # messages — fold them into policy_snippets so the API response
    # and the eval see the same citation list as the reply text.
    _TOOL_SNIPPET_RE = re.compile(r"\[([^\]]+\.md) chunk (\d+)\]\n")

    def _tool_snippets(messages: list) -> list[PolicySnippet]:
        out: list[PolicySnippet] = []
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            text = extract_text(message.content)
            for match in _TOOL_SNIPPET_RE.finditer(text):
                start = match.end()
                nxt = _TOOL_SNIPPET_RE.search(text, start)
                out.append(
                    {
                        "source": match.group(1),
                        "chunk": int(match.group(2)),
                        "text": text[start : nxt.start() if nxt else len(text)].strip(),
                        "score": 0.0,
                    }
                )
        return out

    def _append_citations(text: str, state: AgentState) -> str:
        """Citations are a system property, not something the LLM must
        remember: append every source the reply was built from
        (order record + retrieved passages) that is not already cited."""
        tags: list[str] = []
        order = state.get("order")
        if order is not None:
            tags.append(f"orders/{order['id']}")
        tags.extend(s["source"] for s in state.get("policy_snippets", []))
        seen: list[str] = []
        for tag in tags:
            if tag not in seen:
                seen.append(tag)
        missing = [f"[{t}]" for t in seen if f"[{t}]" not in text]
        return text + (" " + " ".join(missing) if missing else "")

    def draft_node(state: AgentState) -> dict[str, Any]:
        result = llm.draft(state)
        text = extract_text(result.content)
        # Merge tool-fetched passages into the citation list, then
        # cite everything the reply was built from, deterministically.
        # Exception: an out-of-scope refusal is built from NO source —
        # the passages the LLM fetched while looking (e.g. a warranty
        # chunk that happens to contain "accept" for a Bitcoin
        # question) do not support the refusal, so citing them would
        # mislead. Refusals carry no citations, in both modes.
        snippets = list(state.get("policy_snippets") or [])
        if state.get("intent") != "out_of_scope":
            have = {(s["source"], s["chunk"]) for s in snippets}
            for s in _tool_snippets(state.get("messages", [])):
                if (s["source"], s["chunk"]) not in have:
                    snippets.append(s)
                    have.add((s["source"], s["chunk"]))
            state_with_snippets = cast(
                AgentState, dict(state, policy_snippets=snippets)
            )
            # Never dress up a non-reply with citations. An empty
            # draft (a safety-blocked Gemini candidate carries no
            # text parts) became " [docs/returns.md]" once citations
            # were appended — non-empty to verify's strip() check, so
            # it passed verification and the customer got bare source
            # tags as the reply. A tool-calling draft is not the
            # reply either; its citations belong on the final draft
            # written after the tool results come back. Leaving both
            # untouched lets verify fail the empty draft ("draft is
            # empty") and the retry loop ask the model again.
            if text.strip() and not getattr(result, "tool_calls", None):
                text = _append_citations(text, state_with_snippets)
        else:
            snippets = []
        cited = AIMessage(
            content=text,
            tool_calls=getattr(result, "tool_calls", None) or [],
        )
        return {
            "draft": text,
            "messages": [cited],
            "policy_snippets": snippets,
            "refused": is_refusal(state.get("intent", ""), text),
        }

    def verify_node(state: AgentState) -> dict[str, Any]:
        draft = state.get("draft", "") or ""
        issues: list[str] = []
        order = state.get("order")
        if order is not None:
            if str(order["id"]) not in draft:
                issues.append(f"draft does not mention order #{order['id']}")
            status_words = _STATUS_WORDS.get(order.get("status", ""), [order.get("status", "")])
            if not any(w in draft.lower() for w in status_words):
                issues.append(
                    f"draft does not state the order status '{order.get('status')}'"
                )
            tracking = order.get("tracking_number")
            for number in _TRACKING_RE.findall(draft):
                if tracking and number.upper() != str(tracking).upper():
                    issues.append(
                        f"draft contains tracking number {number}, but the "
                        f"real one is {tracking}"
                    )
                elif not tracking:
                    issues.append(
                        f"draft contains a tracking number {number}, but "
                        "this order has no tracking number"
                    )
        if state.get("intent") == "out_of_scope" and not is_refusal(
            "out_of_scope", draft
        ):
            issues.append(
                "draft does not refuse or redirect an out-of-scope question"
            )
        if not draft.strip():
            issues.append("draft is empty")
        failed_before = state.get("retries", 0)
        return {
            "verification": {"passed": not issues, "issues": issues},
            "retries": failed_before + (0 if not issues else 1),
            "route": f"verify:{'pass' if not issues else 'fail'}",
        }

    def escalate_node(state: AgentState) -> dict[str, Any]:
        # Triage routes here BEFORE lookup_order / retrieve_policy, so
        # state["order"] and state["policy_snippets"] are still empty:
        # reading them made every handoff claim "full context" while
        # carrying order_summary=None and policy_sources=[]. Gather the
        # context deterministically here instead — same shop/retriever
        # the other nodes use, no LLM. It goes in the handoff packet
        # only, NOT back into state order/policy_snippets: citations
        # mean "sources the reply was built from", and the escalation
        # reply is a template built from no source (the eval's
        # complaint case pins citations == []).
        order_id = state.get("order_id") or extract_order_id(state["ticket"])
        order = state.get("order") or (
            shop.get_order(order_id) if order_id else None
        )
        snippets = state.get("policy_snippets") or retriever.search(
            state["ticket"], top_k=3
        )
        policy_sources: list[str] = []
        for snippet in snippets:
            if snippet["source"] not in policy_sources:
                policy_sources.append(snippet["source"])
        handoff = {
            "ticket": state["ticket"],
            "intent": state.get("intent"),
            "urgency": state.get("urgency"),
            "order_id": order_id,
            "order_summary": order_summary_text(order) if order else None,
            "policy_sources": policy_sources,
            "reason": "High urgency or complaint — needs a human.",
        }
        # Only promise order details when an order was actually found.
        context = (
            "the full context, including your order details"
            if order
            else "the full context of your ticket"
        )
        reply = (
            "Thanks for flagging this — I've passed your case to a human "
            f"agent with {context}. "
            "If this is urgent, contact Cotopaxi through the contact "
            "form on cotopaxi.com."
        )
        # Escalation is a handoff, not a refusal: refused stays False.
        # The reply goes into messages like every draft does —
        # otherwise the checkpointed thread shows the customer's
        # complaint with no answer, and the next turn's triage/draft
        # history never sees that a human handoff was promised.
        return {
            "escalated": True,
            "handoff": handoff,
            "draft": reply,
            "messages": [AIMessage(content=reply)],
            "refused": False,
            "order_id": order_id,
        }

    # -- routers (conditional edges) ------------------------------------

    # -- routers (conditional edges) ------------------------------------

    def route_after_guardrail(state: AgentState) -> str:
        return END if state.get("guardrail_blocked") else "triage"

    def route_after_triage(state: AgentState) -> str:
        if state.get("urgency") == "high" or state.get("intent") == "complaint":
            return "escalate"
        if state.get("intent") == "order_status":
            return "lookup_order"
        if state.get("intent") in ("return_refund", "product_question"):
            return "retrieve_policy"
        return "draft_reply"

    def route_after_draft(state: AgentState) -> str:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return "verify_reply"

    def route_after_verify(state: AgentState) -> str:
        verification = state.get("verification", {})
        if verification.get("passed"):
            return END
        if state.get("retries", 0) < MAX_DRAFT_RETRIES:
            return "draft_reply"
        return END

    # -- assembly -------------------------------------------------------

    builder = StateGraph(AgentState)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("triage", triage_node)
    builder.add_node("lookup_order", lookup_order_node)
    builder.add_node("retrieve_policy", retrieve_policy_node)
    builder.add_node("draft_reply", draft_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("verify_reply", verify_node)
    builder.add_node("escalate", escalate_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges("guardrail", route_after_guardrail)
    builder.add_conditional_edges("triage", route_after_triage)
    builder.add_edge("lookup_order", "draft_reply")
    builder.add_edge("retrieve_policy", "draft_reply")
    builder.add_conditional_edges("draft_reply", route_after_draft)
    builder.add_edge("tools", "draft_reply")
    builder.add_conditional_edges("verify_reply", route_after_verify)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=checkpointer)


def initial_state(ticket: str) -> dict[str, Any]:
    """Full initial state for one turn. Every key is set explicitly so
    a fresh thread never inherits a stale value from a previous turn."""
    return {
        "messages": [HumanMessage(content=ticket)],
        "ticket": ticket,
        "intent": "",
        "urgency": "normal",
        "order_id": None,
        "order": None,
        "policy_snippets": [],
        "draft": "",
        "verification": {},
        "retries": 0,
        "escalated": False,
        "guardrail_blocked": False,
        "guardrail_rule": None,
        "refused": False,
        "handoff": None,
        "route": "",
    }


def run_ticket(graph: Any, ticket: str, thread_id: str) -> dict[str, Any]:
    """Run one turn of the agent on ``thread_id`` and return the final
    state. Same ``thread_id`` = same conversation = memory."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(initial_state(ticket), config=config)


def stream_ticket(
    graph: Any, ticket: str, thread_id: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Run one turn, yielding ``(node, state_update)`` as each node
    finishes, then a final ``("__done__", final_state)``.

    A ticket can take two LLM calls plus a verify retry; a client that
    only gets the final reply sees a spinner for all of it. Streaming
    the node updates (triage routed it, order found, draft written,
    verified) lets the UI show real progress instead. The final state
    is read back from the checkpointer, so it is exactly what
    :func:`run_ticket` would have returned — same thread, same memory.
    """
    config = {"configurable": {"thread_id": thread_id}}
    for chunk in graph.stream(
        initial_state(ticket), config=config, stream_mode="updates"
    ):
        for node, update in chunk.items():
            yield node, update or {}
    yield "__done__", graph.get_state(config).values


def get_thread_messages(graph: Any, thread_id: str) -> list[dict[str, str]]:
    """Conversation history for a thread, as plain dicts.

    Only what the customer actually saw: their messages and the
    assistant's replies. The checkpoint also holds the ReAct loop's
    internals — ToolMessages (raw tool output) and the tool-calling
    AIMessages that requested them. Labelling everything that is not
    an AIMessage "user" put tool output in the history as if the
    customer had typed it, next to a near-empty assistant bubble.
    Filtering here is view-only: the internal state the LLM reads
    next turn still carries the full tool trace.
    """
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot.values:
        return []
    out: list[dict[str, str]] = []
    for message in snapshot.values.get("messages", []):
        if isinstance(message, HumanMessage):
            out.append({"role": "user", "content": extract_text(message.content)})
        elif isinstance(message, AIMessage) and not message.tool_calls:
            out.append(
                {"role": "assistant", "content": extract_text(message.content)}
            )
    return out
