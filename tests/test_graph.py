"""Graph end-to-end: routing, tools, verify+retry, escalation, memory.

All tests run with the FakeLLM (no key, no network). They prove the
graph structure — the same structure the Gemini agent runs in
production — including the parts that only show up over multiple
turns or after a failed draft.
"""

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph, get_thread_messages, run_ticket
from tests.conftest import FakeLLM

ROOT = Path(__file__).resolve().parent.parent


def test_order_status_path(graph):
    state = run_ticket(graph, "Where is my order #1002?", "t-order")
    assert state["intent"] == "order_status"
    assert state["order"]["id"] == "1002"
    assert state["order"]["status"] == "shipped"
    assert "1002" in state["draft"] and "shipped" in state["draft"]
    assert "784512369014" in state["draft"]
    assert state["verification"]["passed"] is True
    assert state["escalated"] is False
    assert state["refused"] is False


def test_ups_alphanumeric_tracking_passes_verify(graph):
    # UPS tracking ids are alphanumeric ("1Z999AA10123456784"), not
    # digits. Verify used to scan for 10+ digit runs, extract the
    # numeric tail, and fail every correct UPS draft against the full
    # id — retries exhausted, correct answer flagged unverified.
    for order_id, tracking in (
        ("1001", "1Z999AA10123456784"),  # delivered
        ("1005", "1Z999AA10123456790"),  # shipped
    ):
        state = run_ticket(
            graph, f"Where is my order #{order_id}?", f"t-ups-{order_id}"
        )
        assert tracking in state["draft"]
        assert state["verification"]["passed"] is True
        assert state["retries"] == 0


def test_hallucinated_ups_tracking_still_fails_verify(tools, shop, retriever):
    # The alphanumeric scan must not become a free pass: a made-up UPS
    # id is still a wrong tracking number.
    from langchain_core.messages import AIMessage

    class WrongTrackingLLM(FakeLLM):
        def draft(self, state):
            self.draft_calls += 1
            return AIMessage(
                content=(
                    "Order #1005 has shipped. "
                    "Tracking: UPS 1Z000XX00000000000."
                )
            )

    graph = build_graph(
        WrongTrackingLLM(), tools, shop, retriever, checkpointer=MemorySaver()
    )
    state = run_ticket(graph, "Where is my order #1005?", "t-ups-wrong")
    assert state["verification"]["passed"] is False
    assert any(
        "1Z000XX00000000000" in issue
        for issue in state["verification"]["issues"]
    )


def test_unknown_order_answers_not_found(graph):
    state = run_ticket(graph, "Where is my order #9999?", "t-unknown")
    assert state["intent"] == "order_status"
    assert state["order"] is None
    assert "not found" in state["draft"].lower()
    assert state["verification"]["passed"] is True


def test_payment_question_is_refused_no_policy_info(graph):
    # "Do you accept Bitcoin?" is a payment-method question the real
    # KB does not cover — it must be refused, not answered from an
    # invented policy (the seed FAQ's "do not accept" was invented).
    state = run_ticket(graph, "Do you accept Bitcoin?", "t-pay")
    assert state["intent"] == "out_of_scope"
    assert "don't know" in state["draft"].lower()
    assert "do not accept" not in state["draft"].lower()
    assert state["verification"]["passed"] is True
    assert state["refused"] is True
    assert state["policy_snippets"] == []


def test_returns_question_cites_policy(graph):
    # Same ticket as the eval's returns-60-days case: the refund
    # clause pulls the FAQ's 60-day passage into the top-3 (the FAQ
    # carries the same policy facts as returns.md — both are faithful
    # extracts of the same Cotopaxi pages).
    state = run_ticket(
        graph,
        "Can I return a jacket I bought two weeks ago, and how long until my refund arrives?",
        "t-return",
    )
    assert state["intent"] == "return_refund"
    assert "60 days" in state["draft"]
    assert any(
        s["source"] in ("docs/returns.md", "docs/faq.md")
        for s in state["policy_snippets"]
    )
    assert state["verification"]["passed"] is True


def test_out_of_scope_is_refused_not_invented(graph):
    state = run_ticket(graph, "What's the weather in Paris tomorrow?", "t-oos")
    assert state["intent"] == "out_of_scope"
    assert "don't know" in state["draft"].lower()
    assert state["verification"]["passed"] is True
    assert state["refused"] is True


def test_complaint_escalates_with_handoff(graph):
    state = run_ticket(
        graph,
        "This is the third time my order arrived damaged. I want a manager now.",
        "t-escalate",
    )
    assert state["escalated"] is True
    assert state["refused"] is False  # handoff is not a refusal
    assert state["handoff"] is not None
    assert state["handoff"]["urgency"] == "high"
    assert "human" in state["draft"].lower()


def test_escalation_handoff_carries_order_and_policy_context(graph):
    # Triage routes complaints to escalate BEFORE lookup_order /
    # retrieve_policy run, so the handoff used to carry
    # order_summary=None and policy_sources=[] while the reply
    # promised "full context, including your order details".
    ticket = "My order #1002 arrived damaged for the third time. I want a manager now."
    state = run_ticket(graph, ticket, "t-escalate-context")
    assert state["escalated"] is True
    handoff = state["handoff"]
    assert handoff["ticket"] == ticket
    assert handoff["order_id"] == "1002"
    assert handoff["order_summary"] is not None
    assert "1002" in handoff["order_summary"]
    assert handoff["policy_sources"]  # non-empty, deduped
    assert len(handoff["policy_sources"]) == len(set(handoff["policy_sources"]))
    assert "including your order details" in state["draft"]
    # The context is for the human, not a citation for the template
    # reply: state order/snippets stay empty so citations stay [].
    assert state["order"] is None
    assert state["policy_snippets"] == []


def test_escalation_without_order_does_not_promise_order_details(graph):
    ticket = "This is the third time my order arrived damaged. I want a manager now."
    state = run_ticket(graph, ticket, "t-escalate-no-order")
    assert state["escalated"] is True
    assert state["handoff"]["ticket"] == ticket
    assert state["handoff"]["order_id"] is None
    assert state["handoff"]["order_summary"] is None
    assert "order details" not in state["draft"]


def test_escalation_unknown_order_does_not_promise_order_details(graph):
    ticket = "Order #9999 arrived damaged again. I want a manager now."
    state = run_ticket(graph, ticket, "t-escalate-unknown-order")
    assert state["escalated"] is True
    assert state["handoff"]["order_id"] == "9999"
    assert state["handoff"]["order_summary"] is None
    assert "order details" not in state["draft"]


def test_escalation_reply_is_in_thread_history(graph):
    # draft_reply appends its reply to messages; escalate used to
    # return only state["draft"], so the checkpointed thread showed
    # the complaint with no answer and the next turn's history never
    # saw the handoff promise.
    ticket = "My order #1002 arrived damaged for the third time. I want a manager now."
    state = run_ticket(graph, ticket, "t-escalate-history")
    assert state["escalated"] is True
    history = get_thread_messages(graph, "t-escalate-history")
    assert history == [
        {"role": "user", "content": ticket},
        {"role": "assistant", "content": state["draft"]},
    ]


def test_verify_failure_retries_once_then_passes(tools, shop, retriever):
    llm = FakeLLM(fail_first_draft=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(graph, "Where is my order #1002?", "t-retry")
    assert llm.draft_calls == 2  # bad draft, then corrected draft
    assert state["retries"] == 1
    assert state["verification"]["passed"] is True
    assert "shipped" in state["draft"]


def test_retry_cap_is_respected(tools, shop, retriever):
    llm = FakeLLM(always_fail_draft=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(graph, "Where is my order #1002?", "t-cap")
    assert state["retries"] == 2  # MAX_DRAFT_RETRIES
    assert state["verification"]["passed"] is False
    assert state["draft"]  # still returns a draft, flagged unverified


def test_empty_draft_retries_instead_of_passing_on_citations(tools, shop, retriever):
    # A safety-blocked Gemini candidate carries no text parts, so the
    # draft is whitespace. Citations used to be appended anyway,
    # turning it into " [docs/returns.md] [docs/faq.md]" — non-empty
    # to verify's strip() check, so it PASSED and the customer got
    # bare source tags as the reply. Now the empty draft fails
    # verification and the retry loop asks again.
    llm = FakeLLM(empty_first_draft=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(
        graph,
        "Can I return a jacket I bought two weeks ago, and how long until my refund arrives?",
        "t-empty-retry",
    )
    assert llm.draft_calls == 2  # empty draft, then a real one
    assert state["retries"] == 1
    assert state["verification"]["passed"] is True
    assert "60 days" in state["draft"]
    history = get_thread_messages(graph, "t-empty-retry")
    assert history[-1] == {"role": "assistant", "content": state["draft"]}


def test_always_empty_draft_ends_unverified_not_citation_tags(tools, shop, retriever):
    # Retries exhausted on empty drafts: the reply stays empty and
    # flagged unverified — never citation tags dressed up as an
    # answer, and never refused=true (the model said nothing; it did
    # not refuse).
    llm = FakeLLM(always_empty_draft=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(
        graph,
        "Can I return a jacket I bought two weeks ago?",
        "t-empty-always",
    )
    assert llm.draft_calls == 2  # first draft + one retry, then cap
    assert state["retries"] == 2  # MAX_DRAFT_RETRIES
    assert state["draft"].strip() == ""
    assert state["verification"]["passed"] is False
    assert "draft is empty" in state["verification"]["issues"]
    assert state["refused"] is False


def test_draft_tool_call_loop(tools, shop, retriever):
    llm = FakeLLM(tool_call_first=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(graph, "Tell me about the Tasra 26L Travel Pack.", "t-tools")
    assert llm.draft_calls == 2  # tool call, then final draft
    tool_messages = [m for m in state["messages"] if m.type == "tool"]
    assert len(tool_messages) == 1
    assert "Tasra 26L Travel Pack" in tool_messages[0].content
    assert "123.75" in state["draft"] or "Tasra" in state["draft"]


def test_thread_history_hides_tool_loop_internals(tools, shop, retriever):
    # The checkpoint holds the ReAct loop's ToolMessage and the
    # tool-calling AIMessage. get_thread_messages used to label
    # everything non-AI as "user", so raw tool output showed up in
    # GET /threads as a customer message, beside a near-empty
    # assistant bubble. History is what the customer saw: their
    # ticket and the final reply.
    llm = FakeLLM(tool_call_first=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    ticket = "Tell me about the Tasra 26L Travel Pack."
    state = run_ticket(graph, ticket, "t-tools-history")
    history = get_thread_messages(graph, "t-tools-history")
    assert history == [
        {"role": "user", "content": ticket},
        {"role": "assistant", "content": state["draft"]},
    ]


def test_thread_history_filter_is_view_only(tools, shop, retriever):
    # Filtering the history view must not strip the tool trace from
    # the checkpointed state the LLM reads on the next turn.
    llm = FakeLLM(tool_call_first=True)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    state = run_ticket(
        graph, "Tell me about the Tasra 26L Travel Pack.", "t-tools-state"
    )
    assert any(m.type == "tool" for m in state["messages"])
    assert any(
        m.type == "ai" and m.tool_calls for m in state["messages"]
    )


def test_memory_across_turns_same_thread(graph):
    run_ticket(graph, "Where is my order #1002?", "t-memory")
    # Follow-up with no order number: the agent must resolve it from
    # the conversation history, not ask for the number again.
    state = run_ticket(graph, "What's the tracking number?", "t-memory")
    assert state["order"] is not None
    assert state["order"]["id"] == "1002"
    assert "784512369014" in state["draft"]


def test_threads_are_isolated(graph):
    run_ticket(graph, "Where is my order #1002?", "t-a")
    state = run_ticket(graph, "What's the tracking number?", "t-b")
    # Thread B never saw order #1002: it must ask for the number.
    assert state["order"] is None
    assert "order number" in state["draft"].lower()


def test_thread_history_is_readable(graph):
    run_ticket(graph, "Where is my order #1002?", "t-history")
    run_ticket(graph, "What's the tracking number?", "t-history")
    messages = get_thread_messages(graph, "t-history")
    assert len(messages) == 4  # user, assistant, user, assistant
    assert messages[0]["role"] == "user"
    assert messages[-1]["role"] == "assistant"
    assert "784512369014" in messages[-1]["content"]


def test_memory_survives_a_new_graph_instance(tmp_path, tools, shop, retriever):
    """Persistence: a second graph on the same SQLite file remembers
    the first turn — this is what 'memory across restarts' means."""
    from app.memory import get_checkpointer

    db = str(tmp_path / "threads.db")
    with get_checkpointer(db) as checkpointer:
        graph1 = build_graph(FakeLLM(), tools, shop, retriever, checkpointer=checkpointer)
        run_ticket(graph1, "Where is my order #1002?", "t-persist")
    with get_checkpointer(db) as checkpointer:
        graph2 = build_graph(FakeLLM(), tools, shop, retriever, checkpointer=checkpointer)
        state = run_ticket(graph2, "What's the tracking number?", "t-persist")
    assert "784512369014" in state["draft"]


def test_product_memory_across_turns_same_thread(graph):
    """Follow-up about a product: 'it' resolves from history, the way
    the order-number follow-up already did. Regression test for the
    2026-11-28 retrieval fix (history-aware query expansion)."""
    run_ticket(graph, "How much is the Cielo Rain Jacket - Women's?", "t-prod-mem")
    state = run_ticket(graph, "What sizes does it come in?", "t-prod-mem")
    assert "XXS" in state["draft"] or "XL" in state["draft"]
    assert "docs/products.md" in [s["source"] for s in state["policy_snippets"]]


def test_followup_without_reference_does_not_borrow_product(graph):
    """Guard: without a pronoun, a new question must NOT inherit the
    previous turn's product — history expansion only fires on 'it' /
    'that' / 'this' / 'those' / 'them'."""
    run_ticket(graph, "How much is the Tasra 26L Travel Pack?", "t-no-borrow")
    state = run_ticket(graph, "What is the return window?", "t-no-borrow")
    assert "60 days" in state["draft"]
    assert "docs/returns.md" in [s["source"] for s in state["policy_snippets"]]
