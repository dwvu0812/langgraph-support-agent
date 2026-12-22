"""Eval: 28 realistic support tickets, scored for real.

Usage:
    python scripts/eval.py                 # offline mode (keyword agent, no key)
    python scripts/eval.py --live          # live mode (Gemini agent, in-process)
    python scripts/eval.py --url http://localhost:8000   # live API mode
    python scripts/eval.py --min-pass 27                 # CI regression gate

Scoring (per case, 1 point each — all four must hold):
- the expected fact appears in the reply, AND
- the expected citation is present (order cases cite orders/<id>,
  policy cases cite the right doc; a null citation expects no
  citations at all), AND
- the triaged intent matches, AND
- the escalation flag matches.

Multi-turn cases have a ``follow_up``: the follow-up is sent in the
same thread and scored on its own expected fact (this is the memory
check — the agent must resolve "the tracking number" from the
earlier turn, not ask for the order number again).

Offline mode runs the deterministic keyword agent: it measures
routing + tools + retrieval + verification — the parts this repo
owns — without an API key. Live modes measure the full stack
including the LLM. The live in-process mode fetches the Gemini
surrogate from the connector when GEMINI_API_KEY is not set (never
printed or logged).

Exit code is 0 only when every case passes, unless ``--min-pass N``
sets a regression floor: then exit 0 requires at least N passes. CI
uses ``--min-pass 27`` (the measured offline score is 28/28 since the
16/12 heading rerank closed the last miss, ``del-dia-accent``; the
floor stays one below the measured score: CI red then means a real
regression, not one case churning as the eval set grows)
instead of ``continue-on-error``,
which would stay green even if the eval collapsed to 0/28.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

# NOTE on proxies: do NOT strip the proxy env vars here. In this VM
# the Gemini API is only reachable THROUGH the egress proxy — with the
# vars stripped the SDK's direct connection fails with
# "SSL: WRONG_VERSION_NUMBER" (verified 2026-11-28: stripped fails,
# with-proxy works instantly). The only proxy-related fix needed is in
# run_url below, where the eval's own httpx client sets trust_env=False
# because NO_PROXY contains bracketed IPv6 entries httpx cannot parse.

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


def _result_from_state(state, thread_id):
    citations = []
    order = state.get("order")
    if order is not None:
        citations.append(f"orders/{order['id']}")
    citations.extend(s["source"] for s in state.get("policy_snippets", []))
    return {
        "thread_id": thread_id,
        "reply": state.get("draft", ""),
        "intent": state.get("intent", ""),
        "escalated": bool(state.get("escalated")),
        "refused": bool(state.get("refused")),
        "citations": citations,
        "retries": int(state.get("retries", 0)),
        "verified": bool((state.get("verification") or {}).get("passed")),
        "mode": "live" if state.get("_live") else "offline",
    }


def run_offline(cases):
    from langgraph.checkpoint.memory import MemorySaver

    from app.graph import build_graph, run_ticket
    from app.llm import KeywordAgentLLM
    from app.retriever import BM25Retriever, chunk_documents, load_documents
    from app.shopdata import ShopData
    from app.tools import make_tools

    shop = ShopData(ROOT / "data")
    retriever = BM25Retriever(chunk_documents(load_documents(ROOT / "docs")))
    tools = make_tools(shop, retriever)
    graph = build_graph(KeywordAgentLLM(), tools, shop, retriever, checkpointer=MemorySaver())
    results = []
    for case in cases:
        thread_id = f"eval-{uuid.uuid4().hex[:8]}"
        state = run_ticket(graph, case["ticket"], thread_id)
        result = _result_from_state(state, thread_id)
        if case.get("follow_up"):
            state2 = run_ticket(graph, case["follow_up"], thread_id)
            result["follow_up_reply"] = state2.get("draft", "")
            result["follow_up_intent"] = state2.get("intent", "")
        results.append({"case": case, "result": result})
    return results


def run_live(cases):
    from langgraph.checkpoint.memory import MemorySaver

    from app.graph import build_graph, run_ticket
    from app.llm import make_llm
    from app.retriever import BM25Retriever, chunk_documents, load_documents
    from app.shopdata import ShopData
    from app.tools import make_tools

    shop = ShopData(ROOT / "data")
    retriever = BM25Retriever(chunk_documents(load_documents(ROOT / "docs")))
    tools = make_tools(shop, retriever)
    llm, mode = make_llm(tools)
    if mode != "gemini":
        print("ERROR: live mode needs GEMINI_API_KEY (or the Gemini connector).", file=sys.stderr)
        sys.exit(2)
    graph = build_graph(llm, tools, shop, retriever, checkpointer=MemorySaver())
    results = []
    for case in cases:
        thread_id = f"eval-{uuid.uuid4().hex[:8]}"
        try:
            state = run_ticket(graph, case["ticket"], thread_id)
            state["_live"] = True
            result = _result_from_state(state, thread_id)
            if case.get("follow_up"):
                state2 = run_ticket(graph, case["follow_up"], thread_id)
                result["follow_up_reply"] = state2.get("draft", "")
                result["follow_up_intent"] = state2.get("intent", "")
        except Exception as exc:  # noqa: BLE001 - one bad case must not kill the eval
            result = {
                "thread_id": thread_id,
                "reply": f"ERROR: {exc}",
                "intent": "",
                "escalated": False,
                "refused": False,
                "citations": [],
                "retries": 0,
                "verified": False,
                "mode": "live",
            }
        results.append({"case": case, "result": result})
    return results


def run_url(cases, base_url: str):
    import httpx

    results = []
    # trust_env=False: never let the VM's proxy env vars near the client.
    with httpx.Client(base_url=base_url, timeout=120, trust_env=False) as client:
        for case in cases:
            resp = client.post("/tickets", json={"ticket": case["ticket"]})
            resp.raise_for_status()
            body = resp.json()
            result = {
                "thread_id": body["thread_id"],
                "reply": body["reply"],
                "intent": body["intent"],
                "escalated": body["escalated"],
                "refused": body.get("refused", False),
                "citations": [c["source"] for c in body.get("citations", [])],
                "retries": body.get("retries", 0),
                "verified": body.get("verified", False),
                "mode": body.get("mode", "?"),
            }
            if case.get("follow_up"):
                resp2 = client.post(
                    "/chat",
                    json={"thread_id": body["thread_id"], "message": case["follow_up"]},
                )
                resp2.raise_for_status()
                result["follow_up_reply"] = resp2.json()["reply"]
                result["follow_up_intent"] = resp2.json()["intent"]
            results.append({"case": case, "result": result})
    return results


def _norm(text: str) -> str:
    """Collapse whitespace so a fact split across lines still matches.
    Also drops the articles "a"/"an" and naive-singularises plurals
    ("codes" -> "code"), because the model routinely says "We don't
    have permanent discount codes" where the case file says "no
    permanent discount code" — same fact, different wording."""
    words = text.lower().split()
    out = []
    for word in words:
        if word in ("a", "an"):
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
            word = word[:-1]
        out.append(word)
    return " ".join(out)


def _fact_ok(expected, answer: str) -> bool:
    """The expected fact may be a string or a list of acceptable
    wordings — the model may phrase the same fact differently
    ("was not found" vs "couldn't find"); what matters is the fact."""
    answer_n = _norm(answer)
    if isinstance(expected, str):
        return _norm(expected) in answer_n
    return any(_norm(e) in answer_n for e in expected)


def score(results):
    rows = []
    correct = 0
    for r in results:
        case, res = r["case"], r["result"]
        answer = res["reply"]
        sources = res["citations"]
        fact_ok = _fact_ok(case["expected"], answer)
        if case["citation"] is None:
            cite_ok = len(sources) == 0
        else:
            cite_ok = case["citation"] in sources
        intent_ok = res["intent"] == case["intent"]
        esc_ok = res["escalated"] == case["escalated"]
        # The structured flag must agree with the case: out-of-scope
        # tickets are refused, everything else is answered/escalated.
        refused_ok = bool(res.get("refused")) == (case["intent"] == "out_of_scope")
        follow_ok = True
        if case.get("follow_up"):
            follow_ok = case["follow_up_expected"] in res.get("follow_up_reply", "")
        passed = (
            fact_ok and cite_ok and intent_ok and esc_ok and refused_ok and follow_ok
        )
        correct += int(passed)
        rows.append(
            {
                "id": case["id"],
                "question": case["ticket"],
                "passed": passed,
                "fact_ok": fact_ok,
                "cite_ok": cite_ok,
                "intent_ok": intent_ok,
                "esc_ok": esc_ok,
                "refused_ok": refused_ok,
                "follow_ok": follow_ok,
                "reply": answer,
                "retries": res.get("retries", 0),
                "verified": res.get("verified", False),
                "got_intent": res.get("intent", ""),
                "got_citations": sources,
            }
        )
    return rows, correct


_CASE_KEYS = {
    "id",
    "ticket",
    "expected",
    "citation",
    "intent",
    "escalated",
    "follow_up",
    "follow_up_expected",
}
_INTENTS = {"order_status", "product_question", "return_refund", "complaint", "out_of_scope"}


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_str_or_str_list(value) -> bool:
    if _is_nonempty_str(value):
        return True
    return (
        isinstance(value, list)
        and bool(value)
        and all(_is_nonempty_str(item) for item in value)
    )


def load_cases(path) -> list:
    """Load and validate an eval cases file, failing fast with the
    offending case named.

    Without this, a malformed case surfaced as a KeyError partway
    through a live run (or a ZeroDivisionError on the accuracy line
    for an empty file), a typo'd key (``followup``) silently dropped
    the multi-turn memory check, and a case the scorer can never pass
    — an out-of-scope ticket carrying a citation, when refusals cite
    nothing — read as an agent regression instead of a broken case.
    Duplicate ids make two rows indistinguishable in the report.
    Duplicate tickets are fine: the multi-turn case deliberately
    reuses the single-turn order ticket.
    """
    raw = Path(path).read_text(encoding="utf-8")
    try:
        cases = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: expected a non-empty JSON list of cases")
    seen_ids = set()
    for i, case in enumerate(cases, 1):
        where = f"{path} case {i}"
        if not isinstance(case, dict):
            raise ValueError(f"{where}: expected an object, got {type(case).__name__}")
        unknown = sorted(set(case) - _CASE_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown} (typo?)")
        if not _is_nonempty_str(case.get("id")):
            raise ValueError(f"{where}: 'id' must be a non-empty string")
        where = f"{path} case {i} ({case['id']})"
        if case["id"] in seen_ids:
            raise ValueError(f"{where}: duplicate id {case['id']!r}")
        seen_ids.add(case["id"])
        if not _is_nonempty_str(case.get("ticket")):
            raise ValueError(f"{where}: 'ticket' must be a non-empty string")
        if not _is_str_or_str_list(case.get("expected")):
            raise ValueError(
                f"{where}: 'expected' must be a non-empty string or list of them"
            )
        if "citation" not in case:
            raise ValueError(f"{where}: missing 'citation' (use null for none)")
        citation = case["citation"]
        if citation is not None and not _is_nonempty_str(citation):
            raise ValueError(f"{where}: 'citation' must be null or a source string")
        if case.get("intent") not in _INTENTS:
            raise ValueError(
                f"{where}: 'intent' must be one of {sorted(_INTENTS)}, "
                f"got {case.get('intent')!r}"
            )
        if not isinstance(case.get("escalated"), bool):
            raise ValueError(f"{where}: 'escalated' must be true or false")
        if case["intent"] == "out_of_scope" and citation is not None:
            raise ValueError(
                f"{where}: out_of_scope cases must have citation null — "
                "the scorer requires refusals to cite nothing"
            )
        has_follow_up = "follow_up" in case
        has_follow_expected = "follow_up_expected" in case
        if has_follow_up != has_follow_expected:
            raise ValueError(
                f"{where}: 'follow_up' and 'follow_up_expected' must come as a pair"
            )
        if has_follow_up and not (
            _is_nonempty_str(case["follow_up"])
            and _is_nonempty_str(case["follow_up_expected"])
        ):
            raise ValueError(
                f"{where}: 'follow_up' and 'follow_up_expected' must be non-empty strings"
            )
    return cases


def exit_code(correct: int, total: int, min_pass: int | None) -> int:
    """0 when the score meets the gate. Default gate is every case;
    ``--min-pass`` lowers it to a measured regression floor."""
    required = total if min_pass is None else min_pass
    return 0 if correct >= required else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the 28-ticket eval.")
    parser.add_argument("--live", action="store_true", help="Live Gemini agent, in-process.")
    parser.add_argument("--url", default=None, help="Live API base URL (offline if omitted).")
    parser.add_argument("--cases", default=str(ROOT / "scripts" / "eval_cases.json"))
    parser.add_argument(
        "--min-pass",
        type=int,
        default=None,
        metavar="N",
        help="Regression floor: exit 0 with at least N passes "
        "(default: every case must pass).",
    )
    args = parser.parse_args(argv)
    if args.min_pass is not None and args.min_pass < 0:
        parser.error("--min-pass must be >= 0")
    return args


def main() -> int:
    args = parse_args()

    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.min_pass is not None and args.min_pass > len(cases):
        # Checked before the run, not after: a gate that can never
        # pass should not cost a full live eval to discover.
        print(f"ERROR: --min-pass {args.min_pass} exceeds {len(cases)} cases", file=sys.stderr)
        return 2
    if args.url:
        mode, results = "url", run_url(cases, args.url)
    elif args.live:
        mode, results = "live", run_live(cases)
    else:
        mode, results = "offline", run_offline(cases)
    print(f"Eval mode: {mode} ({len(cases)} tickets)")
    rows, correct = score(results)
    print(f"{'ID':<22}{'PASS':<6}{'Fact':<6}{'Cite':<6}{'Intent':<7}{'Esc':<5}{'Follow':<7}Ticket")
    for row in rows:
        print(
            f"{row['id']:<22}{'PASS' if row['passed'] else 'FAIL':<6}"
            f"{'ok' if row['fact_ok'] else 'MISS':<6}"
            f"{'ok' if row['cite_ok'] else 'MISS':<6}"
            f"{'ok' if row['intent_ok'] else 'MISS':<7}"
            f"{'ok' if row['esc_ok'] else 'MISS':<5}"
            f"{'ok' if row['follow_ok'] else 'MISS':<7}{row['question']}"
        )
        if not row["passed"]:
            print(f"      reply: {row['reply'][:200]!r} | retries={row['retries']} verified={row['verified']}")
            print(f"      got intent={row['got_intent']!r} citations={row['got_citations']}")
    print(f"\nAccuracy: {correct}/{len(cases)} = {100 * correct / len(cases):.0f}%")
    if args.min_pass is not None:
        print(f"Gate: --min-pass {args.min_pass} -> {'PASS' if correct >= args.min_pass else 'FAIL'}")
    return exit_code(correct, len(cases), args.min_pass)


if __name__ == "__main__":
    raise SystemExit(main())
