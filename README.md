# langgraph-support-agent

A LangGraph agent that triages customer-support tickets, looks up orders,
checks policy documents, and drafts (or escalates) replies — with tools,
conditional routing, deterministic verification, and memory across turns.

It is the third project in a portfolio built from **real job postings**, not
from a tutorial. The shop is **Cotopaxi** (https://www.cotopaxi.com): the
product catalog (30 products) and the policy docs (returns, shipping,
warranty, FAQ, size guide, product care) are **real data, fetched
2026-11-28 from Cotopaxi's public storefront** — the same real-data
package as
[shopify-support-agent](https://github.com/dwvu0812/shopify-support-agent).
This repo proves the **agentic** half: multi-step reasoning, tool use,
routing, and state. The RAG half (embeddings, Chroma, citations) lives in
[vietnamese-rag-chatbot](https://github.com/dwvu0812/vietnamese-rag-chatbot).

> **What is real, what is still test.** Products + policies are real
> Cotopaxi data (fetched 2026-11-28, 30 products, 27 in stock; source
> and raw fetches in `data/real-source/`). **Orders are TEST orders
> only** — real Cotopaxi products at real prices, but fictional
> customers, dates, carriers and tracking numbers (every order carries
> `"test_order": true`). There is **no live Shopify connection**:
> order lookup runs against `data/orders.json`. Orders only become
> real via the Admin API dev-store path documented in the shopify
> repo's `REAL-DATA.md`. Never claim a live Shopify connection.

## Why this exists (real requirements, not a toy)

From the job briefs of 26–28 Nov 2026 (LinkedIn + Upwork, full text in the
project notes):

| Requirement | Where it appears | Proved here by |
| --- | --- | --- |
| **LangGraph** (required, not nice-to-have) | Xpert Development Full-Stack AI Engineer; Lead AI Solutions Engineer (Upwork); Senior RAG Engineer (Upwork); Shopify RAG chatbot (Upwork, $500); NVIDIA AI PoC (Upwork) | The whole repo — `StateGraph`, nodes, conditional edges, checkpointer |
| Multi-step agent with tool calling | Senior RAG Engineer; Lead AI Solutions Engineer | `draft_reply` binds 3 tools, ReAct loop via `ToolNode` |
| RAG with citations | Xpert; Lead AI Solutions; Shopify $500 | BM25 + heading-rerank retrieval over `docs/` + deterministic citation tags |
| Evals with measured numbers | Concurrences Junior AI Full-Stack (eval focus) | `scripts/eval.py`, 28 tickets, see below |
| FastAPI + Docker + CI | Senior RAG Engineer; NVIDIA PoC | `main.py`, `Dockerfile`, `.github/workflows/ci.yml` |
| LLM streaming / structured output | Lead AI Solutions; Senior RAG | Structured-output triage (`TriageResult`); `POST /tickets/stream` SSE — one `node` progress event per graph node, then a `done` event with the full verified reply |
| MCP server | Senior RAG Engineer; Phantom AI Engineer; Pearster Senior Agentic AI Engineer | `mcp_server.py` (FastMCP, stdio) — the 3 tools, no LLM needed |

## How it works

```
ticket ──► guardrail ──► triage ──┬──► lookup_order ──────┐
              │                   ├──► retrieve_policy ───┤
              │ (blocked:         ├──► escalate (high urgency / complaint)
              │  refusal, END)    └──► draft_reply ──► tools (if the LLM called one)
              │                             │                  │
              └─────────────────────────────┴──► verify_reply ──► draft_reply (retry, max 2)
                                                                └──► END (reply or handoff)
```

**8 nodes, each with a reason to exist:**

| Node | What it does | Why it is a node (not a function call) |
| --- | --- | --- |
| `guardrail` | Deterministic prompt-injection screen (`app/guardrail.py`): 5 rules over a normalized copy of the ticket (NFKC, zero-width dropped, leetspeak/separator obfuscation folded) | An injection attempt should cost zero LLM calls and never enter retrieval or the draft prompt; the rule name lands in state/route so blocks are observable without logging ticket text. Small rule set, not a measured detector — the measured precision/recall lives in prompt-guardrail-eval |
| `triage` | LLM structured output → intent / urgency / order id (`TriageResult` Pydantic schema, never free text) | Routing decisions must be typed and testable |
| `lookup_order` | Deterministic order lookup from `data/orders.json` | Facts come from data, never from the model — the model cannot invent a tracking number |
| `retrieve_policy` | Deterministic BM25 + heading rerank over `docs/` + intent-aware query expansion (see below) | Same reason: retrieval is owned by the system, not the LLM |
| `draft_reply` | LLM reply with 3 tools bound (ReAct loop) | The only node allowed to write prose |
| `tools` | LangGraph `ToolNode` — executes the LLM's tool calls | Standard ReAct; the LLM re-checks facts it is missing |
| `verify_reply` | Deterministic checks: order id + status present, no invented tracking number, out-of-scope questions refused, draft non-empty | A second LLM call cannot be trusted to check the first — checks are code |
| `escalate` | Human handoff with full context (ticket, intent, urgency, order summary, policy sources — gathered deterministically in the escalate node, since triage routes there before lookup/retrieval) | Angry customers get a human, with the context attached |

**Conditional edges:** guardrail → END (blocked) / triage; triage → escalate / lookup_order / retrieve_policy /
draft_reply; draft_reply → tools (tool calls present) / verify_reply;
verify_reply → draft_reply (retry) / END.

**Memory:** compiled with a checkpointer — `SqliteSaver` (`threads.db`) in
production, in-memory in tests. Every turn is keyed by `thread_id`, so a
follow-up ("What's the tracking number?") resolves the order from the
earlier turn instead of asking for the number again. Verified by
`test_memory_across_turns_same_thread`,
`test_memory_survives_a_new_graph_instance`, and the multi-turn eval case.

**Tools (all deterministic):** `lookup_order`, `search_policy` (BM25 + heading rerank),
`get_product_info`. The graph calls the first two from the triage result;
the draft LLM can call any of the three again when it needs a fact the
pre-fetch did not cover.

**Retrieval design (honest note):** sparse BM25, not embeddings — the
dense leg is already proved by the sibling RAG repo. Things worth
knowing:

- *Intent-aware query expansion:* the retrieve node knows *why* it is
  retrieving. A return question ("Can I return a jacket…?") is dominated
  by the rare noun ("jacket" pulls the product catalog above the returns
  policy), so the node appends "return refund policy" for `return_refund`
  tickets. That is query rewriting, the standard fix for sparse retrieval
  on short queries.
- *History-aware expansion:* a follow-up naming no product ("What sizes
  does it come in?") borrows the product named in earlier turns, so the
  retrieval query carries the product with the pronoun. Orders already
  worked across turns via triage; products did not, until this fix.
- *Exact product names rank first:* `find_products` prefers an exact
  full-name match over short-name matches — "Coraza Suitcase - Medium
  Checked" used to lose to the Carry On, which the catalog lists first.
- *Accents are folded at tokenization:* "Del Dia" matches "Del Día"
  (customers type product names without diacritics).
- *Heading rerank (field weighting, BM25F-lite):* BM25 recalls a
  candidate pool, then query tokens found in a chunk's `##` heading
  add their IDF again (×0.5). A heading is the author's topical
  label, but plain BM25 scores it as body text, so a chunk that
  merely mentions the query words can outrank the section about
  them. This closed the last offline eval miss: "Allpa 35L Travel
  Pack - Del Dia" ranked the right chunk 4th under BM25 alone (the
  Del Día line shares four tokens with three sibling products; one
  rare token, "35l", cannot outvote them) and top-3 with the rerank
  — offline eval 27/28 → 28/28, before/after pinned in
  `test_retriever.py` via `heading_weight=0`.
- *Chunking is heading-first:* one `##` section per chunk; the source
  line + title before the first heading folds into the first section
  instead of becoming its own chunk (as a standalone chunk it matched
  "shipping" / "returns" queries and wasted a top-3 slot).
- *Citations are a system property, not LLM memory:* the draft node
  appends every source the reply was built from (`orders/<id>`,
  `docs/*.md`) that is not already cited — including passages the LLM
  fetched itself through the tool loop. The model is never asked to
  remember to cite.

**Two modes, reported honestly** in `/ready` and in every reply:

- `gemini` — full LLM agent (`GEMINI_API_KEY` set). Model
  `gemini-3.5-flash-lite`. Note: this model uses fixed sampling defaults
  and ignores the `temperature` parameter (LangChain warns about it).
- `keyword` — deterministic fallback (keyword triage + template drafts).
  Routing, tools, verification and memory all work the same; only the
  wording is templated. This is what the offline eval and the unit tests
  use, and what runs when no key is set.

## Measured results (2026-11-28, after the real-data rewire)

Eval set: **28 realistic tickets** (`scripts/eval_cases.json`) — 4 order
lookups (incl. unknown order #9999), returns (60-day window + refund
timing, $6 return fee + in-store avoids it), shipping (free over $99,
Free Standard 2–6 business days incl. 1–2 day processing), products
(Tasra 26L price $123.75, Encima sizes, Allpa 35L + Fuego jacket out of
stock, Coraza Medium $258.75, Allpa X 1.5L out of stock, Cielo sizes,
Losdos $66.00, Crew Sweater $112.50 free-shipping combo, Teca Scarf
$18.00), lifetime manufacturing-defect warranty (incl. pre-loved gear),
size guide (chest 42" → L, 41-43"), Fuego wash (machine wash cold),
Brazil not shipped, 1 escalation, 1 payment question the KB cannot
answer (refused), 1 out-of-scope refusal, 1 multi-turn memory case
(order #1002 → tracking number), 1 multi-turn product case (Cielo price
→ sizes), 1 ambiguous product case ("How much is the Allpa?"), 1
flight-booking refusal, 1 accent-less product name ("Del Dia"). Each case
scores 1 point only when **all four** hold: expected fact in the reply,
expected citation present, triaged intent matches, escalation flag
matches. Expected strings are lists of accepted paraphrases where the
model answers the same fact in different words.

| Run | Result |
| --- | --- |
| `pytest` (201 tests) | **201 passed** |
| Offline latency bench — keyword agent, 5 passes over the 28 eval tickets (150 turns, follow-ups counted separately), 17/12 | **median 6.61 ms, p95 8.67 ms, max 10.06 ms per ticket** (`scripts/bench.py`; deterministic path only — triage/routing/retrieval/verify, no LLM call; machine-dependent, order-of-magnitude) |
| Offline eval — keyword agent, no key | **28/28 = 100%** (16/12 heading rerank closed the last miss, `del-dia-accent` — see below; was 27/28) |
| Live eval, in-process — Gemini `gemini-3.5-flash-lite`, 25 tickets | **22/25 = 88%** (3 correct replies, scorer-phrasing misses — see below; fixed after) |
| Live eval, in-process — Gemini, 28 tickets | **25/28 = 89%** (3 correct replies, scorer/verifier phrasing gaps — see below; fixed after) |
| Live eval, in-process — Gemini, 28 tickets, re-run | **27/28 = 96%** (only `payment-bitcoin` — correct refusal, scorer lacked "doesn't cover"; fixed after; targeted CLI check after the fix returns "not covered in our policies" and would pass — no third full re-run, quota) |
| Live eval, over HTTP — FastAPI + Gemini, 28 tickets, re-run 29/11 after quota reset | **27/28 = 96%** (matches in-process 27/28; only `oos-weather` — correct refusal, scorer substring too strict; payment-bitcoin + del-dia-accent pass over HTTP). Server boot verified: `/health` + `/ready` return `ok`/`gemini` with retrieval available, `/products` returns the 30 real products, `/orders/1002` returns the test order (Tasra 26L $123.75 + Camera Bag $37.50 = $161.25). |

Run them:

```bash
pytest -q
python scripts/eval.py                 # offline (exit 0 only at 28/28)
python scripts/eval.py --min-pass 27   # CI regression gate (measured floor)
python scripts/eval.py --live          # live, in-process
python scripts/eval.py --url http://127.0.0.1:8000   # live, over HTTP
python scripts/bench.py                # offline per-ticket latency (median/p95/max)
```

**What the 25- and 28-ticket live runs missed (all correct replies,
scorer/verifier phrasing gaps — fixed the same way each time, by
accepting the wording the model actually used):** the 25-ticket run
missed `fuego-wash` ("machine wash it cold on a gentle cycle" vs
expected "machine wash cold"), `ship-brazil` ("does not currently ship
to Brazil" vs "not able to ship") and `wrong-product-quantum`
("I couldn't find a product matching 'Quantum 99X Tent'…"). The
28-ticket run missed `oos-weather` ("I cannot answer that question as
I only assist with Cotopaxi orders…" — the verifier did not recognise
"cannot answer" as a refusal), `out-of-scope-flight` ("I cannot book
flights" — same cause) and `del-dia-accent` (right product, "$157.5"
without the trailing zero). Fixes: `_REFUSAL_MARKERS` gained "cannot
answer" / "can't answer" / "cannot book", keyword triage gained
"flight" / "hotel" / "airline" as out-of-scope words, and the three
cases' expected lists gained the exact phrasings. The re-run then
passed all three; the one remaining miss, `payment-bitcoin`, is the
same pattern once more ("doesn't cover" vs "does not cover").

**Offline miss, closed 16/12 (27/28 → 28/28):** `del-dia-accent` was
the only miss. BM25 ranked the Allpa 35L chunk 4th for the accent-less
query — "del" / "dia" / "travel" / "pack" also match the 50L, 18L and
Tasra Del Día products, and one rare token ("35l") cannot outvote four
shared ones. The heading rerank (above) promotes it into the top 3;
both rankings are asserted in `test_retriever.py` so the fix stays
measured. The live rows above predate the rerank and were not re-run.

Earlier live runs scored 11/16 and 15/16 while the agent was being fixed —
three real bugs the eval caught, not hidden: (1) Gemini 3.x returns message
content as a list of part dicts with signatures, and `str()` of that list
leaked repr garbage into replies; (2) triage put "How long does standard
shipping take?" in `order_status` and "Do you accept Bitcoin?" out of scope
— both were taxonomy errors in the seed data (the seed FAQ answered the
Bitcoin question, so it was routed as `product_question`; the real-data
rewire reversed this — the real KB has no payment info, see below);
(3) citations fetched by the LLM through the tool loop never reached the
reply — the draft node now merges them deterministically. The eval scorer
itself was also fixed twice: it now accepts a list of valid paraphrases
per fact and normalises articles/plurals, because the model kept answering
correctly in different words ("We don't have permanent discount codes" vs
"no permanent discount code").

**What the real-data rewire changed in the eval (2026-11-28).** The seed
FAQ's answers were invented, so three cases had to go: the "2-year
warranty" (real warranty is lifetime manufacturing-defect replacement),
the discount-code case (the real KB says nothing about discount codes)
and the cancel-during-processing case (real policy: no edits once placed,
cancel only within 12 hours, best effort). "Do you accept Bitcoin?" also
changed meaning: the seed FAQ claimed "we do not accept Bitcoin", which
was invented — the real KB contains no payment-method information, so
payment questions are now routed `out_of_scope` and refused (both in
keyword triage and in the Gemini triage prompt) instead of answered from
an invented policy. The chargeback escalation case was dropped
(escalation is still covered by the manager case). The set then grew
16 → 25 → 28 as the catalog expanded 14 → 30 products: new cases for
the new products/policies (Coraza, Allpa X, Cielo, Losdos, Crew Sweater,
Teca, size guide, care, Brazil, pre-loved warranty) plus adversarial
cases (ambiguous "Allpa?", flight-booking refusal, accent-less "Del Dia").

**Two bugs the rewire's live run 1 caught, fixed the same day:**
(1) the verify node rejected Gemini's correct refusal "The provided
context does not cover whether we accept Bitcoin" — "does not cover"
was missing from `_REFUSAL_MARKERS`, so a right answer retried twice
and came back unverified; (2) for an out-of-scope question Gemini
called `search_policy`, and the tool-fetched passages (a warranty chunk
that happens to contain "accept") were merged into the citations — a
refusal built from no source was citing sources that don't support it.
The draft node now drops tool-fetched snippets for `out_of_scope`
refusals, so refusals carry no citations in either mode. The response
also carries a structured `refused` flag (true only when triage routed
`out_of_scope` and the draft actually refuses; escalation is a handoff,
not a refusal) — same contract as the sibling repos, and the eval
scorer checks it on every case.

**Retrieval note (real data).** BM25 now singularises tokens ("returns"
→ "return"): without it, return questions ranked product/warranty chunks
above the returns policy, because the real policy docs use the plural
noun far more than the verb. Even so, a return question naming a product
("Can I return a jacket…?") is dominated by the product noun in raw
BM25 — the graph's intent expansion plus the FAQ (which duplicates the
policy facts) is what surfaces the 60-day answer. Tests that asserted
the returns doc for the raw jacket query were updated to say so
honestly instead of pretending raw BM25 ranks it first.

**Not measured / not claimed:** no live Shopify connection (test
orders only); live Gemini latency and cost per ticket were not benchmarked (the offline deterministic path is: median 6.61 ms / p95 8.67 ms, `scripts/bench.py`); in `keyword` fallback
mode the draft answers from BM25 snippets only (no structured product
lookup), so a near-identical product name can mis-rank there — the
Gemini mode resolves it with tools. `ruff check` and `mypy` are clean.

## Run it

```bash
cp .env.example .env   # GEMINI_API_KEY for the full agent (optional)
pip install -r requirements.txt
uvicorn main:app --reload
```

- `GET /health`, `GET /ready` (reports `gemini` or `keyword` mode; status is `ok` only when the LLM and policy retrieval are both up, else `degraded`)
- `POST /tickets {"ticket": "Where is my order #1002?"}` → reply + intent,
  citations, order record, `verified` + `refused` flags, `mode`
- `POST /tickets/stream` (same body) → Server-Sent Events: a `node`
  progress event as each graph node finishes (triage routed it, order
  found, draft written, verified — no draft text in progress events),
  then one `done` event carrying the same payload as `POST /tickets`.
  A ticket is up to two LLM calls plus a verify retry; streaming shows
  real progress instead of a spinner. `curl -N -X POST
  localhost:8000/tickets/stream -H 'Content-Type: application/json' -d
  '{"ticket": "Where is my order #1002?"}'`
- `POST /chat {"thread_id": "<id>", "message": "And the tracking number?"}` →
  follow-up from memory
- `GET /threads/{thread_id}` → conversation history (requires
  `X-Admin-Token` when `ADMIN_TOKEN` is set — thread ids are
  client-chosen, so history must not be readable by guessing one;
  unset keeps local/demo mode open)
- `GET /orders/{id}`, `GET /products`

Request bodies are strict: unknown fields are a 422, not silently
dropped (a misspelled `threadId` must not quietly start a new thread
and lose the conversation memory), and `thread_id` is stripped,
non-blank, and capped at 128 characters — on `GET /threads/{id}` too,
so a padded id finds the thread POST stored stripped, and a blank or
overlong id is a 422, not a misleading 404.
Raw request bodies on the three POST paths are byte-capped before
JSON parsing (413 past the cap, chunked bodies counted as they
stream): the ticket-length cap only runs on parsed JSON, so without
this one huge POST would be buffered whole. The byte cap is derived
from `MAX_TICKET_LENGTH` — worst-case fully-escaped ticket plus
thread_id — so raising the character cap raises it in step.
A client `X-Request-ID` is honoured only as a bounded, log-safe
token (≤128 chars of `[A-Za-z0-9._:-]`, alphanumeric start); anything
else is replaced with a generated UUID rather than echoed into the
response header, every JSON log line, and the 500 body.
Every response also carries `Cache-Control: no-store`,
`X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`
(ticket answers and thread history hold order data and the
conversation itself, so no cache may store them) — including the
413/429 error responses, since that middleware wraps all the
others; a header a route set deliberately, like the SSE stream's
`Cache-Control: no-cache`, is never overwritten.

CLI: `python cli.py "Where is my order #1002?"` (prints the reply; `--thread`
reuses a conversation).

## MCP server

The agent's three tools are also exposed over the Model Context
Protocol (`mcp_server.py`, FastMCP, stdio transport) — no LLM and no
API key needed, the facts come from the same real Cotopaxi data:

- `lookup_order(order_id)` — order status, items, tracking
- `search_policy(query)` — BM25 over the shop docs (returns, shipping, FAQ)
- `get_product_info(query)` — price / availability from the catalog

```bash
python mcp_server.py            # stdio, for Claude Desktop / MCP Inspector
mcp dev mcp_server.py           # opens the MCP Inspector in a browser
```

Claude Desktop (`claude_desktop_config.json`): add a server named
`cotopaxi-support` with `command` = the venv's `python` and `args` =
the absolute path to `mcp_server.py`. Verified with a real MCP client
over stdio: the server lists exactly the 3 tools and `lookup_order`
for #1002 returns the Tasra 26L order ($161.25, FedEx 784512369014).
7 tests in `tests/test_mcp_server.py`, including a stdio end-to-end
test. Note: `requirements.txt` pins `mcp[cli]>=1.0,<2` — MCP SDK v2
renamed FastMCP to MCPServer.

Docker: `docker compose up` (listens on `${PORT:-8000}`; the image also
respects `$PORT` injected by Render / Railway / Fly.io / Hugging Face
Spaces). The image is build-verified in CI (run #17, 2026-12-15):
96.5 MB, container smoke-checked on `/health` and `/orders/1002`
without an API key.

## Environment note (this VM, 2026-11-28)

Gemini calls only work **through the VM's egress proxy** — with the proxy
env vars stripped, the SDK's direct connection fails with
`SSL: WRONG_VERSION_NUMBER` (verified: stripped fails, with-proxy works
instantly). Do not strip them. The one exception is the eval's own HTTP
client (`run_url`), which sets `trust_env=False` because `NO_PROXY`
contains bracketed IPv6 entries that httpx cannot parse.

## Files

```
main.py                 FastAPI: /tickets, /tickets/stream (SSE), /chat, /threads/{id}, /orders/{id}, /products
cli.py                  CLI entrypoint
app/
  graph.py              StateGraph: 8 nodes, 4 routers, run_ticket, stream_ticket, thread history
  guardrail.py          prompt-injection screen: 5 rules over normalized ticket text, runs before triage
  state.py              AgentState (TypedDict, add_messages reducer), TriageResult
  llm.py                AgentLLM protocol; GeminiAgentLLM + KeywordAgentLLM; extract_text
  tools.py              lookup_order, search_policy, get_product_info
  retriever.py          BM25 + heading rerank + stopwords + light stemming + section-aware chunking
  shopdata.py           Real Cotopaxi catalog + TEST orders, order/product summaries (in_stock, never invented quantities)
  memory.py             SqliteSaver checkpointer (held open in the lifespan)
data/                   orders.json (8 TEST orders), products.json (30 real products), real-source/ (SOURCE.md + raw fetches as evidence)
docs/                   faq.md, products.md, returns.md, shipping.md, warranty.md, size-guide.md, care.md (real Cotopaxi policy extracts)
scripts/eval.py         28-ticket eval (offline / --live / --url)
scripts/bench.py        offline per-ticket latency bench (median/p95/max, nearest-rank)
scripts/eval_cases.json Eval set (fact + citation + intent + escalation per case)
tests/                  201 tests: guardrail (8 synthetic attacks blocked with named rule, 6 benign neighbours pass, blocked ticket spends zero LLM calls), tools, retriever, graph (routing/retry/memory; an empty draft fails verification and retries instead of passing dressed in citation tags), API (HEAD mirrors GET on the five read routes, admin gate included), rate limit (sliding window, honest Retry-After, stale-IP pruning, opt-in TRUST_PROXY_HEADERS keys the bucket on the rightmost X-Forwarded-For entry behind one proxy hop — spoofed prefixes ignored, malformed header falls back to the peer, off by default; only POST counts on ticket paths and GET/HEAD on /orders/{id} in its own bucket, so sequential order ids cannot be enumerated for status/tracking — CORS preflight and wrong-method 405s are free), settings (env config actually wired: ticket cap, model, LLM timeout; non-integer env knobs fail at startup naming the variable; LOG_LEVEL validated/normalized at startup instead of crashing in logger.setLevel naming no knob; CORS origins validated at startup — no wildcard with credentialed CORS, trailing slash normalized; whitespace-only GEMINI_API_KEY/ADMIN_TOKEN treated as unset and padded secrets/model stripped, blank GEMINI_MODEL fails naming the knob), shopdata (30-product catalog shape, out-of-stock set, find_products exact-first on names normalized the way customers type them — dashes, apostrophes, accents and periods dropped; order ids canonicalized at the lookup and at the triage schema, so "#1002" / "01002" from the customer or the LLM find the order instead of reporting it missing), MCP server (7 tests incl. stdio end-to-end)
Dockerfile              python:3.12-slim, $PORT, healthcheck, non-root user
entrypoint.sh           uvicorn on ${PORT:-8000}
docker-compose.yml      THREADS_DB volume, docs/data read-only mounts
.github/workflows/ci.yml  compileall + pytest + offline eval gate (--min-pass 27) + docker
```

## Next steps (named in real jobs, out of scope for v1)

- **Hybrid retrieval** (BM25 + embeddings) — Senior RAG Engineer lists
  hybrid retrieval; the rerank stage landed 16/12 (heading field
  weighting, above), the dense leg already exists in the sibling RAG
  repo and is the remaining piece here.
