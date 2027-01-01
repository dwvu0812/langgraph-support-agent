"""LangGraph support-ticket triage agent — FastAPI service.

What problem this solves (in a shop owner's words)
----------------------------------------------------
"Tickets pile up in one inbox — order questions, returns, complaints,
people asking about Bitcoin. A human reads every one before it gets to
the right place. I need something that triages each ticket, looks up
the order, checks the policy, and either drafts a correct reply or
hands the angry ones to a human — with the full context attached."

What this is
------------
A LangGraph agent (see ``app/graph.py``) with 7 nodes: triage (LLM
structured output) -> deterministic order lookup / BM25 policy
retrieval -> draft (LLM with tools, ReAct loop) -> deterministic
verification (retry, max 2) -> human escalation. State is persisted
per conversation in SQLite, so a follow-up in the same thread
remembers the order from before.

Two modes, reported honestly in ``/ready`` and in every reply:
- ``gemini`` — full LLM agent (``GEMINI_API_KEY`` set).
- ``keyword`` — deterministic fallback (keyword triage + template
  drafts). Routing, tools, verification and memory all work the same;
  only the wording is templated. This is also what the offline eval
  and the unit tests use.

Run it
------
::

    cp .env.example .env   # GEMINI_API_KEY for the full agent (optional)
    pip install -r requirements.txt
    uvicorn main:app --reload

Then ``GET /health`` and::

    POST /tickets {"ticket": "Where is my order #1002?"}
    POST /tickets/stream  (same body; SSE: one "node" event per graph
                           node as it finishes, then a "done" event
                           carrying the full TicketResponse)
    POST /chat    {"thread_id": "<id from /tickets>", "message": "And the tracking number?"}

The second message is answered from memory: the agent already knows
the order from the first turn.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.graph import build_graph, get_thread_messages, run_ticket, stream_ticket
from app.llm import make_llm
from app.memory import get_checkpointer
from app.retriever import BM25Retriever, chunk_documents, load_documents
from app.shopdata import ShopData, public_order_view
from app.tools import make_tools

load_dotenv()

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# A client-supplied X-Request-ID is echoed on the response, written
# into every JSON log line for the request, and returned in the 500
# body, so it is only honoured as a bounded, log-safe token: at most
# 128 chars of [A-Za-z0-9._:-] starting alphanumeric, which covers
# UUIDs, ULIDs and dotted/colon service ids. Anything else (overlong,
# spaces, quotes, slashes) is replaced with a generated UUID instead
# of rejecting the request: the id is observability plumbing, not
# part of the client's contract. Same bound shopify-support-agent
# and agent-observability got on 2026-12-21.
_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def _safe_request_id(raw: str | None) -> str:
    candidate = (raw or "").strip()
    if _REQUEST_ID_RE.fullmatch(candidate):
        return candidate
    return str(uuid.uuid4())


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


logger = logging.getLogger("langgraph_support_agent")
handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger.handlers = [handler]
logger.propagate = False


def _env_int(name: str, default: str) -> int:
    """Parse an integer env knob, naming the variable on failure.

    Bare ``int(os.getenv(...))`` raises ``invalid literal for int()``
    without saying WHICH knob is wrong, so an operator who typo'd one
    of several integer settings gets a startup crash they cannot
    locate. ``nan``/``inf``/``1.5``/empty all land here too.
    """
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _env_bool(name: str, default: str) -> bool:
    """Parse a boolean env knob strictly, naming the variable.

    A typo ("ture", "") must not silently pick a side: for
    TRUST_PROXY_HEADERS the wrong side either re-opens
    X-Forwarded-For spoofing or puts every proxied user back in
    one rate-limit bucket.
    """
    raw = os.getenv(name, default).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


@dataclass
class Settings:
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )
    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "./data"))
    docs_dir: str = field(default_factory=lambda: os.getenv("DOCS_DIR", "./docs"))
    threads_db: str = field(
        default_factory=lambda: os.getenv("THREADS_DB", "./threads.db")
    )
    max_ticket_length: int = field(
        default_factory=lambda: _env_int("MAX_TICKET_LENGTH", "2000")
    )
    rate_limit_per_minute: int = field(
        default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", "60")
    )
    # Off by default: X-Forwarded-For is client-supplied text, and
    # trusting it on a directly exposed port lets anyone mint a fresh
    # rate-limit bucket per request. Turn it on only behind exactly
    # one proxy hop that appends/sets the header (the usual PaaS
    # shape: Render, HF Spaces, one nginx) -- see _client_ip.
    trust_proxy_headers: bool = field(
        default_factory=lambda: _env_bool("TRUST_PROXY_HEADERS", "false")
    )
    llm_timeout_seconds: int = field(
        default_factory=lambda: _env_int("LLM_TIMEOUT_SECONDS", "60")
    )
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
            ).split(",")
            if o.strip()
        ]
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    admin_token: str | None = field(
        default_factory=lambda: os.getenv("ADMIN_TOKEN") or None
    )

    def __post_init__(self) -> None:
        # A non-positive cap/timeout is an operator error: fail at
        # startup instead of rejecting every ticket (or timing out
        # every LLM call) at request time.
        names = ("max_ticket_length", "rate_limit_per_minute", "llm_timeout_seconds")
        for name in names:
            value = getattr(self, name)
            # bool is an int subclass (True >= 1) and a float cap
            # compares fine, so direct construction could smuggle
            # either past the ordering check below.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        # Settings(trust_proxy_headers="false") is truthy, so direct
        # construction could open X-Forwarded-For spoofing while the
        # operator believes it is off.
        if not isinstance(self.trust_proxy_headers, bool):
            raise TypeError(
                "TRUST_PROXY_HEADERS must be a boolean, "
                f"got {self.trust_proxy_headers!r}"
            )
        # LOG_LEVEL is documented in .env.example but was passed
        # straight to logger.setLevel: a typo ("VERBOSE", "INF0"),
        # an empty value, or padding copied from a dashboard
        # (" DEBUG ") crashed startup with logging's "Unknown
        # level" naming no knob, so the operator could not tell
        # which setting was wrong. Normalize case/padding (the
        # harmless variants) and reject the rest here, naming
        # LOG_LEVEL. WARN/FATAL are logging's own aliases.
        if not isinstance(self.log_level, str):
            raise TypeError(
                f"LOG_LEVEL must be a string, got {self.log_level!r}"
            )
        level = self.log_level.strip().upper()
        if level not in (
            "CRITICAL",
            "FATAL",
            "ERROR",
            "WARNING",
            "WARN",
            "INFO",
            "DEBUG",
            "NOTSET",
        ):
            raise ValueError(
                "LOG_LEVEL must be one of CRITICAL, ERROR, WARNING, "
                f"INFO, DEBUG, got {self.log_level!r}"
            )
        self.log_level = level
        # CORS is credentialed (allow_credentials=True below), so a
        # wildcard origin is never valid here: browsers reject
        # "*" + credentials, and an operator who sets
        # CORS_ORIGINS=* for a quick demo gets a silently broken
        # widget instead of an error naming the knob. The same
        # silent failure hits origins typed the way people copy
        # them from a browser bar -- "https://shop.example.com/"
        # (trailing slash) or "shop.example.com" (no scheme) never
        # equals an Origin header, which is scheme://host[:port]
        # with no path. Normalize the harmless trailing slash and
        # duplicates; reject the rest at startup.
        if isinstance(self.cors_origins, str) or not isinstance(
            self.cors_origins, (list, tuple)
        ):
            raise ValueError(
                "cors_origins must be a list of origins, "
                f"got {self.cors_origins!r}"
            )
        normalized: list[str] = []
        for raw in self.cors_origins:
            if not isinstance(raw, str):
                raise ValueError(f"cors_origins entries must be strings, got {raw!r}")
            origin = raw.strip().removesuffix("/")
            parsed = urlparse(origin)
            if (
                origin == "*"
                or parsed.scheme not in ("http", "https")
                or not parsed.netloc
                or parsed.username
                or parsed.password
                or parsed.path
                or parsed.query
                or parsed.fragment
                or any(ch.isspace() for ch in origin)
                or "*" in parsed.netloc
            ):
                raise ValueError(
                    "CORS_ORIGINS entries must be exact origins like "
                    "https://shop.example.com (no '*', path, or "
                    f"credentials), got {raw!r}"
                )
            if origin not in normalized:
                normalized.append(origin)
        self.cors_origins = normalized
        # Secrets/model copied from a dashboard often carry padding.
        # A whitespace-only GEMINI_API_KEY is truthy, so the agent
        # reported mode "gemini" (and /ready "ok") while every LLM
        # call failed auth; a whitespace-only ADMIN_TOKEN locked
        # the operator out of /threads (HTTP strips header padding,
        # so no header value can ever match it); a padded token or
        # model name simply never matches. Strip padding, treat
        # blank secrets as unset, and reject a blank model naming
        # the knob instead of failing obscurely at the provider.
        for name in ("gemini_api_key", "admin_token"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string, got {value!r}")
            setattr(self, name, value.strip() or None if value else None)
        if not isinstance(self.gemini_model, str) or not self.gemini_model.strip():
            raise ValueError(
                f"GEMINI_MODEL must not be blank, got {self.gemini_model!r}"
            )
        self.gemini_model = self.gemini_model.strip()


settings = Settings()
logger.setLevel(settings.log_level.upper())

# The compiled graph and its mode ("gemini" | "keyword"). Built once in
# the lifespan handler; tests replace them directly (see conftest.py).
_agent: Any = None
_agent_mode: str = "keyword"
_shop: ShopData | None = None
_retriever: BM25Retriever | None = None
# The SQLite checkpointer holds one connection: serialize agent runs.
_agent_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent, _agent_mode, _shop, _retriever
    # SqliteSaver.from_conn_string is a context manager: hold it open
    # for the lifetime of the process so conversations persist.
    with get_checkpointer(settings.threads_db) as checkpointer:
        shop = ShopData(settings.data_dir)
        retriever = BM25Retriever(
            chunk_documents(load_documents(settings.docs_dir))
        )
        tools = make_tools(shop, retriever)
        llm, mode = make_llm(
            tools, model=settings.gemini_model, timeout=settings.llm_timeout_seconds
        )
        _agent = build_graph(llm, tools, shop, retriever, checkpointer=checkpointer)
        _agent_mode = mode
        _shop = shop
        _retriever = retriever
        logger.info("agent built mode=%s threads_db=%s", mode, settings.threads_db)
        yield


def get_agent() -> Any:
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not built yet")
    return _agent


def get_shop() -> ShopData:
    if _shop is None:
        raise HTTPException(status_code=503, detail="Shop data not loaded")
    return _shop


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------


def _validate_message_text(value: str, field_name: str) -> str:
    """Strip, reject blanks, and enforce the configured length cap.

    The cap is ``settings.max_ticket_length`` (``MAX_TICKET_LENGTH``),
    not a hardcoded Field limit — an operator who lowers it to bound
    LLM cost, or raises it for long tickets, must see it take effect.
    """
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be blank")
    if len(value) > settings.max_ticket_length:
        raise ValueError(
            f"{field_name} exceeds MAX_TICKET_LENGTH "
            f"({settings.max_ticket_length} characters)"
        )
    return value


# Thread ids are checkpoint keys in SQLite and come back in every
# response; cap them well above a uuid so a client cannot store or
# echo unbounded strings through the memory layer.
_MAX_THREAD_ID_LENGTH = 128


def _validate_thread_id(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("thread_id must not be blank")
    if len(value) > _MAX_THREAD_ID_LENGTH:
        raise ValueError(
            f"thread_id exceeds {_MAX_THREAD_ID_LENGTH} characters"
        )
    return value


class _StrictRequest(BaseModel):
    # Unknown fields are a client bug, not something to drop quietly:
    # a misspelled "threadId" used to be ignored, silently starting a
    # new thread and losing the conversation memory the client meant
    # to continue. Reject with 422 so the typo surfaces immediately.
    model_config = ConfigDict(extra="forbid")


class TicketRequest(_StrictRequest):
    ticket: str = Field(min_length=1)
    thread_id: str | None = None

    @field_validator("ticket")
    @classmethod
    def ticket_must_be_valid(cls, value: str) -> str:
        return _validate_message_text(value, "ticket")

    @field_validator("thread_id")
    @classmethod
    def thread_id_must_be_valid(cls, value: str | None) -> str | None:
        return None if value is None else _validate_thread_id(value)


class ChatRequest(_StrictRequest):
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)

    @field_validator("thread_id")
    @classmethod
    def thread_id_must_be_valid(cls, value: str) -> str:
        return _validate_thread_id(value)

    @field_validator("message")
    @classmethod
    def message_must_be_valid(cls, value: str) -> str:
        return _validate_message_text(value, "message")


class Citation(BaseModel):
    source: str
    chunk: int
    text: str = ""


class TicketResponse(BaseModel):
    thread_id: str
    reply: str
    intent: str
    urgency: str
    escalated: bool
    # True when the reply refuses an out-of-scope ticket; clients
    # must not have to parse reply text to tell refusal from answer.
    refused: bool = False
    handoff: dict[str, Any] | None = None
    order: dict[str, Any] | None = None
    citations: list[Citation] = []
    route: str = ""
    retries: int = 0
    verified: bool = False
    mode: str


class HealthResponse(BaseModel):
    status: str
    mode: str


class ReadyResponse(BaseModel):
    status: str  # "ok" (gemini + retrieval) or "degraded"
    mode: str
    retrieval_available: bool


# ---------------------------------------------------------------------------
# App: request id, rate limit, CORS, error handling.
# ---------------------------------------------------------------------------

app = FastAPI(title="langgraph-support-agent", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# The ticket/message length caps run on parsed JSON, so without a byte
# cap a client could make the server buffer and parse a body of any
# size before those caps ever ran — the rate limit counts requests,
# not bytes, and one huge body is enough. Cap the raw body first, on
# the three POST paths that carry ticket text.
_BODY_LIMIT_PATHS = ("/tickets", "/tickets/stream", "/chat")


def _max_body_bytes() -> int:
    """Byte cap derived from the operator's character cap.

    Worst legitimate body: a ticket/message at ``MAX_TICKET_LENGTH``
    plus a 128-char thread_id, every character JSON-escaped as
    ``\\uXXXX`` (6 bytes), plus keys/punctuation overhead. Deriving
    the cap keeps the two in step: raising ``MAX_TICKET_LENGTH``
    raises the byte cap instead of silently 413-ing long tickets.
    """
    return (settings.max_ticket_length + _MAX_THREAD_ID_LENGTH) * 6 + 1024


class BodySizeLimitMiddleware:
    """Pure-ASGI body cap: counts bytes as they stream.

    Chunked bodies carry no Content-Length to trust, so the count
    happens on the receive channel; an over-cap body is rejected
    with 413 before JSON parsing, an under-cap body is replayed
    byte-for-byte to the app. Registered before the request-id
    middleware so a 413 still carries ``X-Request-ID``.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in _BODY_LIMIT_PATHS
        ):
            await self.app(scope, receive, send)
            return
        cap = _max_body_bytes()
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > cap:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "detail": f"Request body exceeds {cap} bytes"
                    },
                )
                await response(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body}
            return await receive()

        await self.app(scope, replay, send)


app.add_middleware(BodySizeLimitMiddleware)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = _safe_request_id(request.headers.get("X-Request-ID"))
    request_id_var.set(request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


_rate_lock = threading.Lock()
_rate_hits: dict[str, list[float]] = {}
# Order lookups get their own bucket: GET /orders/{id} is
# unauthenticated and ids are sequential, so without a limit anyone
# could walk 1001, 1002, ... and harvest every order's status and
# tracking number (the public view already drops customer/total).
# A separate bucket means an enumeration probe cannot lock a
# customer out of filing tickets, and ticket traffic cannot lock
# them out of checking their own order. Same knob, same window.
# shopify-support-agent closed this earlier (d4aeb56); this repo's
# limiter only covered the POST paths.
_order_rate_hits: dict[str, list[float]] = {}
_RATE_WINDOW_SECONDS = 60.0


def _check_rate_limit(
    client_ip: str,
    now: float | None = None,
    hits_by_ip: dict[str, list[float]] | None = None,
) -> int | None:
    """Record a hit for ``client_ip``; return Retry-After seconds if limited.

    Sliding 60s window. Returns ``None`` when the request is allowed.
    When limited, the value is the real time until the oldest hit leaves
    the window (not a flat 60), so clients retry as early as allowed.
    Stale IPs are pruned on every check, keeping the dict bounded by the
    clients active inside the current window. ``hits_by_ip`` selects
    the bucket (tickets by default, order lookups separately).
    """
    bucket = _rate_hits if hits_by_ip is None else hits_by_ip
    now = time.monotonic() if now is None else now
    with _rate_lock:
        for ip in list(bucket):
            fresh = [t for t in bucket[ip] if now - t < _RATE_WINDOW_SECONDS]
            if fresh:
                bucket[ip] = fresh
            else:
                del bucket[ip]
        hits = bucket.get(client_ip, [])
        if len(hits) >= settings.rate_limit_per_minute:
            return max(1, math.ceil(_RATE_WINDOW_SECONDS - (now - hits[0])))
        hits.append(now)
        bucket[client_ip] = hits
        return None


def _client_ip(request: Request) -> str:
    """The rate-limit bucket key for this request.

    Directly exposed, that is the TCP peer. Behind a proxy (the
    normal deploy: Render, HF Spaces, nginx) the peer is the proxy,
    so every customer shared one bucket -- one spammer locked out
    the whole shop. With TRUST_PROXY_HEADERS on, the key is the
    RIGHTMOST X-Forwarded-For entry: the address the nearest proxy
    actually saw. Entries to its left are whatever the client
    claimed and are ignored, so a spoofed prefix cannot mint fresh
    buckets. That assumes exactly one proxy hop; with more, the
    rightmost entry is the last proxy and users share a bucket
    again -- degraded, never spoofable. A malformed entry falls
    back to the TCP peer instead of becoming its own bucket.
    (vietnamese-rag-chatbot and shopify-support-agent closed this
    earlier today; this repo still keyed on the peer.)
    """
    peer = request.client.host if request.client else "unknown"
    if not settings.trust_proxy_headers:
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    candidate = forwarded.rsplit(",", 1)[-1].strip()
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return peer


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Only POST does work on these paths, so only POST counts. This
    # middleware wraps CORS, so filtering by path alone charged the
    # browser's OPTIONS preflight as a ticket hit: every widget
    # message cost two hits (effective limit halved), and once a
    # customer was limited the preflight itself got a CORS-less 429
    # the browser surfaces as a CORS error, hiding the honest
    # Retry-After. Wrong-method requests (GET /tickets) likewise
    # burned quota on a 405. Mirrors BodySizeLimitMiddleware above
    # and the same fix in vietnamese-rag-chatbot/shopify-support-agent.
    path = request.url.path
    if request.method == "POST" and path in (
        "/tickets",
        "/tickets/stream",
        "/chat",
    ):
        bucket = _rate_hits
    elif request.method in ("GET", "HEAD") and path.startswith("/orders/"):
        # HEAD runs the same lookup as GET, so it counts too --
        # otherwise it is a free enumeration probe. Invalid ids
        # count as well: probing which ids exist is the attack.
        bucket = _order_rate_hits
    else:
        return await call_next(request)
    client_ip = _client_ip(request)
    retry_after = _check_rate_limit(client_ip, hits_by_ip=bucket)
    if retry_after is not None:
        return JSONResponse(
            status_code=429,
            content={"detail": "Too many requests, try again shortly."},
            headers={"Retry-After": str(retry_after)},
        )
    return await call_next(request)



class SecurityHeadersMiddleware:
    """Stamp no-store / nosniff / no-referrer on every response.

    Ticket answers and thread history carry customer order data
    (status, tracking numbers) and the conversation itself,
    so no browser or intermediary cache may store them:
    Cache-Control: no-store. X-Content-Type-Options: nosniff keeps a
    JSON body from being sniffed as HTML if a client renders it in a
    page, and Referrer-Policy: no-referrer keeps thread/order ids in
    URLs out of outbound referrers. Pure ASGI and added last
    (outermost) so error responses raised by inner middleware -- the
    413 body cap, the 429 rate limit -- carry the headers too, not
    just successful route responses. A header the downstream app set
    deliberately is never overwritten: the SSE stream's own
    Cache-Control: no-cache stays as sent.
    """

    _HEADERS = (
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
    )

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers.extend(
                    (name, value)
                    for name, value in self._HEADERS
                    if name not in present
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Added last so it wraps every other middleware: 413/429 error
# responses carry the security headers too.
app.add_middleware(SecurityHeadersMiddleware)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled error path=%s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "internal error", "request_id": request_id_var.get()},
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_response(thread_id: str, state: dict[str, Any]) -> TicketResponse:
    citations = []
    order = state.get("order")
    if order is not None:
        from app.shopdata import order_summary_text

        citations.append(
            Citation(
                source=f"orders/{order['id']}",
                chunk=0,
                text=order_summary_text(order),
            )
        )
    citations.extend(
        Citation(source=s["source"], chunk=s["chunk"], text=s["text"])
        for s in state.get("policy_snippets", [])
    )
    verification = state.get("verification", {}) or {}
    refused = bool(state.get("refused"))
    return TicketResponse(
        thread_id=thread_id,
        reply=state.get("draft", ""),
        intent=state.get("intent", ""),
        urgency=state.get("urgency", ""),
        escalated=bool(state.get("escalated")),
        refused=refused,
        handoff=state.get("handoff"),
        order=(
            public_order_view(order) if order is not None else None
        ),
        # A refusal is built from no source; never cite for it.
        citations=[] if refused else citations,
        route=state.get("route", ""),
        retries=int(state.get("retries", 0)),
        verified=bool(verification.get("passed")),
        mode=_agent_mode,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


# HEAD is declared explicitly on every read route: current
# FastAPI/Starlette no longer auto-adds it to @app.get routes
# (verified in agent-observability this morning: HEAD 405), so
# health probes, caches and link checkers using HEAD got a 405
# from routes that exist. api_route with both methods keeps the
# handler -- and its auth/rate-limit behaviour -- identical.
@app.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", mode=_agent_mode)


@app.api_route("/ready", methods=["GET", "HEAD"], response_model=ReadyResponse)
def ready():
    retrieval_available = bool(_retriever and _retriever.available())
    # "ok" needs both halves: the LLM and policy retrieval. With a
    # key but an empty/broken docs index the agent still drafts,
    # but policy answers come back uncited -- reporting "ok" told
    # an orchestrator trusting the status field that a citation-
    # less instance was fully ready. HTTP stays 200: degraded is a
    # state to surface, and keyword mode already reports it that
    # way. (vietnamese-rag-chatbot closed the same gap this
    # morning; this repo's status still keyed on mode alone.)
    status = (
        "ok"
        if _agent_mode == "gemini" and retrieval_available
        else "degraded"
    )
    return ReadyResponse(
        status=status, mode=_agent_mode, retrieval_available=retrieval_available
    )


def _normalize_order_id(order_id: str) -> str:
    """Canonical display id, or 422 naming the problem.

    Customers copy the id as shown on their confirmation — "#1002",
    sometimes padded — and the ticket path already accepts that form
    (the triage extracts the digits out of "#1002"). This endpoint
    used the raw path segment as the lookup key, so
    ``GET /orders/%231002`` 404ed on an order that exists, while a
    non-numeric or overlong id — which can never exist, display ids
    are numeric — got a misleading 404 (with the raw input echoed
    back) instead of a 422 naming the client's bug. Same fix
    shopify-support-agent and agent-observability already carry;
    this repo was the last of the three order endpoints without it.
    ASCII digits only: ``str.isdigit`` also accepts e.g. Arabic-Indic
    digits, which would normalize to a key that can never match.
    """
    cleaned = order_id.strip().removeprefix("#").strip()
    if not (cleaned.isascii() and cleaned.isdigit()) or len(cleaned) > 20:
        raise HTTPException(
            status_code=422,
            detail="order_id must be the numeric order id, e.g. 1002 or #1002",
        )
    return cleaned.lstrip("0") or "0"


@app.api_route("/orders/{order_id}", methods=["GET", "HEAD"])
def get_order_endpoint(order_id: str):
    """Look up one order by id. 404 when the order does not exist."""
    normalized = _normalize_order_id(order_id)
    order = get_shop().get_order(normalized)
    if order is None:
        raise HTTPException(
            status_code=404, detail=f"Order #{normalized} not found"
        )
    return public_order_view(order)


@app.api_route("/products", methods=["GET", "HEAD"])
def list_products():
    return get_shop().products


@app.post("/tickets", response_model=TicketResponse)
def create_ticket(payload: TicketRequest):
    """Open a ticket: triage it, gather facts, draft a reply (or
    escalate). Starts a new thread unless ``thread_id`` is given."""
    agent = get_agent()
    thread_id = payload.thread_id or str(uuid.uuid4())
    with _agent_lock:
        state = run_ticket(agent, payload.ticket, thread_id)
    logger.info(
        "ticket thread=%s intent=%s urgency=%s escalated=%s retries=%d",
        thread_id,
        state.get("intent"),
        state.get("urgency"),
        state.get("escalated"),
        state.get("retries", 0),
    )
    return _to_response(thread_id, state)


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


# State keys safe and useful as live progress. The draft text, the full
# order record and the message history stay out of progress events —
# they arrive once, verified, in the final "done" payload.
_PROGRESS_KEYS = ("intent", "urgency", "route", "order_id", "escalated", "refused", "retries", "guardrail_blocked", "guardrail_rule")


def _progress_payload(node: str, update: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"node": node}
    for key in _PROGRESS_KEYS:
        if key in update:
            payload[key] = update[key]
    verification = update.get("verification") or {}
    if "passed" in verification:
        payload["verified"] = bool(verification["passed"])
    snippets = update.get("policy_snippets") or []
    if snippets:
        payload["sources"] = [s["source"] for s in snippets]
    return payload


@app.post("/tickets/stream")
def create_ticket_stream(payload: TicketRequest):
    """Same ticket as ``POST /tickets``, streamed as Server-Sent Events.

    A ticket is up to two LLM calls plus a verify retry; without
    streaming the client stares at a spinner for all of it. Events:
    ``node`` per graph node as it finishes (triage routed it, order
    found, draft written, verified — progress only, no draft text),
    then one ``done`` event carrying the full ``TicketResponse``,
    identical to what ``POST /tickets`` returns. A failure mid-run is
    an ``error`` event: the 200 and its headers are already sent, so
    the stream itself has to say it broke.
    """
    agent = get_agent()
    thread_id = payload.thread_id or str(uuid.uuid4())

    def events():
        # The checkpointer holds one connection: hold the agent lock
        # for the whole stream, not just until the response starts.
        with _agent_lock:
            try:
                for node, update in stream_ticket(agent, payload.ticket, thread_id):
                    if node == "__done__":
                        response = _to_response(thread_id, update)
                        logger.info(
                            "ticket(stream) thread=%s intent=%s escalated=%s retries=%d",
                            thread_id,
                            response.intent,
                            response.escalated,
                            response.retries,
                        )
                        yield _sse("done", response.model_dump())
                    else:
                        yield _sse("node", _progress_payload(node, update))
            except Exception:
                logger.exception("ticket stream failed thread=%s", thread_id)
                yield _sse("error", {"detail": "internal error", "thread_id": thread_id})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat", response_model=TicketResponse)
def chat(payload: ChatRequest):
    """Follow-up message in an existing thread. The agent remembers
    the conversation (and the order) from the earlier turns."""
    agent = get_agent()
    if not get_thread_messages(agent, payload.thread_id):
        raise HTTPException(
            status_code=404,
            detail=f"Thread {payload.thread_id} not found — open a ticket first",
        )
    with _agent_lock:
        state = run_ticket(agent, payload.message, payload.thread_id)
    return _to_response(payload.thread_id, state)


def _require_admin(x_admin_token: str | None) -> None:
    """Gate an operator read behind ADMIN_TOKEN when it is set.

    Thread history is the customer's conversation verbatim, and
    thread_id is client-chosen (a widget may well send "my-thread"),
    so an unauthenticated GET /threads/{id} lets anyone who can reach
    the port read -- or probe for -- other people's tickets by
    guessing ids. Setting ADMIN_TOKEN for production now closes that
    read; unset means local/demo mode, where it stays open as before.
    Same constant-time UTF-8 compare as shopify-support-agent's
    /admin/docs and agent-observability's trace reads: ``!=`` leaks
    the matched prefix through timing, and compare_digest on str
    raises TypeError on a non-ASCII header (a 500 where a wrong token
    is a plain 401).
    """
    if settings.admin_token and not hmac.compare_digest(
        (x_admin_token or "").encode("utf-8"),
        settings.admin_token.encode("utf-8"),
    ):
        raise HTTPException(status_code=401, detail="Invalid admin token")


@app.api_route("/threads/{thread_id}", methods=["GET", "HEAD"])
def get_thread(thread_id: str, x_admin_token: str | None = Header(default=None)):
    """Conversation history for a thread (proves the memory works).

    Requires ``X-Admin-Token`` when ``ADMIN_TOKEN`` is set; the check
    runs before id validation/existence so thread ids cannot be
    probed (401, never 404/422, for an unauthenticated caller).
    """
    _require_admin(x_admin_token)
    # Same normalization as the POST bodies: a thread created from
    # "  my-thread  " is stored as "my-thread", so a padded GET must
    # find it instead of 404ing on the unstripped checkpoint key.
    # Blank/overlong ids are a client bug (422), not a missing thread.
    try:
        thread_id = _validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    agent = get_agent()
    messages = get_thread_messages(agent, thread_id)
    if not messages:
        raise HTTPException(status_code=404, detail=f"Thread {thread_id} not found")
    return {"thread_id": thread_id, "messages": messages}
