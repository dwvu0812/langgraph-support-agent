"""API: tickets, multi-turn chat, threads, health, catalog."""

import uuid


def test_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["mode"] == "keyword"


def test_ready_reports_degraded_without_key(api_client):
    resp = api_client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"  # keyword fallback, no Gemini key
    assert body["retrieval_available"] is True


def test_ready_ok_needs_gemini_and_retrieval(api_client):
    import main as app_main

    app_main._agent_mode = "gemini"
    resp = api_client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] == "gemini"
    assert body["retrieval_available"] is True


def test_ready_degraded_when_gemini_but_no_retriever(api_client):
    import main as app_main

    app_main._agent_mode = "gemini"
    app_main._retriever = None
    resp = api_client.get("/ready")
    # Degraded is a state to surface, not a failure: HTTP stays 200.
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["retrieval_available"] is False


def test_ready_degraded_when_retrieval_unavailable(api_client):
    import main as app_main

    class EmptyRetriever:
        def available(self):
            return False

    app_main._agent_mode = "gemini"
    app_main._retriever = EmptyRetriever()
    resp = api_client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["retrieval_available"] is False


def test_create_ticket_order(api_client):
    resp = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "order_status"
    assert body["order"]["id"] == "1002"
    assert "shipped" in body["reply"]
    assert body["verified"] is True
    assert body["escalated"] is False
    assert body["refused"] is False
    assert body["thread_id"]


def test_create_ticket_blank_is_422(api_client):
    assert api_client.post("/tickets", json={"ticket": "   "}).status_code == 422
    assert api_client.post("/tickets", json={}).status_code == 422


def test_chat_follow_up_uses_memory(api_client):
    first = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    thread_id = first.json()["thread_id"]
    second = api_client.post(
        "/chat", json={"thread_id": thread_id, "message": "What's the tracking number?"}
    )
    assert second.status_code == 200
    assert "784512369014" in second.json()["reply"]


def test_chat_unknown_thread_is_404(api_client):
    resp = api_client.post(
        "/chat", json={"thread_id": str(uuid.uuid4()), "message": "hello"}
    )
    assert resp.status_code == 404


def test_thread_history_endpoint(api_client):
    first = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    thread_id = first.json()["thread_id"]
    api_client.post("/chat", json={"thread_id": thread_id, "message": "Thanks!"})
    resp = api_client.get(f"/threads/{thread_id}")
    assert resp.status_code == 200
    messages = resp.json()["messages"]
    assert len(messages) == 4
    assert messages[0]["content"] == "Where is my order #1002?"


def test_thread_history_unknown_is_404(api_client):
    assert api_client.get(f"/threads/{uuid.uuid4()}").status_code == 404


def test_escalation_via_api(api_client):
    resp = api_client.post(
        "/tickets",
        json={"ticket": "This is the third time my order arrived damaged. I want a manager now."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalated"] is True
    assert body["handoff"] is not None
    assert body["handoff"]["urgency"] == "high"


def test_escalation_handoff_context_via_api(api_client):
    resp = api_client.post(
        "/tickets",
        json={
            "ticket": "My order #1002 arrived damaged for the third time. "
            "I want a manager now."
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalated"] is True
    assert body["handoff"]["order_id"] == "1002"
    assert "1002" in body["handoff"]["order_summary"]
    assert body["handoff"]["policy_sources"]
    # Handoff context is not a reply citation.
    assert body["citations"] == []
    assert body["order"] is None


def test_escalation_reply_in_thread_and_followup(api_client):
    # The handoff reply must be in the thread history a client reads
    # back, and still there after a follow-up turn — before the fix
    # /threads showed only the customer's complaint.
    resp = api_client.post(
        "/tickets",
        json={
            "ticket": "My order #1002 arrived damaged for the third time. "
            "I want a manager now."
        },
    )
    body = resp.json()
    assert body["escalated"] is True
    thread_id = body["thread_id"]
    messages = api_client.get(f"/threads/{thread_id}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == body["reply"]

    follow = api_client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Where is my order #1002?"},
    )
    assert follow.status_code == 200
    messages = api_client.get(f"/threads/{thread_id}").json()["messages"]
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[1]["content"] == body["reply"]


def test_get_order(api_client):
    assert api_client.get("/orders/1002").status_code == 200
    assert api_client.get("/orders/1002").json()["status"] == "shipped"
    assert api_client.get("/orders/9999").status_code == 404


def test_public_order_view_drops_customer_and_total(api_client):
    # Order ids are sequential and nothing verifies the caller owns
    # the order: GET /orders/{id} and TicketResponse.order must not
    # hand out the customer name or the order total to whoever walks
    # #1001, #1002, ... Status/tracking (the actual question) stay.
    body = api_client.get("/orders/1002").json()
    assert "customer" not in body
    assert "total" not in body
    assert "test_order" not in body
    assert body["status"] == "shipped"
    assert body["tracking_number"]

    resp = api_client.post(
        "/tickets", json={"ticket": "Where is my order #1002?"}
    )
    assert resp.status_code == 200
    ticket = resp.json()
    assert "customer" not in ticket["order"]
    assert "total" not in ticket["order"]
    assert "Order total" not in ticket["reply"]
    assert all("Order total" not in c["text"] for c in ticket["citations"])


def test_get_order_accepts_display_form(api_client):
    # Customers copy "#1002" from their confirmation; the ticket path
    # already accepts it, so the lookup endpoint must too.
    for path in ("/orders/%231002", "/orders/%20%231002%20", "/orders/01002"):
        resp = api_client.get(path)
        assert resp.status_code == 200, path
        assert resp.json()["status"] == "shipped"


def test_get_order_rejects_non_numeric_id(api_client):
    # A non-numeric id can never exist: 422 naming the client's bug,
    # not a 404 that sends it hunting for a missing order.
    resp = api_client.get("/orders/abc")
    assert resp.status_code == 422
    assert "numeric order id" in resp.json()["detail"]


def test_get_order_rejects_overlong_and_unicode_digit_ids(api_client):
    assert api_client.get("/orders/" + "1" * 21).status_code == 422
    # Arabic-Indic digits pass str.isdigit() but can never match a
    # stored display id.
    assert api_client.get("/orders/%D9%A1%D9%A0%D9%A0%D9%A2").status_code == 422


def test_list_products(api_client):
    resp = api_client.get("/products")
    assert resp.status_code == 200
    assert len(resp.json()) == 30


def test_out_of_scope_ticket_is_structured_refusal(api_client):
    resp = api_client.post(
        "/tickets", json={"ticket": "What's the weather in Paris tomorrow?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "out_of_scope"
    assert body["refused"] is True
    assert body["citations"] == []  # a refusal cites no source
    assert body["escalated"] is False


def test_refused_flag_resets_next_turn_same_thread(api_client):
    first = api_client.post(
        "/tickets", json={"ticket": "Do you accept Bitcoin?"}
    )
    assert first.json()["refused"] is True
    thread_id = first.json()["thread_id"]
    second = api_client.post(
        "/chat",
        json={"thread_id": thread_id, "message": "Where is my order #1002?"},
    )
    assert second.status_code == 200
    # No stale refusal leaks from the previous turn.
    assert second.json()["refused"] is False
    assert "shipped" in second.json()["reply"]


def _parse_sse(text):
    """[(event, payload_dict), ...] from a Server-Sent Events body."""
    import json

    events = []
    for block in text.strip().split("\n\n"):
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        events.append((event, data))
    return events


def test_ticket_stream_emits_node_progress_then_done(api_client):
    resp = api_client.post(
        "/tickets/stream", json={"ticket": "Where is my order #1002?"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    node_events = [data for event, data in events if event == "node"]
    nodes = [data["node"] for data in node_events]
    # Real graph progress, in run order — guardrail screen first,
    # then triage, verify last.
    assert nodes[0] == "guardrail"
    assert nodes[1] == "triage"
    assert "lookup_order" in nodes
    assert nodes[-1] == "verify_reply"
    assert node_events[0]["guardrail_blocked"] is False
    assert node_events[1]["intent"] == "order_status"
    # Progress events carry no draft text; the reply arrives verified,
    # once, in "done" — same shape POST /tickets returns.
    assert all("draft" not in data and "reply" not in data for data in node_events)
    assert events[-1][0] == "done"
    done = events[-1][1]
    assert done["order"]["id"] == "1002"
    assert "shipped" in done["reply"]
    assert done["verified"] is True
    assert done["refused"] is False
    assert done["thread_id"]


def test_ticket_stream_refusal_is_structured_in_done(api_client):
    resp = api_client.post(
        "/tickets/stream",
        json={"ticket": "What's the weather in Paris tomorrow?"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[-1][0] == "done"
    done = events[-1][1]
    assert done["intent"] == "out_of_scope"
    assert done["refused"] is True
    assert done["citations"] == []


def test_ticket_stream_blank_is_422(api_client):
    assert api_client.post("/tickets/stream", json={"ticket": "   "}).status_code == 422
    assert api_client.post("/tickets/stream", json={}).status_code == 422


def test_unknown_field_is_422_not_silently_dropped(api_client):
    # A misspelled "threadId" used to be ignored, silently starting a
    # new thread and losing the memory the client meant to continue.
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is my order #1002?", "threadId": "abc"},
    )
    assert resp.status_code == 422
    resp = api_client.post(
        "/chat",
        json={"thread_id": "abc", "message": "hi", "mesage": "hi"},
    )
    assert resp.status_code == 422


def test_customer_field_is_not_silently_dropped(api_client):
    # "customer" was accepted and discarded — it never reached the
    # agent or the handoff. Sending it is now a loud 422, not a
    # false promise that the agent knows who the customer is.
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is my order #1002?", "customer": "An"},
    )
    assert resp.status_code == 422


def test_blank_or_overlong_thread_id_is_422(api_client):
    assert api_client.post(
        "/tickets", json={"ticket": "hi", "thread_id": "   "}
    ).status_code == 422
    assert api_client.post(
        "/chat", json={"thread_id": "   ", "message": "hi"}
    ).status_code == 422
    assert api_client.post(
        "/chat", json={"thread_id": "x" * 129, "message": "hi"}
    ).status_code == 422


def test_thread_id_is_stripped_consistently(api_client):
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is my order #1002?", "thread_id": "  my-thread  "},
    )
    assert resp.status_code == 200
    assert resp.json()["thread_id"] == "my-thread"
    assert api_client.get("/threads/my-thread").status_code == 200


def test_thread_history_get_strips_padded_thread_id(api_client):
    # POST stores the stripped id; a padded GET used to look up the
    # unstripped checkpoint key and 404 on a thread that exists.
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is my order #1002?", "thread_id": "  padded-get  "},
    )
    assert resp.status_code == 200
    got = api_client.get("/threads/%20%20padded-get%20%20")
    assert got.status_code == 200
    assert got.json()["thread_id"] == "padded-get"
    assert got.json()["messages"]


def test_thread_history_blank_or_overlong_id_is_422_not_404(api_client):
    # Blank/overlong ids can never exist (POST rejects them), so they
    # are a client bug to name, not a missing thread to hunt for.
    assert api_client.get("/threads/%20%20%20").status_code == 422
    assert api_client.get(f"/threads/{'x' * 129}").status_code == 422


def test_request_id_valid_client_id_is_echoed(api_client):
    """Bounded, log-safe ids (UUID/ULID/service style) pass through,
    including the 128-char boundary and padded form."""
    for raw, expected in [
        ("550e8400-e29b-41d4-a716-446655440000",
         "550e8400-e29b-41d4-a716-446655440000"),
        ("svc.checkout:eu-1_2", "svc.checkout:eu-1_2"),
        ("a" * 128, "a" * 128),
        ("  abc-123  ", "abc-123"),
    ]:
        resp = api_client.get("/health", headers={"X-Request-ID": raw})
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == expected


def test_request_id_overlong_client_id_is_replaced(api_client):
    """An overlong id must not round-trip into the response header
    and every JSON log line; a generated UUID replaces it."""
    for raw in ["a" * 129, "a" * 5000]:
        resp = api_client.get("/health", headers={"X-Request-ID": raw})
        assert resp.status_code == 200
        echoed = resp.headers["X-Request-ID"]
        assert echoed != raw
        assert len(echoed) == 36  # generated UUID


def test_request_id_unsafe_client_id_is_replaced(api_client):
    """Ids with spaces/quotes/slashes (or a non-alphanumeric start)
    are not log-safe tokens, so they are replaced, not echoed."""
    for raw in ["has space", 'quote"x', "slash/x", "-leading"]:
        resp = api_client.get("/health", headers={"X-Request-ID": raw})
        assert resp.status_code == 200
        echoed = resp.headers["X-Request-ID"]
        assert echoed != raw
        assert len(echoed) == 36  # generated UUID


def test_oversized_body_is_413_before_parsing(api_client):
    """A body far past the byte cap is rejected on every ticket path,
    with the limit named and X-Request-ID still set — the character
    caps only run after parsing, so this is the bound that stops a
    huge POST from being buffered whole."""
    import main

    cap = main._max_body_bytes()
    huge = b'{"ticket": "' + b"x" * (cap + 1) + b'"}'
    for path in ("/tickets", "/tickets/stream", "/chat"):
        resp = api_client.post(
            path, content=huge, headers={"Content-Type": "application/json"}
        )
        assert resp.status_code == 413
        assert str(cap) in resp.json()["detail"]
        assert resp.headers["X-Request-ID"]


def test_oversized_chunked_body_is_counted_as_it_streams(api_client):
    """No Content-Length to trust on a chunked body: bytes are
    counted on the way in, so splitting the payload changes nothing."""
    import main

    cap = main._max_body_bytes()
    chunk = b"x" * 4096

    def gen():
        yield b'{"ticket": "'
        sent = 0
        while sent <= cap:
            yield chunk
            sent += len(chunk)
        yield b'"}'

    resp = api_client.post(
        "/tickets", content=gen(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_under_cap_body_is_replayed_intact(api_client):
    """Whitespace-padded, unicode-escaped JSON under the cap reaches
    the handler byte-for-byte and answers normally."""
    raw = '{  "ticket" : "Where is my order #1002? caf\\u00e9"  }'
    resp = api_client.post(
        "/tickets", content=raw.encode(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 200
    assert resp.json()["order"]["id"] == "1002"


def test_worst_case_legitimate_body_stays_under_cap(monkeypatch):
    """A ticket at MAX_TICKET_LENGTH plus a 128-char thread_id, every
    character \\uXXXX-escaped, must fit — and raising the operator
    cap raises the byte cap with it."""
    import json

    import main

    worst = json.dumps(
        {"ticket": "\u00e9" * main.settings.max_ticket_length,
         "thread_id": "a" * 128}
    ).encode()
    assert len(worst) < main._max_body_bytes()
    before = main._max_body_bytes()
    monkeypatch.setattr(main.settings, "max_ticket_length", 100000)
    assert main._max_body_bytes() > before
    worst_big = json.dumps(
        {"ticket": "\u00e9" * 100000, "thread_id": "a" * 128}
    ).encode()
    assert len(worst_big) < main._max_body_bytes()


def test_security_headers_on_health(api_client):
    resp = api_client.get("/health")
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["Referrer-Policy"] == "no-referrer"


def test_security_headers_on_ticket_answer(api_client):
    """Ticket answers carry tracking numbers; they must
    never be stored by a browser or intermediary cache."""
    resp = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_security_headers_on_413(api_client):
    """The body-cap 413 is raised by inner middleware; the security
    headers wrap it because that middleware is outermost."""
    import main

    cap = main._max_body_bytes()
    huge = b'{"ticket": "' + b"x" * (cap + 1) + b'"}'
    resp = api_client.post(
        "/tickets", content=huge, headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 413
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_security_headers_keep_stream_cache_control(api_client):
    """The SSE stream sets its own Cache-Control: no-cache; a header
    the downstream app set deliberately is never overwritten, while
    the missing security headers are still stamped."""
    resp = api_client.post(
        "/tickets/stream", json={"ticket": "Where is my order #1002?"}
    )
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-cache"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["Referrer-Policy"] == "no-referrer"


def test_thread_history_requires_admin_token_when_set(api_client, monkeypatch):
    import main

    first = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    thread_id = first.json()["thread_id"]
    monkeypatch.setattr(main.settings, "admin_token", "s3cret")
    # Missing, wrong and non-ASCII tokens are all a plain 401, and an
    # unknown id is 401 before it is 404 (no probing thread ids).
    assert api_client.get(f"/threads/{thread_id}").status_code == 401
    assert (
        api_client.get(
            f"/threads/{thread_id}", headers={"X-Admin-Token": "wrong"}
        ).status_code
        == 401
    )
    assert (
        api_client.get(
            f"/threads/{thread_id}", headers={"X-Admin-Token": "s\u00e9cret".encode("latin-1")}
        ).status_code
        == 401
    )
    assert api_client.get(f"/threads/{uuid.uuid4()}").status_code == 401
    ok = api_client.get(
        f"/threads/{thread_id}", headers={"X-Admin-Token": "s3cret"}
    )
    assert ok.status_code == 200
    assert ok.json()["messages"]


def test_thread_history_open_without_admin_token(api_client, monkeypatch):
    import main

    monkeypatch.setattr(main.settings, "admin_token", None)
    first = api_client.post("/tickets", json={"ticket": "Where is my order #1002?"})
    thread_id = first.json()["thread_id"]
    assert api_client.get(f"/threads/{thread_id}").status_code == 200
