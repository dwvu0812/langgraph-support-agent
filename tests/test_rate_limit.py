"""Rate limiter: sliding window, honest Retry-After, bounded memory, proxy IP.

The middleware had no tests and always answered ``Retry-After: 60``
even when the window opened sooner; ``_rate_hits`` also kept an entry
for every IP ever seen. These tests pin the fixed behaviour with an
injected clock, plus one end-to-end 429 through the API.
"""

import pytest

import main as app_main


@pytest.fixture(autouse=True)
def clean_rate_state(monkeypatch):
    app_main._rate_hits.clear()
    app_main._order_rate_hits.clear()
    monkeypatch.setattr(app_main.settings, "rate_limit_per_minute", 3)
    yield
    app_main._rate_hits.clear()
    app_main._order_rate_hits.clear()


def test_allows_up_to_the_limit_then_blocks():
    for i in range(3):
        assert app_main._check_rate_limit("1.2.3.4", now=100.0 + i) is None
    assert app_main._check_rate_limit("1.2.3.4", now=103.0) is not None


def test_retry_after_is_time_until_oldest_hit_expires():
    for i in range(3):
        app_main._check_rate_limit("1.2.3.4", now=100.0 + i)
    # Oldest hit at t=100 leaves the 60s window at t=160; at t=145 the
    # client only has to wait 15s, not the old flat 60.
    assert app_main._check_rate_limit("1.2.3.4", now=145.0) == 15


def test_window_slides_and_stale_ips_are_pruned():
    for i in range(3):
        app_main._check_rate_limit("1.2.3.4", now=100.0 + i)
    app_main._check_rate_limit("5.6.7.8", now=100.0)
    # At t=161 every earlier hit is outside the window: the first IP is
    # allowed again and the other IP's entry is gone, not kept forever.
    assert app_main._check_rate_limit("1.2.3.4", now=161.0) is None
    assert "5.6.7.8" not in app_main._rate_hits


def test_limit_is_per_client_ip():
    for i in range(3):
        app_main._check_rate_limit("1.2.3.4", now=100.0 + i)
    assert app_main._check_rate_limit("9.9.9.9", now=103.0) is None


def test_api_returns_429_with_retry_after(api_client, monkeypatch):
    monkeypatch.setattr(app_main.settings, "rate_limit_per_minute", 2)
    for _ in range(2):
        resp = api_client.post("/tickets", json={"ticket": "Where is order #1002?"})
        assert resp.status_code == 200
    resp = api_client.post("/tickets", json={"ticket": "Where is order #1002?"})
    assert resp.status_code == 429
    assert 1 <= int(resp.headers["Retry-After"]) <= 60
    # Health checks are not rate limited.
    assert api_client.get("/health").status_code == 200


def test_forwarded_for_ignored_by_default(api_client, monkeypatch):
    # Directly exposed, X-Forwarded-For is client-supplied text:
    # varying it must not mint a fresh bucket per request.
    monkeypatch.setattr(app_main.settings, "trust_proxy_headers", False)
    for i in range(3):
        resp = api_client.post(
            "/tickets",
            json={"ticket": "Where is order #1002?"},
            headers={"X-Forwarded-For": f"10.0.0.{i}"},
        )
        assert resp.status_code == 200
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is order #1002?"},
        headers={"X-Forwarded-For": "10.0.0.99"},
    )
    assert resp.status_code == 429


def test_trusted_proxy_buckets_by_rightmost_forwarded_ip(api_client, monkeypatch):
    # Behind one proxy hop the TCP peer is the proxy, so without
    # this every customer shared one bucket. The rightmost entry is
    # the address the proxy saw; a spoofed prefix left of it is
    # ignored, and a different real client is unaffected.
    monkeypatch.setattr(app_main.settings, "trust_proxy_headers", True)
    for i in range(3):
        resp = api_client.post(
            "/tickets",
            json={"ticket": "Where is order #1002?"},
            headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"},
        )
        assert resp.status_code == 200
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is order #1002?"},
        headers={"X-Forwarded-For": "10.9.9.9, 203.0.113.7"},
    )
    assert resp.status_code == 429
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is order #1002?"},
        headers={"X-Forwarded-For": "203.0.113.8"},
    )
    assert resp.status_code == 200


def test_trusted_proxy_malformed_forwarded_falls_back_to_peer(
    api_client, monkeypatch
):
    # Garbage in the header must not become its own bucket (that
    # would be a fresh allowance per distinct garbage string).
    monkeypatch.setattr(app_main.settings, "trust_proxy_headers", True)
    for i in range(3):
        resp = api_client.post(
            "/tickets",
            json={"ticket": "Where is order #1002?"},
            headers={"X-Forwarded-For": f"not-an-ip-{i}"},
        )
        assert resp.status_code == 200
    resp = api_client.post(
        "/tickets",
        json={"ticket": "Where is order #1002?"},
        headers={"X-Forwarded-For": "still-not-an-ip"},
    )
    assert resp.status_code == 429


def test_cors_preflight_does_not_burn_quota(api_client):
    # The rate limiter wraps CORS and filtered by path only, so the
    # browser's OPTIONS preflight counted as a ticket hit: every
    # widget message cost two hits against the limit, and once a
    # customer was limited the preflight itself got a CORS-less 429
    # the browser reports as a CORS error instead of the real
    # Retry-After. Preflights must pass free, limited or not.
    preflight = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
    }
    for _ in range(5):
        resp = api_client.options("/tickets", headers=preflight)
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == (
            "http://localhost:3000"
        )
    # Bucket untouched: the full allowance of 3 POSTs still works.
    for _ in range(3):
        resp = api_client.post(
            "/tickets", json={"ticket": "Where is order #1002?"}
        )
        assert resp.status_code == 200
    resp = api_client.post(
        "/tickets", json={"ticket": "Where is order #1002?"}
    )
    assert resp.status_code == 429
    # Even while limited, the preflight succeeds so the browser can
    # send the real request and read the honest 429.
    resp = api_client.options("/tickets", headers=preflight)
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == (
        "http://localhost:3000"
    )


def test_wrong_method_does_not_burn_quota(api_client):
    # GET on a POST-only path is a 405 that never reaches the graph;
    # it must not consume the allowance real tickets need.
    for path in ("/tickets", "/tickets/stream", "/chat"):
        for _ in range(3):
            assert api_client.get(path).status_code == 405
    for _ in range(3):
        resp = api_client.post(
            "/tickets", json={"ticket": "Where is order #1002?"}
        )
        assert resp.status_code == 200


def test_order_lookup_is_rate_limited(api_client):
    # GET /orders/{id} is unauthenticated and ids are sequential:
    # unlimited, anyone walks 1001, 1002, ... harvesting status and
    # tracking for every order. It must 429 like the ticket paths.
    for order_id in (1001, 1002, 1003):
        assert api_client.get(f"/orders/{order_id}").status_code == 200
    resp = api_client.get("/orders/1004")
    assert resp.status_code == 429
    assert 1 <= int(resp.headers["Retry-After"]) <= 60
    # Probing a nonexistent/invalid id counts too -- finding which
    # ids exist is the enumeration itself.
    assert api_client.get("/orders/9999").status_code == 429


def test_order_bucket_is_independent_from_tickets(api_client):
    # Separate buckets: exhausting order lookups must not lock the
    # customer out of filing a ticket, and vice versa.
    for _ in range(3):
        assert api_client.get("/orders/1002").status_code == 200
    assert api_client.get("/orders/1002").status_code == 429
    resp = api_client.post(
        "/tickets", json={"ticket": "Where is order #1002?"}
    )
    assert resp.status_code == 200


def test_order_preflight_and_wrong_method_are_free(api_client):
    # Only GET/HEAD do the lookup. A preflight or a POST (405) must
    # not burn the allowance, mirroring the ticket paths.
    preflight = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "GET",
    }
    for _ in range(5):
        assert (
            api_client.options("/orders/1002", headers=preflight).status_code
            == 200
        )
        assert api_client.post("/orders/1002").status_code == 405
    for _ in range(3):
        assert api_client.get("/orders/1002").status_code == 200
    # HEAD runs the same lookup, so it is not a free probe either.
    assert api_client.head("/orders/1002").status_code == 429
