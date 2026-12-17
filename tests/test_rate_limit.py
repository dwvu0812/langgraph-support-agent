"""Rate limiter: sliding window, honest Retry-After, bounded memory.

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
    monkeypatch.setattr(app_main.settings, "rate_limit_per_minute", 3)
    yield
    app_main._rate_hits.clear()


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
