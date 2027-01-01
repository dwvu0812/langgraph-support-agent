"""HEAD on the read routes mirrors GET instead of 405ing.

Current FastAPI/Starlette no longer auto-adds HEAD to ``@app.get``
routes (verified in agent-observability: HEAD answered 405 on routes
that exist), so health probes, caches and link checkers that probe
with HEAD were told these endpoints do not accept the method. The
five read routes now declare GET+HEAD explicitly; the handler -- and
with it the /threads admin gate and the /orders rate-limit bucket --
is the same code path as GET.
"""

import pytest

import main as app_main


@pytest.fixture(autouse=True)
def clean_order_rate_state():
    # HEAD /orders/{id} counts in the order bucket; start empty so a
    # neighbouring test's probes cannot turn this into a 429.
    app_main._order_rate_hits.clear()
    yield
    app_main._order_rate_hits.clear()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/health", 200),
        ("/ready", 200),
        ("/products", 200),
        ("/orders/1002", 200),
        # Unknown thread: the route answers (404), it does not 405.
        ("/threads/no-such-thread", 404),
    ],
)
def test_head_mirrors_get_status(api_client, path, expected):
    assert api_client.get(path).status_code == expected
    resp = api_client.head(path)
    assert resp.status_code == expected
    assert resp.content == b""


def test_head_health_headers_match_get(api_client):
    get_resp = api_client.get("/health")
    head_resp = api_client.head("/health")
    assert head_resp.status_code == 200
    assert head_resp.headers["content-type"] == get_resp.headers["content-type"]
    assert head_resp.headers["cache-control"] == "no-store"


def test_head_threads_keeps_admin_gate(api_client, monkeypatch):
    monkeypatch.setattr(app_main.settings, "admin_token", "secret")
    # No token: HEAD must not become a free existence probe.
    assert api_client.head("/threads/anything").status_code == 401
    resp = api_client.head(
        "/threads/anything", headers={"X-Admin-Token": "secret"}
    )
    assert resp.status_code == 404
