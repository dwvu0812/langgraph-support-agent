"""Operator settings must actually take effect.

Regression cover for dead config: ``MAX_TICKET_LENGTH``,
``GEMINI_MODEL`` and ``LLM_TIMEOUT_SECONDS`` were documented in
``.env.example`` and parsed into ``Settings`` but never wired into
the request models or the LLM builder, so setting them changed
nothing (the ticket cap was a hardcoded 2000).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import app.llm as llm_module
import main as app_main
from main import ChatRequest, Settings, TicketRequest


def test_default_cap_rejects_over_2000() -> None:
    assert TicketRequest(ticket="x" * 2000).ticket == "x" * 2000
    with pytest.raises(ValidationError):
        TicketRequest(ticket="x" * 2001)


def test_lowered_cap_applies_to_ticket_and_chat(monkeypatch) -> None:
    monkeypatch.setattr(app_main.settings, "max_ticket_length", 10)
    assert TicketRequest(ticket="x" * 10).ticket == "x" * 10
    with pytest.raises(ValidationError, match="MAX_TICKET_LENGTH"):
        TicketRequest(ticket="x" * 11)
    with pytest.raises(ValidationError, match="MAX_TICKET_LENGTH"):
        ChatRequest(thread_id="t1", message="x" * 11)


def test_raised_cap_allows_longer_than_old_hardcoded_limit(monkeypatch) -> None:
    monkeypatch.setattr(app_main.settings, "max_ticket_length", 5000)
    assert len(TicketRequest(ticket="x" * 3000).ticket) == 3000


def test_cap_enforced_over_http(api_client, monkeypatch) -> None:
    monkeypatch.setattr(app_main.settings, "max_ticket_length", 10)
    resp = api_client.post("/tickets", json={"ticket": "x" * 11})
    assert resp.status_code == 422


def test_settings_read_env(monkeypatch) -> None:
    monkeypatch.setenv("MAX_TICKET_LENGTH", "123")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    settings = Settings()
    assert settings.max_ticket_length == 123
    assert settings.llm_timeout_seconds == 7
    assert settings.gemini_model == "gemini-test-model"


@pytest.mark.parametrize(
    "env", ["MAX_TICKET_LENGTH", "LLM_TIMEOUT_SECONDS", "RATE_LIMIT_PER_MINUTE"]
)
def test_non_positive_settings_fail_at_startup(monkeypatch, env: str) -> None:
    monkeypatch.setenv(env, "0")
    with pytest.raises(ValueError, match="must be >= 1"):
        Settings()


@pytest.mark.parametrize(
    "env", ["MAX_TICKET_LENGTH", "LLM_TIMEOUT_SECONDS", "RATE_LIMIT_PER_MINUTE"]
)
def test_non_integer_env_names_the_variable(monkeypatch, env: str) -> None:
    # Bare int() raised "invalid literal for int()" naming no knob,
    # so the operator could not tell which setting was typo'd.
    monkeypatch.setenv(env, "abc")
    with pytest.raises(ValueError, match=f"{env} must be an integer"):
        Settings()


@pytest.mark.parametrize("raw", ["1.5", "nan", "inf", ""])
def test_float_like_timeout_env_rejected(monkeypatch, raw: str) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", raw)
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS must be an integer"):
        Settings()


@pytest.mark.parametrize(
    "kwargs", [{"max_ticket_length": True}, {"llm_timeout_seconds": 1.5}]
)
def test_bool_and_float_settings_rejected(kwargs: dict) -> None:
    # bool is an int subclass and float caps compare fine, so both
    # used to slip past the >= 1 ordering check.
    with pytest.raises(ValueError, match="must be an integer"):
        Settings(**kwargs)


def test_make_llm_passes_model_and_timeout(monkeypatch) -> None:
    captured: dict = {}

    class FakeGemini:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "load_gemini_key", lambda: "fake-key")
    monkeypatch.setattr(llm_module, "GeminiAgentLLM", FakeGemini)
    _, mode = llm_module.make_llm(tools=[], model="gemini-test-model", timeout=7)
    assert mode == "gemini"
    assert captured["model"] == "gemini-test-model"
    assert captured["timeout"] == 7


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "shop.example.com",
        "https://shop.example.com/app",
        "https://user:pass@shop.example.com",
    ],
)
def test_invalid_cors_origins_fail_at_startup(monkeypatch, origin: str) -> None:
    # Credentialed CORS + "*" is rejected by browsers, and a
    # schemeless / path-carrying origin never equals an Origin
    # header: both used to start fine and break the widget silently.
    monkeypatch.setenv("CORS_ORIGINS", origin)
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings()


def test_cors_origins_normalized(monkeypatch) -> None:
    # The trailing slash people copy from the browser bar is the
    # one harmless typo: strip it (and duplicates) instead of
    # failing startup or never matching.
    monkeypatch.setenv(
        "CORS_ORIGINS",
        "https://shop.example.com/, http://localhost:3000,https://shop.example.com",
    )
    assert Settings().cors_origins == [
        "https://shop.example.com",
        "http://localhost:3000",
    ]


# TRUST_PROXY_HEADERS decides whether X-Forwarded-For may key the
# rate-limit bucket. Default off (directly exposed, the header is
# spoofable); a typo must fail at startup instead of silently
# picking a side -- the wrong side either re-opens spoofing or puts
# every proxied customer back in one bucket.
def test_trust_proxy_headers_default_off(monkeypatch) -> None:
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert Settings().trust_proxy_headers is False


@pytest.mark.parametrize(
    "raw,expected",
    [("true", True), ("1", True), ("false", False), ("off", False)],
)
def test_trust_proxy_headers_env_values(monkeypatch, raw, expected) -> None:
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    assert Settings().trust_proxy_headers is expected


@pytest.mark.parametrize("raw", ["ture", ""])
def test_trust_proxy_headers_invalid_env_fails_naming_variable(
    monkeypatch, raw
) -> None:
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    with pytest.raises(ValueError, match="TRUST_PROXY_HEADERS"):
        Settings()


@pytest.mark.parametrize("value", ["false", 1])
def test_trust_proxy_headers_direct_non_bool_fails(value) -> None:
    # "false" is truthy: direct construction must not open XFF
    # spoofing while the operator believes it is off.
    with pytest.raises(TypeError, match="TRUST_PROXY_HEADERS"):
        Settings(trust_proxy_headers=value)


# LOG_LEVEL was passed straight to logger.setLevel, so a typo
# crashed startup with logging's "Unknown level" naming no knob.
@pytest.mark.parametrize("raw", ["VERBOSE", "INF0", ""])
def test_invalid_log_level_env_fails_naming_variable(monkeypatch, raw) -> None:
    monkeypatch.setenv("LOG_LEVEL", raw)
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings()


@pytest.mark.parametrize(
    "raw,expected", [(" debug ", "DEBUG"), ("warn", "WARN")]
)
def test_log_level_normalized(monkeypatch, raw, expected) -> None:
    # Case/padding are the harmless variants people copy from a
    # dashboard; normalize instead of crashing on them.
    monkeypatch.setenv("LOG_LEVEL", raw)
    assert Settings().log_level == expected


# Padding copied from a dashboard must not turn a blank secret into
# a set one: whitespace-only GEMINI_API_KEY reported mode "gemini"
# while every call failed auth, and whitespace-only ADMIN_TOKEN
# locked the operator out of /threads (no header can match it).
@pytest.mark.parametrize(
    "env,attr", [("GEMINI_API_KEY", "gemini_api_key"), ("ADMIN_TOKEN", "admin_token")]
)
def test_whitespace_only_secret_env_is_unset(monkeypatch, env, attr) -> None:
    monkeypatch.setenv(env, "   ")
    assert getattr(Settings(), attr) is None


@pytest.mark.parametrize(
    "env,attr", [("GEMINI_API_KEY", "gemini_api_key"), ("ADMIN_TOKEN", "admin_token")]
)
def test_padded_secret_env_is_stripped(monkeypatch, env, attr) -> None:
    monkeypatch.setenv(env, "  s3cret  ")
    assert getattr(Settings(), attr) == "s3cret"


def test_blank_gemini_model_env_fails_naming_variable(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "  ")
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        Settings()


def test_padded_gemini_model_env_is_stripped(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", " gemini-test-model ")
    assert Settings().gemini_model == "gemini-test-model"


def test_load_gemini_key_strips_padding(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "  fake-key  ")
    assert llm_module.load_gemini_key() == "fake-key"
