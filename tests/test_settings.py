"""Operator config must actually take effect and fail loudly if wrong.

MAX_QUESTION_LENGTH used to be dead above 2000: ChatRequest hardcoded
max_length=2000, so raising the env var still 422'd in the model
before the settings check in _chat_events could run. The model now
keeps only an abuse ceiling and the operator cap is enforced in the
pipeline; invalid settings fail at startup instead of per request.
"""

import math

import pytest

import main
from main import Settings
from tests.conftest import make_client


def test_raised_cap_accepts_question_over_2000(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 5000)
    client, _ = make_client(monkeypatch)
    question = "Where is my order #1001? " + "please " * 400
    assert 2000 < len(question) < 5000
    resp = client.post("/chat", json={"question": question})
    assert resp.status_code == 200
    assert "1001" in resp.json()["answer"]


def test_default_cap_rejects_over_2000_with_cap_named(monkeypatch):
    client, _ = make_client(monkeypatch)
    resp = client.post("/chat", json={"question": "x" * 2001})
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_lowered_cap_is_enforced(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 10)
    client, _ = make_client(monkeypatch)
    resp = client.post("/chat", json={"question": "x" * 11})
    assert resp.status_code == 400
    assert "10" in resp.json()["detail"]


def test_history_turn_over_cap_is_rejected(monkeypatch):
    client, _ = make_client(monkeypatch)
    resp = client.post(
        "/chat",
        json={
            "question": "Where is my order #1001?",
            "history": [{"role": "user", "content": "x" * 2001}],
        },
    )
    assert resp.status_code == 400
    assert "history" in resp.json()["detail"]


def test_abuse_ceiling_still_bounds_the_model(monkeypatch):
    monkeypatch.setattr(
        main.settings,
        "max_question_length",
        main.ABSOLUTE_MAX_QUESTION_LENGTH,
    )
    client, _ = make_client(monkeypatch)
    resp = client.post(
        "/chat",
        json={"question": "x" * (main.ABSOLUTE_MAX_QUESTION_LENGTH + 1)},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_question_length": 0},
        {"max_question_length": main.ABSOLUTE_MAX_QUESTION_LENGTH + 1},
        {"rate_limit_per_minute": 0},
        {"llm_timeout_seconds": 0},
        {"retrieval_top_k": 0},
        {"alert_error_rate": 0},
        {"alert_error_rate": 1.5},
        {"alert_refusal_rate": 0},
        {"alert_min_samples": 0},
        {"alert_p95_latency_ms": 0},
        {"alert_avg_cost_usd_per_request": -0.01},
    ],
)
def test_invalid_settings_fail_at_startup(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_valid_settings_construct():
    settings = Settings(max_question_length=5000, alert_error_rate=1)
    assert settings.max_question_length == 5000

@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"llm_timeout_seconds": math.nan}, "LLM_TIMEOUT_SECONDS"),
        ({"llm_timeout_seconds": math.inf}, "LLM_TIMEOUT_SECONDS"),
        ({"retrieval_min_bm25_score": math.nan}, "RETRIEVAL_MIN_BM25_SCORE"),
        ({"retrieval_min_bm25_score": math.inf}, "RETRIEVAL_MIN_BM25_SCORE"),
        ({"trace_retention_days": math.nan}, "TRACE_RETENTION_DAYS"),
        ({"trace_retention_days": math.inf}, "TRACE_RETENTION_DAYS"),
        ({"trace_retention_days": 0}, "TRACE_RETENTION_DAYS"),
        ({"alert_p95_latency_ms": math.nan}, "ALERT_P95_LATENCY_MS"),
        ({"alert_p95_latency_ms": math.inf}, "ALERT_P95_LATENCY_MS"),
        (
            {"alert_avg_cost_usd_per_request": math.nan},
            "ALERT_AVG_COST_USD_PER_REQUEST",
        ),
        (
            {"alert_avg_cost_usd_per_request": math.inf},
            "ALERT_AVG_COST_USD_PER_REQUEST",
        ),
    ],
)
def test_non_finite_float_settings_fail_at_startup(kwargs, name):
    # float("nan")/float("inf") parse fine from the environment and NaN
    # comparisons are all False, so ordering checks alone let them boot.
    with pytest.raises(ValueError, match=name):
        Settings(**kwargs)


def test_gemini_embedding_honours_configured_timeout(monkeypatch):
    # embed_text hardcoded timeout=60 while every other provider call
    # used settings.llm_timeout_seconds, so the operator knob silently
    # did not bound embedding calls during ingest/retrieval.
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"embedding": {"values": [0.1, 0.2]}}'

    def fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(main.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(main.settings, "llm_timeout_seconds", 7.5)
    monkeypatch.setattr(main.urllib.request, "urlopen", fake_urlopen)
    assert main.embed_text("hello") == [0.1, 0.2]
    assert seen["timeout"] == 7.5
