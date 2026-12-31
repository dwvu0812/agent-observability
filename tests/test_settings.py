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
        {"alert_p95_ttft_ms": 0},
        {"alert_avg_cost_usd_per_request": -0.01},
        {"alert_avg_cost_usd_per_request": 0},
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
        ({"alert_p95_ttft_ms": math.nan}, "ALERT_P95_TTFT_MS"),
        ({"alert_p95_ttft_ms": math.inf}, "ALERT_P95_TTFT_MS"),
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


@pytest.mark.parametrize(
    "name",
    [
        "RETRIEVAL_TOP_K",
        "MAX_QUESTION_LENGTH",
        "RATE_LIMIT_PER_MINUTE",
        "ALERT_MIN_SAMPLES",
    ],
)
def test_non_integer_env_knob_names_the_variable(monkeypatch, name):
    # Bare int(os.getenv(...)) crashed startup with "invalid literal
    # for int()" naming none of the integer knobs, so the operator
    # could not tell which setting was typo'd.
    monkeypatch.setenv(name, "abc")
    with pytest.raises(ValueError, match=name):
        Settings()


def test_empty_integer_env_knob_names_the_variable(monkeypatch):
    monkeypatch.setenv("MAX_QUESTION_LENGTH", "")
    with pytest.raises(ValueError, match="MAX_QUESTION_LENGTH"):
        Settings()


@pytest.mark.parametrize(
    "name",
    [
        "RETRIEVAL_MIN_BM25_SCORE",
        "LLM_TIMEOUT_SECONDS",
        "ALERT_P95_LATENCY_MS",
        "ALERT_AVG_COST_USD_PER_REQUEST",
        "ALERT_ERROR_RATE",
        "ALERT_REFUSAL_RATE",
    ],
)
def test_non_numeric_float_env_knob_names_the_variable(monkeypatch, name):
    monkeypatch.setenv(name, "abc")
    with pytest.raises(ValueError, match=name):
        Settings()


@pytest.mark.parametrize(
    ("name", "raw"),
    [("TRACE_RETENTION_DAYS", "abc"), ("TRACE_MAX_TRACES", "1.5")],
)
def test_bad_optional_retention_env_names_the_variable(monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        Settings()


@pytest.mark.parametrize("value", [0, -5])
def test_non_positive_trace_max_traces_fails_at_startup(value):
    # Used to boot fine and only crash inside TraceStore on the first
    # traced request, instead of naming the knob at startup.
    with pytest.raises(ValueError, match="TRACE_MAX_TRACES"):
        Settings(trace_max_traces=value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_question_length": True},
        {"retrieval_top_k": 1.5},
        {"trace_max_traces": True},
    ],
)
def test_direct_bool_or_float_int_settings_rejected(kwargs):
    # bool is an int subclass and a float cap compares fine, so both
    # slipped past the ordering checks on direct construction.
    with pytest.raises(TypeError, match="must be an integer"):
        Settings(**kwargs)


# Credentialed CORS: browsers reject "*" + credentials, so
# CORS_ORIGINS=* booted fine and broke the frontend silently. Same
# for origins copied from a browser bar (trailing slash is
# normalized; a path or missing scheme can never equal an Origin
# header, so those fail at startup naming CORS_ORIGINS).
@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "app.example.com",  # no scheme: never equals an Origin header
        "https://app.example.com/dashboard",  # path: Origin has none
        "https://user:pass@app.example.com",  # embedded credentials
        "https://*.example.com",  # wildcard host is not an origin
        "https://app.example.com:abc",  # non-numeric port
        "https://app.example.com:99999",  # port out of range
        "",
    ],
)
def test_invalid_cors_origin_fails_at_startup(origin):
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(cors_origins=[origin])


def test_cors_wildcard_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings()


def test_cors_trailing_slash_and_duplicates_normalized():
    # The harmless copy-from-browser-bar forms are fixed, not
    # rejected: one trailing slash, surrounding spaces, repeats.
    parsed = Settings(
        cors_origins=[
            "https://app.example.com/",
            " https://app.example.com ",
            "http://localhost:3000",
        ]
    )
    assert parsed.cors_origins == [
        "https://app.example.com",
        "http://localhost:3000",
    ]


def test_empty_cors_origins_allowed():
    # No CORS at all is a legitimate deployment (same-origin only).
    assert Settings(cors_origins=[]).cors_origins == []


# TRUST_PROXY_HEADERS decides whether X-Forwarded-For may key the
# rate-limit bucket. Default off (directly exposed, the header is
# spoofable); a typo must fail at startup instead of silently
# picking a side -- the wrong side either re-opens spoofing or puts
# every proxied customer back in one bucket.
def test_trust_proxy_headers_default_off(monkeypatch):
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert Settings().trust_proxy_headers is False


@pytest.mark.parametrize(
    "raw,expected",
    [("true", True), ("1", True), ("false", False), ("off", False)],
)
def test_trust_proxy_headers_env_values(monkeypatch, raw, expected):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    assert Settings().trust_proxy_headers is expected


@pytest.mark.parametrize("raw", ["ture", ""])
def test_trust_proxy_headers_invalid_env_fails_naming_variable(
    monkeypatch, raw
):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    with pytest.raises(ValueError, match="TRUST_PROXY_HEADERS"):
        Settings()


@pytest.mark.parametrize("value", ["false", 1])
def test_trust_proxy_headers_direct_non_bool_fails(value):
    # "false" is truthy: direct construction must not open XFF
    # spoofing while the operator believes it is off.
    with pytest.raises(TypeError, match="TRUST_PROXY_HEADERS"):
        Settings(trust_proxy_headers=value)


# LOG_LEVEL went straight to logger.setLevel(.upper()): "verbose",
# set-but-empty, or " debug " crashed startup with logging's bare
# "Unknown level", naming no knob to fix. Case/space forms are
# normalized; anything else fails here naming LOG_LEVEL.
@pytest.mark.parametrize(
    "raw,expected",
    [("debug", "DEBUG"), (" Warning ", "WARNING"), ("CRITICAL", "CRITICAL")],
)
def test_log_level_normalized(raw, expected):
    assert Settings(log_level=raw).log_level == expected


@pytest.mark.parametrize("raw", ["verbose", "", "info2"])
def test_invalid_log_level_fails_naming_variable(raw):
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings(log_level=raw)


def test_invalid_log_level_env_fails_naming_variable(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings()


def test_log_level_direct_non_string_fails():
    with pytest.raises(TypeError, match="LOG_LEVEL"):
        Settings(log_level=10)
