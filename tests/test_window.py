"""Tests for trailing-window aggregates (``window_hours``).

All-time metrics/alerts cannot answer "is the agent healthy now":
a fixed incident keeps p95 breached until retention prunes it, and
a fresh regression drowns in months of healthy traces. The window
scopes the aggregate without deleting anything.
"""

import math
import time

import pytest

import main
from app.observability import Trace, TraceStore
from tests.conftest import make_client

NOW = 1_800_000_000.0  # fixed epoch; windows are relative to it
HOUR = 3600.0


def _trace(age_hours, **kw):
    kw.setdefault("model", "m")
    kw.setdefault("prompt_version", "v1")
    kw.setdefault("latency_ms", 100.0)
    return Trace(created_at=NOW - age_hours * HOUR, **kw)


def _store(tmp_path, traces):
    store = TraceStore(tmp_path / "t.db")
    for trace in traces:
        store.save_trace(trace)
    return store


def test_metrics_window_scopes_totals_and_breakdowns(tmp_path):
    store = _store(tmp_path, [
        _trace(1, tokens_in=10, tokens_out=5, cost_usd=0.01),
        _trace(2, tokens_in=20, tokens_out=5, cost_usd=0.02, status="refused"),
        _trace(100, tokens_in=1000, tokens_out=1000, cost_usd=9.0,
               model="old-model"),
    ])
    m = store.metrics(window_hours=24, now=NOW)
    assert m["window_hours"] == 24
    assert m["window_start"] == NOW - 24 * HOUR
    assert m["total_requests"] == 2
    assert m["total_tokens_in"] == 30
    assert m["total_cost_usd"] == 0.03
    assert "old-model" not in m["breakdowns"]["model"]
    assert m["by_status"] == {"ok": 1, "refused": 1}


def test_metrics_default_is_all_time_and_boundary_is_inclusive(tmp_path):
    store = _store(tmp_path, [
        _trace(24),                 # exactly at the 24h cutoff
        _trace(24 + 1 / HOUR),      # one second outside it
        _trace(1000),
    ])
    all_time = store.metrics(now=NOW)
    assert all_time["window_hours"] is None
    assert all_time["window_start"] is None
    assert all_time["total_requests"] == 3
    assert store.metrics(window_hours=24, now=NOW)["total_requests"] == 1


def test_metrics_rejects_invalid_window(tmp_path):
    store = _store(tmp_path, [_trace(1)])
    for bad in (0, -1, math.nan, math.inf, True, "24"):
        with pytest.raises(ValueError, match="window_hours"):
            store.metrics(window_hours=bad, now=NOW)


def test_alerts_fixed_incident_ages_out_of_window(tmp_path):
    # Yesterday's incident: slow + erroring. Today: healthy.
    store = _store(tmp_path,
                   [_trace(50, latency_ms=9000.0, status="error")
                    for _ in range(30)]
                   + [_trace(1) for _ in range(30)])
    kwargs = {"p95_latency_threshold_ms": 5000,
              "avg_cost_threshold_usd": 1.0, "min_samples": 20, "now": NOW}
    assert store.alerts(**kwargs)["status"] == "alert"
    windowed = store.alerts(window_hours=24, **kwargs)
    assert windowed["status"] == "ok"
    assert windowed["window_hours"] == 24
    assert windowed["total_requests"] == 30
    assert windowed["flagged_traces"] == []


def test_alerts_fresh_regression_visible_in_window_only(tmp_path):
    # 200 healthy old traces dilute 5 slow recent ones all-time;
    # the trailing window sees only the regression.
    store = _store(tmp_path,
                   [_trace(100) for _ in range(200)]
                   + [_trace(1, latency_ms=9000.0) for _ in range(5)])
    kwargs = {"p95_latency_threshold_ms": 5000,
              "avg_cost_threshold_usd": 1.0, "now": NOW}
    assert store.alerts(**kwargs)["status"] == "ok"
    windowed = store.alerts(window_hours=24, **kwargs)
    assert windowed["status"] == "alert"
    p95 = next(c for c in windowed["checks"] if c["name"] == "p95_latency_ms")
    assert p95["observed"] == 9000.0 and p95["breached"] is True
    assert windowed["flagged_count"] == 5


def test_alerts_min_samples_counts_window_samples_only(tmp_path):
    # Enough error traces all-time to breach, but only 3 in-window:
    # the rate check must report not-evaluated, not breach on the
    # all-time sample count.
    store = _store(tmp_path,
                   [_trace(100, status="error") for _ in range(30)]
                   + [_trace(1, status="error") for _ in range(3)])
    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=1.0,
        min_samples=20, window_hours=24, now=NOW,
    )
    error_rate = next(c for c in result["checks"] if c["name"] == "error_rate")
    assert error_rate["samples"] == 3
    assert error_rate["evaluated"] is False
    assert error_rate["breached"] is False
    with pytest.raises(ValueError, match="window_hours"):
        store.alerts(p95_latency_threshold_ms=5000,
                     avg_cost_threshold_usd=1.0, window_hours=0, now=NOW)


def test_metrics_endpoint_window_param(monkeypatch):
    client, _ = make_client(monkeypatch)
    store = main.get_trace_store()
    now = time.time()
    store.save_trace(Trace(created_at=now - HOUR, latency_ms=100.0))
    store.save_trace(Trace(created_at=now - 100 * HOUR, latency_ms=100.0))
    assert client.get("/metrics").json()["total_requests"] == 2
    windowed = client.get("/metrics", params={"window_hours": 24}).json()
    assert windowed["total_requests"] == 1
    assert windowed["window_hours"] == 24
    assert windowed["window_start"] is not None
    for bad in (0, -1, 99999):
        resp = client.get("/metrics", params={"window_hours": bad})
        assert resp.status_code == 422


def test_alerts_endpoint_window_param(monkeypatch):
    client, _ = make_client(monkeypatch)
    store = main.get_trace_store()
    now = time.time()
    for _ in range(3):
        store.save_trace(Trace(created_at=now - 100 * HOUR,
                               latency_ms=9000.0, status="error"))
    store.save_trace(Trace(created_at=now - HOUR, latency_ms=100.0))
    assert client.get("/alerts").json()["status"] == "alert"
    windowed = client.get("/alerts", params={"window_hours": 24}).json()
    assert windowed["status"] == "ok"
    assert windowed["total_requests"] == 1
    assert windowed["flagged_traces"] == []
    resp = client.get("/alerts", params={"window_hours": 0})
    assert resp.status_code == 422
    # inf/nan parse as floats and pass gt=0; they must 422, not reach
    # alerts() (500) or the JSON body as Infinity.
    for params in (
        {"p95_latency_threshold_ms": "inf"},
        {"avg_cost_threshold_usd": "nan"},
        {"window_hours": "inf"},
    ):
        resp = client.get("/alerts", params=params)
        assert resp.status_code == 422, params
