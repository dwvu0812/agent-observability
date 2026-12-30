"""Tests for the observability core: cost math, percentiles, token
estimation, the SQLite trace store, and the Langfuse JSONL export.
No network, no API key."""

import json
import math
import time

from app.observability import (
    Span,
    SpanTimer,
    Trace,
    TraceStore,
    cost_usd,
    estimate_tokens,
    export_traces_jsonl,
    percentile,
    price_for,
    trace_to_langfuse_events,
)


def test_estimate_tokens_is_len_over_4():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2  # ceil(5/4)
    assert estimate_tokens("x" * 100) == 25


def test_cost_usd_gemini_list_prices():
    # gemini-3.5-flash-lite: $0.30/1M in, $2.50/1M out.
    assert cost_usd("gemini-3.5-flash-lite", 1_000_000, 0) == 0.30
    assert cost_usd("gemini-3.5-flash-lite", 0, 1_000_000) == 2.50
    assert cost_usd("gemini-3.5-flash-lite", 1_000, 100) == 0.00055


def test_cost_usd_gpt4o_mini_rates():
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75


def test_cost_usd_unknown_model_falls_back_to_default_rates():
    # Unknown model: same rates as the default (documented fallback).
    assert cost_usd("some-future-model", 1_000_000, 0) == cost_usd(
        "gemini-3.5-flash-lite", 1_000_000, 0
    )


def test_price_for_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_3_5_FLASH_LITE_INPUT_USD_PER_M", "1.00")
    assert price_for("gemini-3.5-flash-lite")["input"] == 1.00


def test_percentile_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 100
    assert percentile(values, 100) == 100
    assert percentile([], 50) is None
    assert percentile([7], 95) == 7


def test_percentile_unsorted_input():
    assert percentile([30, 10, 20], 50) == 20


def test_span_timer_records_duration():
    trace = Trace(question="q")
    with SpanTimer(trace, "retrieve", {"top_k": 3}):
        time.sleep(0.01)
    assert len(trace.spans) == 1
    span = trace.spans[0]
    assert span.name == "retrieve"
    assert span.duration_ms >= 5
    assert span.attributes["top_k"] == 3


def test_trace_store_roundtrip(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    trace = Trace(
        request_id="r1", question="Where is my order #1001?",
        answer="Order #1001 was delivered.", model="order-lookup",
        prompt_version="v1", status="ok", latency_ms=12.5,
        spans=[Span(name="tool_call", duration_ms=3.0,
                    attributes={"tool": "order_lookup"})],
    )
    store.save_trace(trace)
    assert store.count_traces() == 1
    got = store.get_trace(trace.trace_id)
    assert got is not None
    assert got["question"] == "Where is my order #1001?"
    assert got["status"] == "ok"
    assert len(got["spans"]) == 1
    assert got["spans"][0]["name"] == "tool_call"
    assert got["spans"][0]["attributes"]["tool"] == "order_lookup"
    assert store.get_trace("nope") is None


def test_trace_store_list_newest_first(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i in range(3):
        store.save_trace(Trace(question=f"q{i}", created_at=1000.0 + i))
    listed = store.list_traces()
    assert [t["question"] for t in listed] == ["q2", "q1", "q0"]


def test_metrics_aggregates(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i, lat in enumerate([100, 200, 300, 400]):
        store.save_trace(Trace(
            question=f"q{i}", model="gemini-3.5-flash-lite",
            prompt_version="v1", status="ok",
            tokens_in=1000, tokens_out=100, latency_ms=lat,
            cost_usd=cost_usd("gemini-3.5-flash-lite", 1000, 100),
        ))
    m = store.metrics()
    assert m["total_requests"] == 4
    assert m["latency_ms"]["p50"] == 200
    assert m["latency_ms"]["p95"] == 400
    assert m["total_tokens_in"] == 4000
    assert m["total_tokens_out"] == 400
    assert m["avg_cost_usd_per_request"] == round(4 * 0.00055 / 4, 6)
    assert m["by_prompt_version"] == {"v1": 4}
    assert m["by_status"] == {"ok": 4}


def test_metrics_empty_store(tmp_path):
    m = TraceStore(tmp_path / "t.db").metrics()
    assert m["total_requests"] == 0
    assert m["latency_ms"]["p50"] is None
    assert m["avg_cost_usd_per_request"] == 0.0
    assert m["breakdowns"] == {"model": {}, "prompt_version": {}}


def test_metrics_breakdown_compares_prompt_versions(tmp_path):
    # The operator question: did v2 change cost / latency / refusals?
    # Top-level averages cannot answer it; the breakdown must.
    store = TraceStore(tmp_path / "t.db")
    for lat, status in [(100, "ok"), (300, "refused")]:
        store.save_trace(Trace(
            question="q", model="gemini-3.5-flash-lite", prompt_version="v1",
            status=status, tokens_in=1000, tokens_out=100,
            latency_ms=lat, cost_usd=0.001,
        ))
    for lat, status in [(50, "ok"), (150, "ok"), (200, "error"), (400, "refused")]:
        store.save_trace(Trace(
            question="q", model="gpt-4o-mini", prompt_version="v2",
            status=status, tokens_in=500, tokens_out=50,
            latency_ms=lat, cost_usd=0.0005,
        ))
    m = store.metrics()
    v1 = m["breakdowns"]["prompt_version"]["v1"]
    v2 = m["breakdowns"]["prompt_version"]["v2"]
    assert v1["requests"] == 2 and v1["refusal_rate"] == 0.5
    assert v1["avg_cost_usd_per_request"] == 0.001
    assert v1["latency_ms"] == {"p50": 100, "p95": 300}
    assert v2["requests"] == 4 and v2["refusal_rate"] == 0.25
    assert v2["error_rate"] == 0.25 and v2["errors"] == 1
    assert v2["total_cost_usd"] == 0.002
    assert v2["total_tokens_in"] == 2000 and v2["total_tokens_out"] == 200
    # Count dicts stay for backward compatibility.
    assert m["by_prompt_version"] == {"v1": 2, "v2": 4}


def test_metrics_breakdown_by_model_and_unknown_group(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(Trace(question="q", latency_ms=10, cost_usd=0.0))
    store.save_trace(Trace(
        question="q", model="gpt-4o-mini", prompt_version="v1",
        status="ok", latency_ms=90, cost_usd=0.002,
    ))
    m = store.metrics()
    assert set(m["breakdowns"]["model"]) == {"unknown", "gpt-4o-mini"}
    assert m["breakdowns"]["model"]["unknown"]["requests"] == 1
    assert m["breakdowns"]["prompt_version"]["unknown"]["refusal_rate"] == 0.0


def test_metrics_breakdown_sums_match_totals(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i in range(6):
        store.save_trace(Trace(
            question=f"q{i}", model="gemini-3.5-flash-lite" if i % 2 else "gpt-4o-mini",
            prompt_version="v1" if i < 3 else "v2", status="ok",
            tokens_in=100 * i, tokens_out=10 * i,
            latency_ms=100 + i, cost_usd=0.001 * i,
        ))
    m = store.metrics()
    for dim in ("model", "prompt_version"):
        groups = m["breakdowns"][dim].values()
        assert sum(g["requests"] for g in groups) == m["total_requests"]
        assert sum(g["total_tokens_in"] for g in groups) == m["total_tokens_in"]
        assert abs(
            sum(g["total_cost_usd"] for g in groups) - m["total_cost_usd"]
        ) < 1e-9


def _streamed_trace(model, ttft):
    return Trace(
        question="q", model=model, prompt_version="v1", status="ok",
        latency_ms=500, cost_usd=0.001,
        spans=[Span(name="llm", duration_ms=400,
                    attributes={"streamed": True, "ttft_ms": ttft})],
    )


def test_metrics_ttft_aggregates_streamed_traces_only(tmp_path):
    # TTFT exists only on streamed traces that emitted a visible
    # token. The aggregate must cover that subset (count says how
    # big it is), ignore null / malformed values instead of dying,
    # and split by model in the breakdown.
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(_streamed_trace("gemini-3.5-flash-lite", 100))
    store.save_trace(_streamed_trace("gemini-3.5-flash-lite", 300))
    store.save_trace(_streamed_trace("gpt-4o-mini", 200))
    store.save_trace(_streamed_trace("gpt-4o-mini", None))  # held refusal
    store.save_trace(_streamed_trace("gpt-4o-mini", "fast"))  # malformed
    store.save_trace(Trace(question="q", model="gpt-4o-mini",
                           prompt_version="v1", status="ok",
                           latency_ms=500, cost_usd=0.001))  # not streamed
    m = store.metrics()
    assert m["total_requests"] == 6
    assert m["ttft_ms"] == {
        "count": 3, "p50": 200, "p95": 300, "min": 100, "max": 300,
    }
    gemini = m["breakdowns"]["model"]["gemini-3.5-flash-lite"]
    assert gemini["ttft_ms"] == {"count": 2, "p50": 100, "p95": 300}
    gpt = m["breakdowns"]["model"]["gpt-4o-mini"]
    assert gpt["requests"] == 4
    assert gpt["ttft_ms"] == {"count": 1, "p50": 200, "p95": 200}


def test_metrics_ttft_empty_without_streamed_traces(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(Trace(question="q", latency_ms=10, cost_usd=0.0))
    m = store.metrics()
    assert m["ttft_ms"] == {
        "count": 0, "p50": None, "p95": None, "min": None, "max": None,
    }
    assert TraceStore(tmp_path / "e.db").metrics()["ttft_ms"]["count"] == 0


def test_metrics_ttft_scoped_by_window(tmp_path):
    now = 1_800_000_000.0
    store = TraceStore(tmp_path / "t.db")
    old = _streamed_trace("gpt-4o-mini", 900)
    old.created_at = now - 48 * 3600
    store.save_trace(old)
    fresh = _streamed_trace("gpt-4o-mini", 120)
    fresh.created_at = now - 3600
    store.save_trace(fresh)
    m = store.metrics(window_hours=24, now=now)
    assert m["total_requests"] == 1
    assert m["ttft_ms"]["count"] == 1
    assert m["ttft_ms"]["p50"] == 120
    assert store.metrics(now=now)["ttft_ms"]["count"] == 2


def test_eval_run_roundtrip(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    run = {
        "run_id": "live_v1_20261202-120000", "started_at": 1700000000.0,
        "mode": "live", "model": "gemini-3.5-flash-lite",
        "prompt_version": "v1", "total": 34, "passed": 32,
        "accuracy": 32 / 34, "judge_passed": 2, "judge_total": 3,
        "results": [{"question": "q", "passed": True}],
    }
    store.save_eval_run(run)
    runs = store.list_eval_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == run["run_id"]
    assert runs[0]["results"][0]["passed"] is True


def test_langfuse_events_shape():
    trace = Trace(
        question="q", answer="a", model="gemini-3.5-flash-lite",
        prompt_version="v1", status="ok", tokens_in=10, tokens_out=5,
        spans=[Span(name="retrieve", duration_ms=12.0,
                    attributes={"best_bm25_score": 8.5})],
    )
    events = trace_to_langfuse_events(trace)
    assert events[0]["type"] == "trace-create"
    assert events[0]["body"]["id"] == trace.trace_id
    assert events[0]["body"]["metadata"]["prompt_version"] == "v1"
    assert events[1]["type"] == "span-create"
    assert events[1]["body"]["traceId"] == trace.trace_id
    assert events[1]["body"]["name"] == "retrieve"
    assert events[1]["body"]["startTime"].endswith("Z")


def test_export_jsonl_roundtrip(tmp_path):
    trace = Trace(question="q", answer="a", spans=[Span(name="llm", duration_ms=1.0)])
    out = tmp_path / "out.jsonl"
    n = export_traces_jsonl([trace], out)
    assert n == 2  # 1 trace-create + 1 span-create
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["type"] == "trace-create"
    assert lines[1]["type"] == "span-create"


def test_alerts_breach_and_flag_worst_traces_first(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(Trace(question="fast cheap", latency_ms=100, cost_usd=0.001))
    store.save_trace(Trace(question="slow", latency_ms=9000, cost_usd=0.001))
    store.save_trace(Trace(question="pricey", latency_ms=100, cost_usd=0.05))
    store.save_trace(Trace(question="slow and pricey", latency_ms=20000, cost_usd=0.02))

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01
    )

    assert result["status"] == "alert"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["p95_latency_ms"]["observed"] == 20000
    assert checks["p95_latency_ms"]["breached"] is True
    assert checks["avg_cost_usd_per_request"]["breached"] is True
    assert result["flagged_count"] == 3
    # Worst threshold ratio first: "pricey" is 5x its cost threshold,
    # "slow and pricey" 4x latency, "slow" 1.8x latency.
    assert [t["question"] for t in result["flagged_traces"]] == [
        "pricey", "slow and pricey", "slow",
    ]
    reasons = {t["question"]: t["reasons"] for t in result["flagged_traces"]}
    assert reasons["slow"] == ["latency"]
    assert reasons["pricey"] == ["cost"]
    assert reasons["slow and pricey"] == ["latency", "cost"]


def test_alerts_flag_individual_trace_while_aggregate_ok(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i in range(39):
        store.save_trace(Trace(question=f"q{i}", latency_ms=100, cost_usd=0.0))
    store.save_trace(Trace(question="one slow", latency_ms=9000, cost_usd=0.0))

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01, limit=0
    )

    # p95 of 40 traces (nearest-rank) is the 38th value: still 100 ms,
    # so the aggregate is healthy - but the slow trace is still flagged.
    assert result["status"] == "ok"
    assert result["flagged_count"] == 1
    assert result["flagged_traces"] == []  # limit=0 truncates the list only


def test_alerts_empty_store_and_invalid_thresholds(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01
    )
    assert result["status"] == "ok"
    assert result["total_requests"] == 0
    assert result["checks"][0]["observed"] is None
    assert result["flagged_traces"] == []

    for kwargs in (
        {"p95_latency_threshold_ms": 0, "avg_cost_threshold_usd": 0.01},
        {"p95_latency_threshold_ms": 5000, "avg_cost_threshold_usd": -1},
        {"p95_latency_threshold_ms": math.nan, "avg_cost_threshold_usd": 0.01},
        {"p95_latency_threshold_ms": math.inf, "avg_cost_threshold_usd": 0.01},
        {"p95_latency_threshold_ms": 5000, "avg_cost_threshold_usd": math.nan},
        {"p95_latency_threshold_ms": 5000, "avg_cost_threshold_usd": math.inf},
        {
            "p95_latency_threshold_ms": 5000,
            "avg_cost_threshold_usd": 0.01,
            "error_rate_threshold": 1.5,
        },
        {
            "p95_latency_threshold_ms": 5000,
            "avg_cost_threshold_usd": 0.01,
            "min_samples": 0,
        },
    ):
        try:
            store.alerts(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_alerts_error_rate_breach_flags_error_traces(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i in range(18):
        store.save_trace(Trace(question=f"ok{i}", latency_ms=100, cost_usd=0.0))
    for i in range(2):
        store.save_trace(
            Trace(question=f"boom{i}", status="error", latency_ms=100, cost_usd=0.0)
        )

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01
    )

    # 2/20 = 10% errors > 5% default, at exactly the sample floor.
    assert result["status"] == "alert"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["error_rate"]["observed"] == 0.1
    assert checks["error_rate"]["count"] == 2
    assert checks["error_rate"]["evaluated"] is True
    assert checks["error_rate"]["breached"] is True
    assert checks["refusal_rate"]["breached"] is False
    assert [t["question"] for t in result["flagged_traces"]] == ["boom0", "boom1"]
    assert all(t["reasons"] == ["error"] for t in result["flagged_traces"])


def test_alerts_refusal_rate_breach_without_flagging_refusals(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    for i in range(12):
        store.save_trace(Trace(question=f"ok{i}", latency_ms=100, cost_usd=0.0))
    for i in range(8):
        store.save_trace(
            Trace(question=f"no{i}", status="refused", latency_ms=100, cost_usd=0.0)
        )

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01
    )

    # 8/20 = 40% refusals > 30% default: the rate alerts, but a single
    # refusal is correct behaviour, so none is flagged individually.
    assert result["status"] == "alert"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["refusal_rate"]["observed"] == 0.4
    assert checks["refusal_rate"]["breached"] is True
    assert checks["error_rate"]["breached"] is False
    assert result["flagged_traces"] == []


def test_alerts_rate_checks_wait_for_min_samples(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(
        Trace(question="only one, and it failed", status="error",
              latency_ms=100, cost_usd=0.0)
    )

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01
    )

    # 100% error rate on a single request must not page anyone; the
    # observed rate is still reported, marked not evaluated. The
    # error trace itself is still flagged for drill-down.
    assert result["status"] == "ok"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["error_rate"]["observed"] == 1.0
    assert checks["error_rate"]["evaluated"] is False
    assert checks["error_rate"]["breached"] is False
    assert [t["reasons"] for t in result["flagged_traces"]] == [["error"]]


def test_alerts_p95_ttft_breach_at_sample_floor(tmp_path):
    # Streaming getting slower must alert on its own: total latency
    # can stay under its threshold while time-to-first-token rots.
    store = TraceStore(tmp_path / "t.db")
    for _ in range(20):
        trace = _streamed_trace("gpt-4o-mini", 3000)
        trace.latency_ms = 4000
        store.save_trace(trace)

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01,
        p95_ttft_threshold_ms=2000,
    )

    assert result["status"] == "alert"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["p95_latency_ms"]["breached"] is False
    assert checks["p95_ttft_ms"]["observed"] == 3000
    assert checks["p95_ttft_ms"]["samples"] == 20
    assert checks["p95_ttft_ms"]["evaluated"] is True
    assert checks["p95_ttft_ms"]["breached"] is True
    assert result["flagged_count"] == 20
    assert all(t["reasons"] == ["ttft"] for t in result["flagged_traces"])
    assert all(t["ttft_ms"] == 3000 for t in result["flagged_traces"])


def test_alerts_p95_ttft_waits_for_streamed_min_samples(tmp_path):
    # The floor counts streamed traces only: 30 non-streamed traces
    # must not make a p95 over 3 streams look evaluated. The slow
    # streams are still flagged individually for drill-down.
    store = TraceStore(tmp_path / "t.db")
    for i in range(30):
        store.save_trace(Trace(question=f"q{i}", latency_ms=100, cost_usd=0.0))
    for _ in range(3):
        trace = _streamed_trace("gpt-4o-mini", 9000)
        trace.latency_ms = 9500
        store.save_trace(trace)

    result = store.alerts(
        p95_latency_threshold_ms=20000, avg_cost_threshold_usd=0.01,
        p95_ttft_threshold_ms=2000,
    )

    assert result["status"] == "ok"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["p95_ttft_ms"]["observed"] == 9000
    assert checks["p95_ttft_ms"]["samples"] == 3
    assert checks["p95_ttft_ms"]["evaluated"] is False
    assert checks["p95_ttft_ms"]["breached"] is False
    assert result["flagged_count"] == 3
    assert all(t["reasons"] == ["ttft"] for t in result["flagged_traces"])


def test_alerts_p95_ttft_no_streamed_traces_and_invalid_threshold(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(Trace(question="q", latency_ms=100, cost_usd=0.0))
    store.save_trace(_streamed_trace("gpt-4o-mini", None))  # held refusal
    store.save_trace(_streamed_trace("gpt-4o-mini", "fast"))  # malformed

    result = store.alerts(
        p95_latency_threshold_ms=5000, avg_cost_threshold_usd=0.01,
        p95_ttft_threshold_ms=2000,
    )

    assert result["status"] == "ok"
    checks = {c["name"]: c for c in result["checks"]}
    assert checks["p95_ttft_ms"]["observed"] is None
    assert checks["p95_ttft_ms"]["samples"] == 0
    assert checks["p95_ttft_ms"]["evaluated"] is False
    assert checks["p95_ttft_ms"]["breached"] is False
    assert result["flagged_traces"] == []

    for bad in (0, -1, math.nan, math.inf):
        try:
            store.alerts(
                p95_latency_threshold_ms=5000,
                avg_cost_threshold_usd=0.01,
                p95_ttft_threshold_ms=bad,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for ttft={bad}")
