"""Trace retention: opt-in age/row-cap pruning of traces + spans.

Traces store the raw question and answer, so keeping them forever is
a privacy/disk problem; but pruning also shrinks what /metrics
aggregates over, so it must never switch itself on by default.
"""

import time

import pytest

from app.observability import Span, Trace, TraceStore

DAY = 86_400


def _trace(trace_id: str, created_at: float) -> Trace:
    return Trace(
        trace_id=trace_id,
        question=f"q-{trace_id}",
        answer="a",
        created_at=created_at,
        spans=[Span(name="llm", started_at=created_at, duration_ms=1.0)],
    )


def test_retention_off_by_default_keeps_old_traces(tmp_path):
    store = TraceStore(tmp_path / "t.db")
    store.save_trace(_trace("ancient", time.time() - 365 * DAY))
    assert store.prune_traces() == 0
    assert store.count_traces() == 1


def test_age_retention_prunes_on_save_including_spans(tmp_path):
    store = TraceStore(tmp_path / "t.db", retention_days=30)
    now = time.time()
    store.save_trace(_trace("old", now - 31 * DAY))
    # Pruned in the same save, not left for a background job.
    assert store.get_trace("old") is None
    store.save_trace(_trace("fresh", now - 29 * DAY))
    assert store.get_trace("fresh") is not None
    assert store.count_traces() == 1


def test_max_traces_keeps_newest_and_drops_their_spans(tmp_path):
    store = TraceStore(tmp_path / "t.db", max_traces=3)
    now = time.time()
    for i in range(5):
        store.save_trace(_trace(f"t{i}", now + i))
    assert store.count_traces() == 3
    assert store.get_trace("t0") is None
    assert store.get_trace("t1") is None
    kept = store.get_trace("t4")
    assert kept is not None and len(kept["spans"]) == 1
    # No orphan spans survive for pruned traces.
    remaining = store.list_traces(limit=10)
    assert {t["trace_id"] for t in remaining} == {"t2", "t3", "t4"}
    assert all(len(t["spans"]) == 1 for t in remaining)


def test_prune_traces_on_existing_db_returns_deleted_count(tmp_path):
    db = tmp_path / "t.db"
    store = TraceStore(db)  # written before any policy existed
    now = time.time()
    store.save_trace(_trace("old-1", now - 90 * DAY))
    store.save_trace(_trace("old-2", now - 60 * DAY))
    store.save_trace(_trace("fresh", now))
    # Turning retention on later cleans the backlog in one call.
    configured = TraceStore(db, retention_days=30)
    assert configured.prune_traces(now=now) == 2
    assert configured.count_traces() == 1
    assert configured.prune_traces(now=now) == 0


def test_eval_runs_are_never_pruned(tmp_path):
    store = TraceStore(tmp_path / "t.db", retention_days=1, max_traces=1)
    store.save_eval_run({
        "run_id": "r1", "started_at": time.time() - 365 * DAY,
        "mode": "offline", "total": 34, "passed": 34, "accuracy": 1.0,
        "results": [],
    })
    store.save_trace(_trace("fresh", time.time()))
    assert len(store.list_eval_runs()) == 1


def test_invalid_retention_config_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="retention_days"):
        TraceStore(tmp_path / "a.db", retention_days=0)
    with pytest.raises(ValueError, match="max_traces"):
        TraceStore(tmp_path / "b.db", max_traces=-1)
