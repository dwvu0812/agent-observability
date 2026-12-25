"""Tests for ``list_traces`` filters (status / model / prompt_version).

Drill-down is the point of storing traces: after /alerts says the
error rate breached, the operator's next call is "show me the
errors" — or one prompt version's refusals. Without filters that
means paging newest-first through healthy traces and hoping the
offenders are recent enough to appear.
"""

import pytest

import main
from app.observability import Trace, TraceStore
from tests.conftest import make_client

NOW = 1_800_000_000.0


def _store(tmp_path, traces):
    store = TraceStore(tmp_path / "t.db")
    for trace in traces:
        store.save_trace(trace)
    return store


def test_status_filter_applies_before_limit(tmp_path):
    # 60 healthy traces newer than 3 errors: filtering after the
    # limit would return an empty page for limit=2.
    store = _store(tmp_path, [
        Trace(created_at=NOW - 100 - i, status="error", question=f"e{i}")
        for i in range(3)
    ] + [
        Trace(created_at=NOW - i, status="ok") for i in range(60)
    ])
    errors = store.list_traces(limit=2, status="error")
    assert [t["question"] for t in errors] == ["e0", "e1"]
    assert all(t["status"] == "error" for t in errors)


def test_filters_are_and_combined_exact_matches(tmp_path):
    store = _store(tmp_path, [
        Trace(created_at=NOW, status="refused", model="m1",
              prompt_version="v2", question="hit"),
        Trace(created_at=NOW - 1, status="refused", model="m1",
              prompt_version="v1", question="wrong version"),
        Trace(created_at=NOW - 2, status="refused", model="m2",
              prompt_version="v2", question="wrong model"),
        Trace(created_at=NOW - 3, status="ok", model="m1",
              prompt_version="v2", question="wrong status"),
    ])
    rows = store.list_traces(
        status="refused", model="m1", prompt_version="v2"
    )
    assert [t["question"] for t in rows] == ["hit"]
    # No match is an empty list, not an error.
    assert store.list_traces(model="no-such-model") == []


def test_invalid_filters_raise_instead_of_empty_list(tmp_path):
    store = _store(tmp_path, [Trace(created_at=NOW, status="ok")])
    with pytest.raises(ValueError, match="status must be one of"):
        store.list_traces(status="errors")  # typo, not "no errors"
    with pytest.raises(ValueError, match="model"):
        store.list_traces(model="")
    with pytest.raises(ValueError, match="prompt_version"):
        store.list_traces(prompt_version="")


def test_traces_endpoint_filters_and_echoes_scope(monkeypatch):
    client, _ = make_client(monkeypatch)
    store = main.get_trace_store()
    store.save_trace(Trace(created_at=NOW, status="error",
                           model="m1", prompt_version="v2"))
    store.save_trace(Trace(created_at=NOW + 1, status="ok",
                           model="m1", prompt_version="v2"))
    body = client.get("/traces", params={"status": "error"}).json()
    assert [t["status"] for t in body["traces"]] == ["error"]
    assert body["filters"] == {
        "status": "error", "model": None, "prompt_version": None,
    }
    body = client.get("/traces").json()
    assert len(body["traces"]) == 2
    assert body["filters"] == {
        "status": None, "model": None, "prompt_version": None,
    }
    # A typo'd status or empty model 422s; neither may look like
    # "nothing stored".
    assert client.get(
        "/traces", params={"status": "errors"}
    ).status_code == 422
    assert client.get(
        "/traces", params={"model": ""}
    ).status_code == 422


def test_export_traces_filters_apply_before_limit(monkeypatch):
    # The incident-file case: errors older than `limit` newer healthy
    # traces must still export — filtering after the limit (or not at
    # all, the old behaviour) drops exactly the traces being exported.
    client, _ = make_client(monkeypatch)
    store = main.get_trace_store()
    for i in range(3):
        store.save_trace(Trace(created_at=NOW - 100 - i, status="error",
                               question=f"err-{i}"))
    for i in range(10):
        store.save_trace(Trace(created_at=NOW - i, status="ok",
                               question=f"ok-{i}"))
    body = client.get(
        "/export/traces", params={"status": "error", "limit": 2}
    ).json()
    assert body["trace_count"] == 2
    assert "err-0" in body["events"] and "err-1" in body["events"]
    assert "ok-" not in body["events"]
    assert body["filters"] == {
        "status": "error", "model": None, "prompt_version": None,
    }


def test_export_traces_filters_and_combined(monkeypatch):
    client, _ = make_client(monkeypatch)
    store = main.get_trace_store()
    store.save_trace(Trace(created_at=NOW, status="refused", model="m1",
                           prompt_version="v2", question="hit-q"))
    store.save_trace(Trace(created_at=NOW - 1, status="refused",
                           model="m1", prompt_version="v1",
                           question="wrong-version-q"))
    store.save_trace(Trace(created_at=NOW - 2, status="ok", model="m1",
                           prompt_version="v2", question="wrong-status-q"))
    body = client.get("/export/traces", params={
        "status": "refused", "model": "m1", "prompt_version": "v2",
    }).json()
    assert body["trace_count"] == 1
    assert "hit-q" in body["events"]
    assert "wrong-" not in body["events"]
    # Unfiltered export still returns everything, filters echoed null.
    body = client.get("/export/traces").json()
    assert body["trace_count"] == 3
    assert body["filters"] == {
        "status": None, "model": None, "prompt_version": None,
    }


def test_export_traces_invalid_filters_422(monkeypatch):
    client, _ = make_client(monkeypatch)
    # A typo'd status must not export an empty file that reads as
    # "no errors to export"; empty model likewise.
    assert client.get(
        "/export/traces", params={"status": "errors"}
    ).status_code == 422
    assert client.get(
        "/export/traces", params={"model": ""}
    ).status_code == 422
    assert client.get(
        "/export/traces", params={"prompt_version": ""}
    ).status_code == 422
