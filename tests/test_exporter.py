"""Tests for the Langfuse exporter: no-op without keys, real SDK
send when keys are set (against an unreachable host — must not raise).
"""

import json

from app.observability import LangfuseExporter, Trace, export_traces_jsonl


def test_exporter_disabled_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    exporter = LangfuseExporter(public_key=None, secret_key=None)
    assert exporter.enabled is False
    # No-op: returns False, never touches the network.
    assert exporter.send_trace(Trace(question="q")) is False


def test_exporter_enabled_with_keys(monkeypatch):
    exporter = LangfuseExporter(public_key="pk-test", secret_key="sk-test")
    assert exporter.enabled is True


def test_exporter_send_to_dead_host_does_not_raise(monkeypatch):
    # Keys set, host unreachable: the SDK queues the spans and flush
    # fails asynchronously (logged, retried) — send_trace itself must
    # never raise, so observability can never break the request path.
    # The return value only says the SDK *accepted* the trace for
    # async export, not that Langfuse received it.
    exporter = LangfuseExporter(
        public_key="pk-test", secret_key="sk-test",
        host="http://127.0.0.1:9",
    )
    assert exporter.enabled is True
    result = exporter.send_trace(Trace(question="q", answer="a"))
    assert isinstance(result, bool)


def test_jsonl_export_is_langfuse_ingestion_shape(tmp_path):
    trace = Trace(question="q", answer="a")
    out = tmp_path / "t.jsonl"
    export_traces_jsonl([trace], out)
    events = [json.loads(line) for line in out.read_text().splitlines()]
    assert events[0]["type"] == "trace-create"
    assert events[0]["body"]["name"] == "chat"
    assert events[0]["body"]["input"] == {"question": "q"}
