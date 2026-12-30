"""Shared fixtures: temp trace DB, fake LLM provider, fake retriever.

No API key and no Chroma database are needed: the LLM provider and
the retriever are replaced with fakes, order lookup is deterministic
(it reads data/orders.json, never the LLM), and traces go to a temp
SQLite file per test.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import RetrievalResult, RetrievedChunk, app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch, tmp_path):
    """Every test reads the shipped data and writes traces to a temp DB."""
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    monkeypatch.setattr(main.settings, "trace_db_path", str(tmp_path / "traces.db"))
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    main._shop_data.clear()
    main._rate_hits.clear()
    main._order_rate_hits.clear()
    main._trace_store = None
    main._langfuse_exporter = None
    yield
    main._shop_data.clear()
    main._rate_hits.clear()
    main._order_rate_hits.clear()
    main._trace_store = None
    main._langfuse_exporter = None
    app.dependency_overrides.clear()


class FakeProvider:
    """Fake LLM with usage metadata (the real-provider path)."""

    name = "fake:test"

    def __init__(self, answer="Fake answer", tokens_in=100, tokens_out=25):
        self.answer = answer
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.last_system_prompt = ""

    def generate(self, system_prompt: str, question: str) -> str:
        self.last_system_prompt = system_prompt
        return self.answer

    def generate_with_usage(self, system_prompt: str, question: str):
        self.last_system_prompt = system_prompt
        return self.answer, self.tokens_in, self.tokens_out, False


class FakeProviderStream:
    """Fake LLM with true token streaming (generate_stream protocol).

    fail_after=N raises a provider-style HTTPException after N token
    chunks, to exercise the mid-stream error path."""

    name = "fake:stream"

    def __init__(self, chunks=("Free ", "shipping ", "over $99."),
                 tokens_in=800, tokens_out=20, fail_after=None):
        self.chunks = chunks
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.fail_after = fail_after
        self.last_system_prompt = ""

    def generate(self, system_prompt: str, question: str) -> str:
        self.last_system_prompt = system_prompt
        return "".join(self.chunks)

    def generate_stream(self, system_prompt: str, question: str):
        from fastapi import HTTPException

        self.last_system_prompt = system_prompt
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i >= self.fail_after:
                raise HTTPException(status_code=502, detail="stream died")
            yield ("token", chunk)
        if self.fail_after is not None and self.fail_after >= len(self.chunks):
            raise HTTPException(status_code=502, detail="stream died")
        yield ("usage", (self.tokens_in, self.tokens_out, False))


class FakeProviderLegacy:
    """Fake LLM with generate() only — exercises the len/4 estimate fallback."""

    name = "fake:legacy"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Legacy fake answer"


class FakeRetriever:
    def __init__(self, chunks=None, best_bm25_score=10.0):
        self._chunks = chunks or []
        self._best = best_bm25_score

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str, product_names=()):
        return RetrievalResult(chunks=self._chunks, best_bm25_score=self._best)


def make_client(monkeypatch, chunks=None, provider=None, best_bm25_score=10.0):
    if provider is not None:
        monkeypatch.setattr(main, "get_llm_provider", lambda: provider)
    retriever = FakeRetriever(chunks=chunks, best_bm25_score=best_bm25_score)
    app.dependency_overrides[main.get_retriever] = lambda: retriever
    return TestClient(app), retriever


def sample_chunk(source="docs/shipping.md", index=0, text="Free shipping over $99."):
    return RetrievedChunk(source=source, chunk_index=index, text=text, score=0.5, bm25_score=8.0)
