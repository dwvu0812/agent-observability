"""Observability core for agent-observability.

What this module owns (and what it deliberately does NOT own)
-------------------------------------------------------------
- The Trace/Span model: one Trace per ``/chat`` request, made of timed
  spans (``retrieve`` / ``llm`` / ``tool_call`` / ``guardrail``).
- Persistence: a local SQLite database (``traces.db``). This is the
  demo-grade store — it is NOT a production backend (no replication,
  single-file). It does have an opt-in retention policy (age and/or
  row cap, see :class:`TraceStore`) because traces store the raw
  question and answer: keeping them forever is a privacy and disk
  problem, not just clutter. Langfuse Cloud is the production
  backend; this module exports to it (see :class:`LangfuseExporter`).
- Token / cost / latency accounting: token counts come from the LLM
  provider's ``usageMetadata`` when the provider returns it, otherwise
  from a documented ``len(text)/4`` estimate (clearly labelled
  ``estimated`` in the stored trace). Cost is computed from a public
  price table (configurable via env, see ``PRICING``) — it is an
  *estimate from list prices*, not a bill.
- Percentiles (p50/p95) over stored latencies, and the aggregate
  numbers ``GET /metrics`` and ``GET /dashboard`` serve.

No network call in this module ever raises into the request path:
the Langfuse SDK send is best-effort and wrapped in try/except.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("agent_observability")

# ---------------------------------------------------------------------------
# Pricing (USD per 1M tokens, standard paid tier, public list prices).
# Checked 2026-12-02 from Google's Gemini API pricing page via public
# aggregators (OpenRouter / ai.gotry.io / norwelltools, all quoting
# Google's list price, checked Nov 2026):
#   gemini-3.5-flash-lite: $0.30 in / $2.50 out per 1M tokens.
#   gpt-4o-mini (OpenAI public pricing): $0.15 in / $0.60 out per 1M.
# Free-tier usage costs $0 in reality — these list prices are what the
# cost column *would* be on the paid tier, which is the number an
# employer cares about ("what does this cost at scale?"). Override any
# rate with env, e.g. GEMINI_INPUT_USD_PER_M=0.30.
# ---------------------------------------------------------------------------

PRICING: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}
PRICING_CHECKED = "2026-12-02 (Google list price via OpenRouter/ai.gotry.io; gpt-4o-mini via OpenAI public pricing)"

# Chars per token for the fallback estimator. The common rule of thumb
# is ~4 chars/token for English text; it is an *estimate*, labelled as
# such wherever it is used.
CHARS_PER_TOKEN = 4.0


def _env_price(model: str, direction: str, default: float) -> float:
    raw = os.getenv(
        f"{model.replace('-', '_').replace('.', '_').upper()}_{direction.upper()}_USD_PER_M"
    )
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def price_for(model: str) -> dict[str, float]:
    """USD per 1M tokens for ``model`` (env overrides win). Unknown
    models fall back to the default model's rates and are flagged by
    the caller via ``pricing_model`` in the trace metadata."""
    base = PRICING.get(model, PRICING["gemini-3.5-flash-lite"])
    return {
        "input": _env_price(model, "input", base["input"]),
        "output": _env_price(model, "output", base["output"]),
    }


def estimate_tokens(text: str) -> int:
    """Fallback token estimate: ceil(len(text) / 4). Documented,
    deterministic, and always labelled ``estimated`` — never presented
    as a provider count."""
    return max(0, math.ceil(len(text) / CHARS_PER_TOKEN))


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Cost of one request in USD from list prices."""
    rates = price_for(model)
    return (tokens_in * rates["input"] + tokens_out * rates["output"]) / 1_000_000


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (the standard definition: p95 is the
    smallest value >= 95% of the data). Returns None for empty input.
    ``pct`` is 0-100."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(0, min(rank, len(ordered)) - 1)]


# ---------------------------------------------------------------------------
# Trace model
# ---------------------------------------------------------------------------


@dataclass
class Span:
    name: str  # retrieve | llm | tool_call | guardrail
    started_at: float = field(default_factory=time.time)
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TRACE_STATUSES = frozenset(
    {"ok", "refused", "error", "not_found", "cancelled"}
)


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str = ""
    question: str = ""
    answer: str = ""
    model: str = ""
    prompt_version: str = ""
    status: str = "ok"  # one of TRACE_STATUSES
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_estimated: bool = True
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    created_at: float = field(default_factory=time.time)
    spans: list[Span] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["created_at_iso"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(self.created_at)
        )
        return data


class SpanTimer:
    """``with SpanTimer(trace, 'retrieve', {...}) as s:`` — records the
    span on exit, even if the block raises (duration still measured)."""

    def __init__(self, trace: Trace, name: str, attributes: dict[str, Any] | None = None):
        self._trace = trace
        self._span = Span(name=name, attributes=attributes or {})

    def __enter__(self) -> Span:
        self._span.started_at = time.time()
        return self._span

    def __exit__(self, *exc: object) -> None:
        self._span.duration_ms = (time.time() - self._span.started_at) * 1000
        self._trace.spans.append(self._span)


# ---------------------------------------------------------------------------
# SQLite store
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    request_id TEXT,
    question TEXT,
    answer TEXT,
    model TEXT,
    prompt_version TEXT,
    status TEXT,
    tokens_in INTEGER,
    tokens_out INTEGER,
    tokens_estimated INTEGER,
    cost_usd REAL,
    latency_ms REAL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT,
    name TEXT,
    started_at REAL,
    duration_ms REAL,
    attributes TEXT,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id)
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE,
    started_at REAL,
    mode TEXT,
    model TEXT,
    prompt_version TEXT,
    total INTEGER,
    passed INTEGER,
    accuracy REAL,
    judge_passed INTEGER,
    judge_total INTEGER,
    results_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
"""


class TraceStore:
    """Thread-safe SQLite store. One connection per instance, guarded
    by a lock — the app is single-process (uvicorn default), which is
    all this store promises to support.

    Retention is opt-in: ``retention_days`` deletes traces older than
    that many days, ``max_traces`` keeps only the newest that many
    traces; both run on every :meth:`save_trace` (and on demand via
    :meth:`prune_traces`), spans included. The default (both ``None``)
    keeps everything, so an upgrade never silently truncates the
    history ``/metrics`` aggregates over — turning retention on is a
    deliberate operator choice, and it does shrink those aggregates
    to the retained window. Eval runs are never pruned: they are few,
    carry no raw user text, and drift detection compares across them.
    """

    def __init__(
        self,
        db_path: str | Path,
        retention_days: float | None = None,
        max_traces: int | None = None,
    ):
        if retention_days is not None and retention_days <= 0:
            raise ValueError("retention_days must be positive")
        if max_traces is not None and max_traces <= 0:
            raise ValueError("max_traces must be positive")
        self.retention_days = retention_days
        self.max_traces = max_traces
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def _prune_locked(self, now: float) -> int:
        """Delete traces outside the retention policy. Caller holds
        the lock and commits. Returns how many traces were deleted."""
        doomed: list[str] = []
        if self.retention_days is not None:
            cutoff = now - self.retention_days * 86_400
            doomed += [
                r["trace_id"]
                for r in self._conn.execute(
                    "SELECT trace_id FROM traces WHERE created_at < ?",
                    (cutoff,),
                ).fetchall()
            ]
        if self.max_traces is not None:
            # Newest first; trace_id breaks created_at ties so the
            # survivor set is deterministic, not insertion-order luck.
            doomed += [
                r["trace_id"]
                for r in self._conn.execute(
                    "SELECT trace_id FROM traces"
                    " ORDER BY created_at DESC, trace_id DESC"
                    " LIMIT -1 OFFSET ?",
                    (self.max_traces,),
                ).fetchall()
            ]
        doomed = sorted(set(doomed))
        if not doomed:
            return 0
        placeholders = ",".join("?" for _ in doomed)
        self._conn.execute(
            f"DELETE FROM spans WHERE trace_id IN ({placeholders})", doomed
        )
        self._conn.execute(
            f"DELETE FROM traces WHERE trace_id IN ({placeholders})", doomed
        )
        return len(doomed)

    def prune_traces(self, now: float | None = None) -> int:
        """Apply the retention policy now; returns traces deleted.
        A no-op returning 0 when no policy is configured."""
        with self._lock:
            deleted = self._prune_locked(time.time() if now is None else now)
            self._conn.commit()
        return deleted

    # -- traces ------------------------------------------------------
    def save_trace(self, trace: Trace) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO traces
                (trace_id, request_id, question, answer, model, prompt_version,
                 status, tokens_in, tokens_out, tokens_estimated, cost_usd,
                 latency_ms, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace.trace_id, trace.request_id, trace.question,
                    trace.answer, trace.model, trace.prompt_version,
                    trace.status, trace.tokens_in, trace.tokens_out,
                    1 if trace.tokens_estimated else 0, trace.cost_usd,
                    trace.latency_ms, trace.created_at,
                ),
            )
            self._conn.execute(
                "DELETE FROM spans WHERE trace_id = ?", (trace.trace_id,)
            )
            for span in trace.spans:
                self._conn.execute(
                    """INSERT INTO spans
                    (trace_id, name, started_at, duration_ms, attributes)
                    VALUES (?,?,?,?,?)""",
                    (
                        trace.trace_id, span.name, span.started_at,
                        span.duration_ms, json.dumps(span.attributes, ensure_ascii=False),
                    ),
                )
            # Same transaction as the insert: a crash cannot leave the
            # store over its retention cap, and no background job is
            # needed for a single-process store. No-op when unconfigured.
            self._prune_locked(time.time())
            self._conn.commit()

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            spans = self._conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY id",
                (trace_id,),
            ).fetchall()
        data = dict(row)
        data["tokens_estimated"] = bool(data["tokens_estimated"])
        data["spans"] = [
            {
                "name": s["name"],
                "started_at": s["started_at"],
                "duration_ms": s["duration_ms"],
                "attributes": json.loads(s["attributes"] or "{}"),
            }
            for s in spans
        ]
        return data

    def list_traces(
        self,
        limit: int = 50,
        *,
        status: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
    ) -> list[dict[str, Any]]:
        """Newest traces first, optionally filtered by exact match.

        Filters are AND-combined and applied in SQL *before* the
        limit: an operator hunting the last errors (or one prompt
        version's refusals) must not get an empty page just because
        ``limit`` newer healthy traces filled it first — filtering
        after the limit is exactly that bug. An unknown ``status``
        raises instead of returning ``[]``: a typo'd filter and "no
        errors stored" are opposite findings, and an empty list
        cannot tell them apart. Empty ``model``/``prompt_version``
        raise for the same reason (they would match traces stored
        without one, which is never what the caller meant).
        """
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            if status not in TRACE_STATUSES:
                raise ValueError(
                    "status must be one of "
                    + ", ".join(sorted(TRACE_STATUSES))
                )
            clauses.append("status = ?")
            params.append(status)
        for column, value in (
            ("model", model),
            ("prompt_version", prompt_version),
        ):
            if value is None:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"{column} filter must be a non-empty string")
            clauses.append(f"{column} = ?")
            params.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM traces{where}"
                " ORDER BY created_at DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
            ids = [r["trace_id"] for r in rows]
            spans: dict[str, list[dict[str, Any]]] = {i: [] for i in ids}
            if ids:
                placeholders = ",".join("?" for _ in ids)
                for s in self._conn.execute(
                    f"SELECT * FROM spans WHERE trace_id IN ({placeholders}) ORDER BY id",
                    ids,
                ).fetchall():
                    spans[s["trace_id"]].append(
                        {
                            "name": s["name"],
                            "started_at": s["started_at"],
                            "duration_ms": s["duration_ms"],
                            "attributes": json.loads(s["attributes"] or "{}"),
                        }
                    )
        out = []
        for r in rows:
            data = dict(r)
            data["tokens_estimated"] = bool(data["tokens_estimated"])
            data["spans"] = spans.get(r["trace_id"], [])
            out.append(data)
        return out

    def count_traces(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM traces").fetchone()
        return int(row["n"])

    # -- aggregates --------------------------------------------------
    @staticmethod
    def _window_cutoff(
        window_hours: float | None, now: float | None
    ) -> float | None:
        """Epoch cutoff for a trailing window, or None for all traces.

        All-time aggregates answer "how has this agent done overall";
        they cannot answer "is it healthy *now*" — last week's
        incident keeps p95 breached after the fix ships, and a fresh
        regression drowns in months of healthy traces. A window
        scopes the aggregate to recent traces without deleting
        anything (retention is the destructive knob; this is not).
        """
        if window_hours is None:
            return None
        if (
            isinstance(window_hours, bool)
            or not isinstance(window_hours, (int, float))
            or not math.isfinite(window_hours)
            or window_hours <= 0
        ):
            raise ValueError("window_hours must be a positive number")
        return (time.time() if now is None else now) - window_hours * 3600

    @staticmethod
    def _ttft_by_trace(span_rows: list[Any]) -> dict[str, float]:
        """Earliest valid llm-span ``ttft_ms`` per trace.

        Shared by metrics() and alerts() so both read TTFT the same
        way: only streamed traces that emitted a visible token have
        one, malformed values are skipped (never fatal -- observability
        must not break the read), and if a trace somehow carries
        several llm spans the earliest visible token is its TTFT.
        """
        ttft_by_trace: dict[str, float] = {}
        for s in span_rows:
            try:
                attrs = json.loads(s["attributes"] or "{}")
            except (TypeError, ValueError):
                continue
            value = attrs.get("ttft_ms") if isinstance(attrs, dict) else None
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                continue
            tid = s["trace_id"]
            if tid not in ttft_by_trace or value < ttft_by_trace[tid]:
                ttft_by_trace[tid] = float(value)
        return ttft_by_trace

    def metrics(
        self,
        window_hours: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        cutoff = self._window_cutoff(window_hours, now)
        with self._lock:
            rows = self._conn.execute(
                "SELECT trace_id, latency_ms, tokens_in, tokens_out,"
                " cost_usd, model, prompt_version, status FROM traces"
                + (" WHERE created_at >= ?" if cutoff is not None else ""),
                (cutoff,) if cutoff is not None else (),
            ).fetchall()
            span_rows = self._conn.execute(
                "SELECT s.trace_id, s.attributes FROM spans s"
                " JOIN traces t ON t.trace_id = s.trace_id"
                " WHERE s.name = 'llm'"
                + (" AND t.created_at >= ?" if cutoff is not None else ""),
                (cutoff,) if cutoff is not None else (),
            ).fetchall()
        total = len(rows)
        latencies = [float(r["latency_ms"]) for r in rows]
        # TTFT lives on the llm span (only streamed requests that
        # emitted a visible token have one; a held-back refusal and a
        # non-streamed /chat never do). Aggregate over that subset
        # only and report its size as ``count`` -- averaging over all
        # requests would dilute the number with traces that could
        # not have a TTFT, and a p95 over 3 samples must not read
        # like a p95 over 3,000. Malformed attribute values are
        # skipped, never fatal: observability must not break the
        # metrics read. If a trace somehow carries several llm
        # spans, the earliest visible token is its TTFT.
        ttft_by_trace = self._ttft_by_trace(span_rows)
        ttfts = [
            ttft_by_trace[r["trace_id"]]
            for r in rows
            if r["trace_id"] in ttft_by_trace
        ]
        tokens_in = sum(int(r["tokens_in"]) for r in rows)
        tokens_out = sum(int(r["tokens_out"]) for r in rows)
        total_cost = sum(float(r["cost_usd"]) for r in rows)
        by_model: dict[str, int] = {}
        by_prompt: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for r in rows:
            by_model[r["model"] or "unknown"] = by_model.get(r["model"] or "unknown", 0) + 1
            by_prompt[r["prompt_version"] or "unknown"] = by_prompt.get(r["prompt_version"] or "unknown", 0) + 1
            by_status[r["status"] or "unknown"] = by_status.get(r["status"] or "unknown", 0) + 1

        def breakdown(key: str) -> dict[str, dict[str, Any]]:
            """Per-group aggregates so prompt versions / models can be
            compared on cost, latency and refusal rate — not just counted.
            A prompt change that halves cost but doubles refusals is only
            visible here; the top-level averages hide it."""
            groups: dict[str, list[Any]] = {}
            for r in rows:
                groups.setdefault(r[key] or "unknown", []).append(r)
            out: dict[str, dict[str, Any]] = {}
            for name in sorted(groups):
                g = groups[name]
                n = len(g)
                g_cost = sum(float(r["cost_usd"]) for r in g)
                g_lat = [float(r["latency_ms"]) for r in g]
                g_ttft = [
                    ttft_by_trace[r["trace_id"]]
                    for r in g
                    if r["trace_id"] in ttft_by_trace
                ]
                refused = sum(1 for r in g if r["status"] == "refused")
                errors = sum(1 for r in g if r["status"] == "error")
                out[name] = {
                    "requests": n,
                    "refused": refused,
                    "errors": errors,
                    "refusal_rate": round(refused / n, 4),
                    "error_rate": round(errors / n, 4),
                    "total_tokens_in": sum(int(r["tokens_in"]) for r in g),
                    "total_tokens_out": sum(int(r["tokens_out"]) for r in g),
                    "total_cost_usd": round(g_cost, 6),
                    "avg_cost_usd_per_request": round(g_cost / n, 6),
                    "latency_ms": {
                        "p50": percentile(g_lat, 50),
                        "p95": percentile(g_lat, 95),
                    },
                    "ttft_ms": {
                        "count": len(g_ttft),
                        "p50": percentile(g_ttft, 50),
                        "p95": percentile(g_ttft, 95),
                    },
                }
            return out

        return {
            "window_hours": window_hours,
            "window_start": cutoff,
            "total_requests": total,
            "total_tokens_in": tokens_in,
            "total_tokens_out": tokens_out,
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_usd_per_request": round(total_cost / total, 6) if total else 0.0,
            "avg_tokens_in_per_request": round(tokens_in / total, 1) if total else 0.0,
            "avg_tokens_out_per_request": round(tokens_out / total, 1) if total else 0.0,
            "latency_ms": {
                "p50": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "min": min(latencies) if latencies else None,
                "max": max(latencies) if latencies else None,
            },
            "ttft_ms": {
                "count": len(ttfts),
                "p50": percentile(ttfts, 50),
                "p95": percentile(ttfts, 95),
                "min": min(ttfts) if ttfts else None,
                "max": max(ttfts) if ttfts else None,
            },
            "by_model": by_model,
            "by_prompt_version": by_prompt,
            "by_status": by_status,
            "breakdowns": {
                "model": breakdown("model"),
                "prompt_version": breakdown("prompt_version"),
            },
            "pricing_checked": PRICING_CHECKED,
            "pricing_usd_per_1m": PRICING,
        }

    def alerts(
        self,
        *,
        p95_latency_threshold_ms: float,
        avg_cost_threshold_usd: float,
        p95_ttft_threshold_ms: float | None = None,
        error_rate_threshold: float = 0.05,
        refusal_rate_threshold: float = 0.30,
        min_samples: int = 20,
        limit: int = 20,
        window_hours: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Threshold checks over stored traces, with the traces to inspect.

        Aggregate checks decide ``status``: p95 latency, average
        cost per request, error rate, and refusal rate -- plus p95
        TTFT over streamed traces when ``p95_ttft_threshold_ms`` is
        given (the endpoint always passes the env default; direct
        callers opt in). The rate checks only breach once at least
        ``min_samples`` traces are stored, and the TTFT check only
        once at least ``min_samples`` *streamed* traces carry a TTFT:
        a p95 over 3 streams must not page like a p95 over 3,000, and
        non-streamed traces cannot dilute or inflate that sample.
        Below either floor the check reports ``evaluated: False``
        with the observed value still shown, while individual traces
        over the TTFT threshold are still flagged (reason ``ttft``).
        The rate checks' floor is the same idea: they only breach
        once at least ``min_samples`` traces are stored — 1 error in
        1 request is 100%, and paging on that
        teaches operators to ignore the alert; below the floor the
        check reports ``evaluated: False`` with the observed rate
        still shown. ``flagged_traces`` is deliberately separate:
        an individual trace can exceed a threshold while the aggregate
        is still healthy, and that trace is exactly what an operator
        needs to drill into before the aggregate breaches. Error
        traces are always flagged (reason ``error``); refusals are
        not, because refusing is often the correct behaviour — only
        a rising refusal *rate* is a signal. Flagged traces are
        ordered by their worst threshold ratio, so the most extreme
        offender comes first. ``window_hours`` scopes every check
        (and the flagged list, and the ``min_samples`` floor) to
        traces from the last that many hours: without it, a fixed
        incident keeps the alert breached until retention prunes it,
        which trains operators to ignore a permanently-red alert.
        """
        if not math.isfinite(p95_latency_threshold_ms) or (
            p95_latency_threshold_ms <= 0
        ):
            raise ValueError(
                "p95_latency_threshold_ms must be a finite positive number"
            )
        if not math.isfinite(avg_cost_threshold_usd) or (
            avg_cost_threshold_usd <= 0
        ):
            raise ValueError(
                "avg_cost_threshold_usd must be a finite positive number"
            )
        if p95_ttft_threshold_ms is not None and (
            not math.isfinite(p95_ttft_threshold_ms)
            or p95_ttft_threshold_ms <= 0
        ):
            raise ValueError(
                "p95_ttft_threshold_ms must be a finite positive number"
            )
        if not 0 < error_rate_threshold <= 1:
            raise ValueError("error_rate_threshold must be in (0, 1]")
        if not 0 < refusal_rate_threshold <= 1:
            raise ValueError("refusal_rate_threshold must be in (0, 1]")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        cutoff = self._window_cutoff(window_hours, now)
        with self._lock:
            rows = self._conn.execute(
                "SELECT trace_id, question, model, prompt_version, status,"
                " cost_usd, latency_ms, created_at FROM traces"
                + (" WHERE created_at >= ?" if cutoff is not None else ""),
                (cutoff,) if cutoff is not None else (),
            ).fetchall()
            span_rows = (
                self._conn.execute(
                    "SELECT s.trace_id, s.attributes FROM spans s"
                    " JOIN traces t ON t.trace_id = s.trace_id"
                    " WHERE s.name = 'llm'"
                    + (" AND t.created_at >= ?" if cutoff is not None else ""),
                    (cutoff,) if cutoff is not None else (),
                ).fetchall()
                if p95_ttft_threshold_ms is not None
                else []
            )
        total = len(rows)
        ttft_by_trace = self._ttft_by_trace(span_rows)
        ttfts = [
            ttft_by_trace[r["trace_id"]]
            for r in rows
            if r["trace_id"] in ttft_by_trace
        ]
        p95_latency = percentile([float(r["latency_ms"]) for r in rows], 95)
        avg_cost = (
            sum(float(r["cost_usd"]) for r in rows) / total if total else 0.0
        )
        checks: list[dict[str, Any]] = [
            {
                "name": "p95_latency_ms",
                "observed": p95_latency,
                "threshold": p95_latency_threshold_ms,
                "breached": (
                    p95_latency is not None
                    and p95_latency > p95_latency_threshold_ms
                ),
            },
            {
                "name": "avg_cost_usd_per_request",
                "observed": round(avg_cost, 6),
                "threshold": avg_cost_threshold_usd,
                "breached": avg_cost > avg_cost_threshold_usd,
            },
        ]
        if p95_ttft_threshold_ms is not None:
            p95_ttft = percentile(ttfts, 95)
            ttft_evaluated = len(ttfts) >= min_samples
            checks.append({
                "name": "p95_ttft_ms",
                "observed": p95_ttft,
                "threshold": p95_ttft_threshold_ms,
                "breached": (
                    ttft_evaluated
                    and p95_ttft is not None
                    and p95_ttft > p95_ttft_threshold_ms
                ),
                "samples": len(ttfts),
                "min_samples": min_samples,
                "evaluated": ttft_evaluated,
            })
        for name, status_name, threshold in (
            ("error_rate", "error", error_rate_threshold),
            ("refusal_rate", "refused", refusal_rate_threshold),
        ):
            count = sum(1 for r in rows if r["status"] == status_name)
            rate = count / total if total else 0.0
            evaluated = total >= min_samples
            checks.append({
                "name": name,
                "observed": round(rate, 4),
                "threshold": threshold,
                "breached": evaluated and rate > threshold,
                "count": count,
                "samples": total,
                "min_samples": min_samples,
                "evaluated": evaluated,
            })
        flagged: list[dict[str, Any]] = []
        for r in rows:
            latency = float(r["latency_ms"])
            cost = float(r["cost_usd"])
            ttft = ttft_by_trace.get(r["trace_id"])
            reasons = []
            if latency > p95_latency_threshold_ms:
                reasons.append("latency")
            if (
                p95_ttft_threshold_ms is not None
                and ttft is not None
                and ttft > p95_ttft_threshold_ms
            ):
                reasons.append("ttft")
            if cost > avg_cost_threshold_usd:
                reasons.append("cost")
            if r["status"] == "error":
                reasons.append("error")
            if not reasons:
                continue
            flagged.append({
                "trace_id": r["trace_id"],
                "question": r["question"],
                "model": r["model"],
                "prompt_version": r["prompt_version"],
                "status": r["status"],
                "latency_ms": latency,
                "ttft_ms": ttft,
                "cost_usd": cost,
                "created_at": r["created_at"],
                "reasons": reasons,
                "_worst_ratio": max(
                    latency / p95_latency_threshold_ms,
                    cost / avg_cost_threshold_usd,
                    (
                        ttft / p95_ttft_threshold_ms
                        if ttft is not None
                        and p95_ttft_threshold_ms is not None
                        else 0.0
                    ),
                ),
            })
        flagged.sort(key=lambda t: t["_worst_ratio"], reverse=True)
        flagged_count = len(flagged)
        flagged = flagged[: max(0, limit)]
        for trace in flagged:
            del trace["_worst_ratio"]
        return {
            "status": "alert" if any(c["breached"] for c in checks) else "ok",
            "window_hours": window_hours,
            "window_start": cutoff,
            "total_requests": total,
            "checks": checks,
            "flagged_count": flagged_count,
            "flagged_traces": flagged,
        }

    # -- eval runs ---------------------------------------------------
    def save_eval_run(self, run: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO eval_runs
                (run_id, started_at, mode, model, prompt_version, total,
                 passed, accuracy, judge_passed, judge_total, results_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run["run_id"], run["started_at"], run["mode"],
                    run.get("model", ""), run.get("prompt_version", ""),
                    run["total"], run["passed"], run["accuracy"],
                    run.get("judge_passed", 0), run.get("judge_total", 0),
                    json.dumps(run.get("results", []), ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            data = dict(r)
            data["results"] = json.loads(data.pop("results_json") or "[]")
            out.append(data)
        return out

    def latest_eval_runs(self, n: int = 2) -> list[dict[str, Any]]:
        return self.list_eval_runs(limit=n)


# ---------------------------------------------------------------------------
# Langfuse export
# ---------------------------------------------------------------------------

# Langfuse ingestion-API batch format (POST /api/public/ingestion):
# {"batch": [{"type": "trace-create", "body": {...}}, {"type": "span-create", "body": {...}}]}
# Trace body fields used: id, name, input, output, metadata, timestamp.
# Span body fields used: id, traceId, name, startTime, endTime, input,
# output, metadata. This is the same shape the Langfuse Python SDK
# (v5) sends over its OTLP endpoint — a file in this shape can be
# replayed into Langfuse with its ingestion API, or inspected by hand.
# Docs: https://langfuse.com/docs/api


def trace_to_langfuse_events(trace: Trace) -> list[dict[str, Any]]:
    """One trace-create event + one span-create event per span."""
    events: list[dict[str, Any]] = [
        {
            "type": "trace-create",
            "body": {
                "id": trace.trace_id,
                "name": "chat",
                "input": {"question": trace.question},
                "output": trace.answer,
                "metadata": {
                    "model": trace.model,
                    "prompt_version": trace.prompt_version,
                    "status": trace.status,
                    "tokens_in": trace.tokens_in,
                    "tokens_out": trace.tokens_out,
                    "tokens_estimated": trace.tokens_estimated,
                    "cost_usd": trace.cost_usd,
                    "request_id": trace.request_id,
                },
                "timestamp": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(trace.created_at)
                ),
            },
        }
    ]
    for i, span in enumerate(trace.spans):
        start = span.started_at
        end = start + span.duration_ms / 1000
        fmt = lambda ts: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
        events.append(
            {
                "type": "span-create",
                "body": {
                    "id": f"{trace.trace_id}-{i}",
                    "traceId": trace.trace_id,
                    "name": span.name,
                    "startTime": fmt(start),
                    "endTime": fmt(end),
                    "input": span.attributes,
                    "output": None,
                    "metadata": {"duration_ms": span.duration_ms},
                },
            }
        )
    return events


def export_traces_jsonl(traces: list[Trace], path: str | Path) -> int:
    """Write traces as JSONL (one Langfuse ingestion event per line).
    Returns the number of events written."""
    path = Path(path)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for trace in traces:
            for event in trace_to_langfuse_events(trace):
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
                count += 1
    return count


def _sanitize_no_proxy() -> dict[str, str | None]:
    """This VM's NO_PROXY contains bracketed IPv6 entries (``[fd8b:...]``)
    that httpx cannot parse as URL patterns — any httpx.Client built
    with trust_env=True (which Langfuse's internal API client does)
    raises InvalidURL. Strip the bracketed entries while the Langfuse
    client is constructed; the caller restores the originals."""
    saved: dict[str, str | None] = {}
    for key in ("no_proxy", "NO_PROXY"):
        saved[key] = os.environ.get(key)
        raw = os.environ.get(key)
        if raw:
            os.environ[key] = ",".join(
                p for p in raw.split(",") if not p.startswith("[")
            )
    return saved


def _restore_env(saved: dict[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


class LangfuseExporter:
    """Best-effort Langfuse sender. No-op when no keys are configured
    (the documented behaviour — the app must work with zero cloud
    accounts). When keys ARE set, the real Langfuse SDK (v5, lazy
    import) sends each trace as a trace + typed observations
    (retriever / generation / tool / guardrail). Any failure — bad
    keys, unreachable host, SDK import error — is logged and swallowed:
    observability must never break the request path."""

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
    ):
        self.public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY") or None
        self.secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY") or None
        self.host = host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        self._client = None

    @property
    def enabled(self) -> bool:
        return bool(self.public_key and self.secret_key)

    def _get_client(self):
        if self._client is not None:
            return self._client
        saved = _sanitize_no_proxy()
        try:
            from langfuse import Langfuse  # lazy: SDK is optional

            self._client = Langfuse(
                public_key=self.public_key,
                secret_key=self.secret_key,
                host=self.host,
            )
        except Exception:
            logger.exception("langfuse client init failed (continuing without it)")
            self._client = False
        finally:
            _restore_env(saved)
        return self._client or None

    def send_trace(self, trace: Trace) -> bool:
        """Send one trace to Langfuse Cloud. Returns True if the SDK
        accepted it, False when disabled or on any error."""
        if not self.enabled:
            return False
        client = self._get_client()
        if client is None:
            return False
        try:
            from langfuse.types import TraceContext

            ctx = TraceContext(trace_id=trace.trace_id)
            type_map = {
                "retrieve": "retriever",
                "llm": "generation",
                "tool_call": "tool",
                "guardrail": "guardrail",
            }
            for span in trace.spans:
                obs = client.start_observation(
                    trace_context=ctx,
                    name=span.name,
                    as_type=type_map.get(span.name, "span"),  # type: ignore[arg-type]
                    input=span.attributes,
                    output=None,
                    metadata={
                        "model": trace.model,
                        "prompt_version": trace.prompt_version,
                        "status": trace.status,
                        "duration_ms": round(span.duration_ms, 1),
                    },
                    model=trace.model if span.name == "llm" else None,
                    usage_details=(
                        {"input": trace.tokens_in, "output": trace.tokens_out}
                        if span.name == "llm"
                        else None
                    ),
                    cost_details=({"total": trace.cost_usd} if span.name == "llm" else None),
                )
                obs.end()
            client.flush()
            return True
        except Exception:
            logger.exception("langfuse send failed for trace %s", trace.trace_id)
            return False
