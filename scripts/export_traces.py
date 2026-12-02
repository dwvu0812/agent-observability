"""Export stored traces as Langfuse-compatible JSONL.

Usage:
    python scripts/export_traces.py                  # -> traces-export.jsonl
    python scripts/export_traces.py --out out.jsonl --limit 500
    python scripts/export_traces.py --send           # also push to Langfuse Cloud (needs keys)

The JSONL file is one Langfuse ingestion event per line
(trace-create + span-create). It can be replayed into Langfuse with
its ingestion API, or inspected by hand. ``--send`` uses the real
Langfuse SDK and is a no-op without LANGFUSE_* keys (see README).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent

from app.observability import (
    LangfuseExporter,
    Span,
    Trace,
    TraceStore,
    export_traces_jsonl,
)


def _rows_to_traces(store: TraceStore, limit: int) -> list[Trace]:
    traces = []
    for row in store.list_traces(limit=limit):
        spans = [
            Span(
                name=s["name"],
                started_at=s["started_at"],
                duration_ms=s["duration_ms"],
                attributes=s["attributes"],
            )
            for s in row.get("spans", [])
        ]
        traces.append(
            Trace(
                trace_id=row["trace_id"],
                request_id=row.get("request_id", ""),
                question=row.get("question", ""),
                answer=row.get("answer", ""),
                model=row.get("model", ""),
                prompt_version=row.get("prompt_version", ""),
                status=row.get("status", ""),
                tokens_in=row.get("tokens_in", 0),
                tokens_out=row.get("tokens_out", 0),
                tokens_estimated=bool(row.get("tokens_estimated", True)),
                cost_usd=row.get("cost_usd", 0.0),
                latency_ms=row.get("latency_ms", 0.0),
                created_at=row.get("created_at", 0.0),
                spans=spans,
            )
        )
    return traces


def main() -> int:
    parser = argparse.ArgumentParser(description="Export traces as Langfuse JSONL.")
    parser.add_argument("--out", default=str(ROOT / "traces-export.jsonl"))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--send", action="store_true",
                        help="Also send traces to Langfuse Cloud (needs LANGFUSE_* keys).")
    args = parser.parse_args()

    store = TraceStore(os.getenv("TRACE_DB_PATH", str(ROOT / "traces.db")))
    traces = _rows_to_traces(store, args.limit)
    events = export_traces_jsonl(traces, args.out)
    print(f"Exported {len(traces)} traces ({events} events) -> {args.out}")
    if args.send:
        exporter = LangfuseExporter()
        if not exporter.enabled:
            print("Langfuse keys not set — --send is a no-op (JSONL file is the export).")
        else:
            sent = sum(1 for t in traces if exporter.send_trace(t))
            print(f"Sent {sent}/{len(traces)} traces to Langfuse Cloud.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
