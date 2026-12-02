"""Drift detection: compare the two latest eval runs (or two named runs)
and flag regressions.

Usage:
    python scripts/drift.py                     # latest two runs in eval-runs/
    python scripts/drift.py --a <run_id> --b <run_id>
    python scripts/drift.py --threshold 0.03   # flag a drop > 3 points

A regression is a drop in overall accuracy beyond ``--threshold`` OR
any question that passed in run A and fails in run B (a per-case flip
is flagged even when the total looks unchanged — one fix hiding one
break is still drift). Exit code 1 when a regression is flagged,
0 otherwise. This is a measurement tool, not a CI gate: CI runs it
with ``continue-on-error`` semantics (see .github/workflows/ci.yml).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "eval-runs"


def load_run(run_id: str) -> dict:
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        # Also accept a bare path.
        path = Path(run_id)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest_runs(n: int = 2) -> list[dict]:
    files = sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    return [json.loads(p.read_text(encoding="utf-8")) for p in files[-n:]]


def compare(a: dict, b: dict, threshold: float = 0.0) -> dict:
    """Compare run A (baseline) with run B (new). Returns a report dict."""
    a_by_q = {r["question"]: r for r in a["results"]}
    b_by_q = {r["question"]: r for r in b["results"]}
    flips_down = []  # passed in A, failed in B
    flips_up = []  # failed in A, passed in B
    for q, ra in a_by_q.items():
        rb = b_by_q.get(q)
        if rb is None:
            continue
        if ra["passed"] and not rb["passed"]:
            flips_down.append(q)
        elif not ra["passed"] and rb["passed"]:
            flips_up.append(q)
    delta = b["accuracy"] - a["accuracy"]
    regression = delta < -threshold or bool(flips_down)
    return {
        "baseline": a["run_id"],
        "baseline_prompt": a.get("prompt_version", "?"),
        "baseline_mode": a.get("mode", "?"),
        "baseline_score": f"{a['passed']}/{a['total']}",
        "new": b["run_id"],
        "new_prompt": b.get("prompt_version", "?"),
        "new_mode": b.get("mode", "?"),
        "new_score": f"{b['passed']}/{b['total']}",
        "delta_accuracy": round(delta, 4),
        "flips_down": flips_down,
        "flips_up": flips_up,
        "regression": regression,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two eval runs for drift.")
    parser.add_argument("--a", default=None, help="Baseline run id (default: second-latest).")
    parser.add_argument("--b", default=None, help="New run id (default: latest).")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Accuracy drop (0-1) that counts as a regression.")
    args = parser.parse_args()

    if args.a and args.b:
        a, b = load_run(args.a), load_run(args.b)
    else:
        runs = latest_runs(2)
        if len(runs) < 2:
            print("drift: need at least 2 runs in eval-runs/ (found "
                  f"{len(runs)}). Run scripts/eval.py twice first.")
            return 2
        a, b = runs
    report = compare(a, b, threshold=args.threshold)
    print(f"Baseline: {report['baseline']} ({report['baseline_mode']}, "
          f"prompt {report['baseline_prompt']}) — {report['baseline_score']}")
    print(f"New:      {report['new']} ({report['new_mode']}, "
          f"prompt {report['new_prompt']}) — {report['new_score']}")
    print(f"Delta accuracy: {report['delta_accuracy']:+.1%}")
    if report["flips_down"]:
        print("REGRESSION — questions that passed before and fail now:")
        for q in report["flips_down"]:
            print(f"  - {q}")
    if report["flips_up"]:
        print("Improvement — questions that failed before and pass now:")
        for q in report["flips_up"]:
            print(f"  + {q}")
    if report["regression"]:
        print("DRIFT: regression flagged.")
        return 1
    print("No regression detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
