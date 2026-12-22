"""Eval: 34 realistic customer questions, scored for real — with run
history and an LLM-as-judge for the open-ended questions.

Dataset: the same 34 cases as shopify-support-agent
(``scripts/eval_cases.json`` — copied verbatim, source noted in
README). Scoring is identical to that repo so numbers are comparable:

- the expected fact must appear in the answer, AND
- the expected citation must be present (order questions cite
  orders/<id>; refusal cases score on the answer only).

What this repo adds on top of the sibling eval
-----------------------------------------------
1. **Prompt version** (``--prompt-version v1|v2``): the version is sent
   with every live request and stored with the run, so a prompt change
   can be measured. Offline mode is extractive (no LLM), so the prompt
   version cannot change the offline score — that is documented in the
   run file, not hidden: offline measures retrieval, live measures the
   full stack including the prompt.
2. **LLM-as-judge** (``--judge``): the open-ended cases — where the
   substring scorer is known to be wording-flaky (Q26 chest 42",
   Q28 Brazil, Q32 ambiguous "How much is the Allpa?") — are also
   judged by Gemini against a fixed rubric prompt (see
   ``JUDGE_PROMPT``). The judge verdict is reported separately and
   NEVER overrides the substring score: the judge has run-to-run
   variance, and silently letting it rewrite scores would hide real
   regressions. Judge calls cost 1 LLM call per judged case.
3. **Run history**: every run is saved to ``eval-runs/<run_id>.json``
   AND to the ``eval_runs`` table in ``traces.db`` (same store the
   dashboard reads for its score-over-time table). ``scripts/drift.py``
   compares the two latest runs.

Usage:
    python scripts/eval.py                                   # offline
    python scripts/eval.py --url http://localhost:8000        # live
    python scripts/eval.py --url http://localhost:8000 --prompt-version v2 --judge
    python scripts/drift.py                                  # compare latest two runs

Exit code is 0 only when every question passes (same contract as the
sibling repo). CI runs this step with ``continue-on-error: true`` —
the eval is a measurement, pytest is the gate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent

# 1-based indices of the cases the substring scorer is known to be
# wording-flaky on (see shopify-support-agent README: Q26/Q28 are
# correct answers in different words; Q32's scorer cannot tell a
# clarification from a guess). These — and only these — get a judge
# verdict when --judge is passed.
JUDGE_CASE_INDICES = {26, 28, 32}

JUDGE_PROMPT = """You judge a customer-support answer. Be strict but fair.

Question: {question}
Expected fact (the answer must convey this): {expected}
Agent's answer: {answer}

Reply with exactly one line in this format:
VERDICT: PASS   (if the answer conveys the expected fact correctly)
or
VERDICT: FAIL   (if it does not, is wrong, or refuses a question the documents cover)
followed by one short line explaining why in <= 20 words.
Do not add anything else.
"""

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _tokens(text: str) -> set[str]:
    folded = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    return {t for t in re.findall(r"[a-z0-9]+", folded.lower()) if len(t) >= 3}


_STOPWORDS = {
    "you", "your", "does", "do", "the", "and", "for", "with", "how",
    "what", "when", "where", "can", "are", "is", "there", "have", "has",
    "this", "that", "from", "about", "much", "long", "many", "our",
}


_CASE_KEYS = {"question", "expected", "citation", "refusal"}


def _non_empty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _str_or_str_list(value) -> bool:
    if _non_empty_str(value):
        return True
    return (
        isinstance(value, list)
        and bool(value)
        and all(_non_empty_str(v) for v in value)
    )


def load_cases(path) -> list:
    """Load and validate the eval cases file, failing fast.

    A bare ``json.loads`` let a malformed case surface as a KeyError
    partway through a live run, an empty file save a 0/0 run into the
    history the drift script compares, a typo'd key (``refusla``)
    silently turn a refusal case into a citation-scored one, and a
    duplicate question double-weight one behaviour in the score.
    Every problem is named with its 1-based case number instead.
    """
    try:
        cases = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read eval cases {path}: {exc}") from exc
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"eval cases {path}: expected a non-empty JSON list")
    seen: dict[str, int] = {}
    for i, case in enumerate(cases, start=1):
        where = f"eval case {i} in {path}"
        if not isinstance(case, dict):
            # ValueError, not TypeError: one error type for every
            # malformed-cases problem, so main() catches them all.
            raise ValueError(  # noqa: TRY004
                f"{where}: expected an object, got {type(case).__name__}"
            )
        unknown = sorted(set(case) - _CASE_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {unknown} (allowed: {sorted(_CASE_KEYS)})")
        if not _non_empty_str(case.get("question")):
            raise ValueError(f"{where}: 'question' must be a non-empty string")
        if not _str_or_str_list(case.get("expected")):
            raise ValueError(f"{where}: 'expected' must be a non-empty string or list of them")
        if "citation" not in case or not (
            case["citation"] is None or _str_or_str_list(case["citation"])
        ):
            raise ValueError(
                f"{where}: 'citation' must be present and null, a string, or a list of strings"
            )
        if "refusal" in case and not isinstance(case["refusal"], bool):
            raise ValueError(f"{where}: 'refusal' must be a boolean")
        if case.get("refusal") and case["citation"] is not None:
            raise ValueError(
                f"{where}: refusal cases must have citation null "
                "(the scorer never checks a refusal's citation, so a "
                "non-null one is dead weight that reads as coverage)"
            )
        question = case["question"].strip()
        if question in seen:
            raise ValueError(
                f"{where}: duplicate question (first at case {seen[question]}): {question!r}"
            )
        seen[question] = i
    return cases


def run_offline(cases):
    """Same extractive offline path as shopify-support-agent: order
    questions through the real ``order_answer`` code, RAG questions
    through the BM25 half of the hybrid retriever (same index, same
    heading boost, same relevance threshold) with an extractive
    answer. No LLM, no key, no server."""
    import main
    from ingest import chunk_documents, load_documents

    main.settings.data_dir = str(ROOT / "data")
    main._shop_data.clear()
    docs = load_documents(ROOT / "docs")
    chunks = chunk_documents(docs)
    index = main.BM25Index(
        [main.RetrievedChunk(s, i, t) for s, i, t in chunks]
    )
    top_k = main.settings.retrieval_top_k
    results = []
    for case in cases:
        q = case["question"]
        order_id = main.extract_order_id(q)
        if order_id is not None:
            order = main.get_order(order_id)
            if order is None:
                answer = (
                    f"I couldn't find order #{order_id}. Please double-check "
                    "the order number from your confirmation email, or contact "
                    "Cotopaxi (see cotopaxi.com) and we will look it up."
                )
                citations = []
            else:
                answer = main.order_answer(order)
                citations = [{"source": f"orders/{order.id}", "chunk": 0}]
        else:
            product_names = tuple(p.name for p in main.find_products(q))
            result = index.search(q, top_k=top_k, product_names=product_names)
            top = [
                {"source": c.source, "chunk": c.chunk_index, "text": c.text}
                for c in result.chunks
            ]
            below_threshold = (
                result.best_bm25_score < main.settings.retrieval_min_bm25_score
            )
            if case.get("refusal"):
                distinctive = _tokens(q) - _STOPWORDS
                covered = all(
                    any(tok in _tokens(text) for _, _, text in chunks)
                    for tok in distinctive
                )
                if below_threshold or not covered:
                    top = []
            elif below_threshold:
                top = []
            if not top:
                answer = "I don't know — the shop documents don't cover that."
                citations = []
            else:
                answer = "\n".join(c["text"] for c in top)
                citations = top
        results.append({"case": case, "answer": answer, "citations": citations})
    return results


def run_live(cases, base_url: str, delay: float = 5.0, prompt_version: str = "v1"):
    """Live mode, paced (Gemini free tier rate-limits bursts). Resilient:
    a failed question (429/502/timeout) is recorded with an empty answer
    and an ``error`` note instead of aborting the whole run — a partial
    run with honest gaps beats no run. Each response's trace id, cost
    and tokens are captured for the run report."""
    import httpx

    results = []
    # trust_env=False: NO_PROXY in this VM contains an IPv6 entry httpx
    # cannot parse, and the eval target is localhost, so no proxy is
    # needed. (The server process itself must KEEP the proxy env vars —
    # Gemini only works via the egress proxy.)
    with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
        for i, case in enumerate(cases):
            if i > 0:
                time.sleep(delay)
            try:
                resp = client.post(
                    "/chat",
                    json={"question": case["question"], "prompt_version": prompt_version},
                )
                resp.raise_for_status()
                body = resp.json()
                results.append(
                    {
                        "case": case,
                        "answer": body["answer"],
                        "citations": body["citations"],
                        "trace_id": body.get("trace_id", ""),
                        "cost_usd": body.get("cost_usd", 0.0),
                        "tokens_in": body.get("tokens_in", 0),
                        "tokens_out": body.get("tokens_out", 0),
                        "latency_ms": body.get("latency_ms", 0.0),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - recorded, run continues
                results.append(
                    {
                        "case": case,
                        "answer": "",
                        "citations": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return results


def judge_one(question: str, expected, answer: str, api_key: str) -> dict:
    """One LLM-as-judge call (Gemini REST, urllib — proxy env is
    honoured, which is what Gemini needs in this VM). Returns
    {"verdict": "PASS"|"FAIL"|"ERROR", "reason": str}."""
    expected_text = expected if isinstance(expected, str) else " / ".join(expected)
    prompt = JUDGE_PROMPT.format(
        question=question, expected=expected_text, answer=answer or "(no answer)"
    )
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("x-goog-api-key", api_key)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = "".join(
            p.get("text", "")
            for p in data["candidates"][0]["content"]["parts"]
        )
    except Exception as exc:  # noqa: BLE001 - judge failure is recorded, not fatal
        return {"verdict": "ERROR", "reason": f"judge call failed: {exc}"}
    match = re.search(r"VERDICT:\s*(PASS|FAIL)", text, re.IGNORECASE)
    reason = text.replace("\n", " ").strip()[:200]
    return {
        "verdict": match.group(1).upper() if match else "ERROR",
        "reason": reason,
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _as_list(value):
    return value if isinstance(value, list) else [value]


def score(results):
    rows = []
    correct = 0
    for r in results:
        case = r["case"]
        answer = r["answer"]
        sources = [c["source"] for c in r["citations"]]
        fact_ok = any(_norm(exp) in _norm(answer) for exp in _as_list(case["expected"]))
        if case.get("refusal"):
            cite_ok = True
        elif case["citation"] is None:
            cite_ok = len(sources) == 0
        else:
            cite_ok = any(c in sources for c in _as_list(case["citation"]))
        passed = fact_ok and cite_ok
        correct += int(passed)
        rows.append(
            {
                "question": case["question"],
                "expected": case["expected"],
                "citation": case["citation"],
                "fact_ok": fact_ok,
                "cite_ok": cite_ok,
                "passed": passed,
                "error": r.get("error", ""),
            }
        )
    return rows, correct


def save_run(run: dict) -> Path:
    out_dir = ROOT / "eval-runs"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{run['run_id']}.json"
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        from app.observability import TraceStore

        store = TraceStore(os.getenv("TRACE_DB_PATH", str(ROOT / "traces.db")))
        store.save_eval_run(run)
    except Exception as exc:  # noqa: BLE001 - JSON file is the primary record
        print(f"warning: could not save run to traces.db: {exc}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 34-question eval.")
    parser.add_argument("--url", default=None, help="Live API base URL (offline if omitted).")
    parser.add_argument("--cases", default=str(ROOT / "scripts" / "eval_cases.json"))
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Seconds between live questions (Gemini free-tier pacing).")
    from app.prompts import PROMPT_VERSIONS

    parser.add_argument("--prompt-version", default="v1",
                        choices=sorted(PROMPT_VERSIONS),
                        help="Prompt version to send with live requests (recorded with the run).")
    parser.add_argument("--judge", action="store_true",
                        help="Also run the LLM-as-judge on the open-ended cases (needs GEMINI_API_KEY).")
    parser.add_argument("--run-id", default=None,
                        help="Run id (default: <mode>_<prompt-version>_<YYYYmmdd-HHMMSS>).")
    args = parser.parse_args()

    try:
        cases = load_cases(args.cases)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    mode = "live" if args.url else "offline"
    run_id = args.run_id or (
        f"{mode}_{args.prompt_version}_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    print(f"Eval mode: {mode} ({len(cases)} questions, prompt {args.prompt_version})")
    started_at = time.time()
    results = (
        run_live(cases, args.url, delay=args.delay, prompt_version=args.prompt_version)
        if args.url
        else run_offline(cases)
    )
    rows, correct = score(results)

    judge_passed = 0
    judge_total = 0
    if args.judge:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("warning: --judge needs GEMINI_API_KEY; skipping judge")
        else:
            for i, (row, r) in enumerate(zip(rows, results), start=1):
                if i not in JUDGE_CASE_INDICES:
                    continue
                judge_total += 1
                verdict = judge_one(
                    r["case"]["question"], r["case"]["expected"], r["answer"], api_key
                )
                row["judge"] = verdict
                if verdict["verdict"] == "PASS":
                    judge_passed += 1
                print(f"  judge Q{i}: {verdict['verdict']} — {verdict['reason'][:120]}")
                time.sleep(2)  # pacing for the judge calls too

    print(f"{'Q':<4}{'PASS':<6}{'Fact':<6}{'Cite':<6}Question")
    for i, row in enumerate(rows, 1):
        flag = f" [judge: {row['judge']['verdict']}]" if "judge" in row else ""
        print(
            f"{i:<4}{'PASS' if row['passed'] else 'FAIL':<6}"
            f"{'ok' if row['fact_ok'] else 'MISS':<6}"
            f"{'ok' if row['cite_ok'] else 'MISS':<6}{row['question']}{flag}"
        )
        if not row["passed"]:
            print(f"      expected fact: {row['expected']!r} | citation: {row['citation']!r}"
                  + (f" | error: {row['error']}" if row.get("error") else ""))
    accuracy = correct / len(cases) if cases else 0.0
    print(f"\nAccuracy: {correct}/{len(cases)} = {100 * accuracy:.0f}%")
    if judge_total:
        print(f"Judge (open cases only): {judge_passed}/{judge_total} PASS")
    live_cost = sum(float(r.get("cost_usd", 0) or 0) for r in results)
    live_lat = [float(r.get("latency_ms", 0) or 0) for r in results if r.get("latency_ms")]
    if mode == "live":
        print(f"Live cost (list prices): ${live_cost:.6f} total "
              f"(${live_cost / len(cases):.6f}/question)")
        if live_lat:
            live_lat.sort()
            print(f"Live latency: p50 {live_lat[len(live_lat)//2]:.0f} ms, "
                  f"max {live_lat[-1]:.0f} ms")

    run = {
        "run_id": run_id,
        "started_at": started_at,
        "mode": mode,
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "prompt_version": args.prompt_version,
        "total": len(cases),
        "passed": correct,
        "accuracy": accuracy,
        "judge_passed": judge_passed,
        "judge_total": judge_total,
        "notes": (
            "offline mode is extractive (no LLM): prompt version is recorded "
            "but cannot change the offline score — offline measures retrieval, "
            "live measures the full stack including the prompt."
            if mode == "offline" else ""
        ),
        "results": rows,
    }
    path = save_run(run)
    print(f"Run saved: {path}")
    return 0 if correct == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
