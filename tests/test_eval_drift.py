"""Tests for eval scoring, the LLM-as-judge (mocked), run saving,
and drift detection."""

import json

import pytest

import scripts.eval as eval_mod
from scripts import drift


def _result(question, answer, citations, **case_overrides):
    case = {
        "question": question,
        "expected": "free shipping over $99",
        "citation": "docs/shipping.md",
    }
    case.update(case_overrides)
    return {"case": case, "answer": answer, "citations": citations}


def test_score_fact_and_citation():
    rows, correct = eval_mod.score([
        _result("q1", "Free shipping over $99!", [{"source": "docs/shipping.md"}]),
        _result("q2", "Something else", [{"source": "docs/shipping.md"}]),
        _result("q3", "Free shipping over $99!", [{"source": "docs/faq.md"}]),
    ])
    assert correct == 1
    assert rows[0]["passed"] is True and rows[0]["fact_ok"] is True
    assert rows[1]["fact_ok"] is False
    assert rows[2]["cite_ok"] is False


def test_score_refusal_only_needs_answer():
    _rows, correct = eval_mod.score([
        _result("q", "I don't know — the shop documents don't cover that.",
                [{"source": "docs/shipping.md"}], refusal=True,
                expected="I don't know — the shop documents don't cover that."),
    ])
    assert correct == 1  # citation not scored for refusals


def test_score_accepts_any_expected_variant():
    _rows, correct = eval_mod.score([
        _result("q", "Ships in 1 business day.",
                [{"source": "docs/shipping.md"}],
                expected=["1st business day", "1 business day"]),
    ])
    assert correct == 1


def test_judge_pass_parsed_from_verdict(monkeypatch):
    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{"content": {"parts": [
                    {"text": "VERDICT: PASS\nThe answer states the fact."}
                ]}}]
            }).encode()

    monkeypatch.setattr(
        eval_mod.urllib.request, "urlopen", lambda req, timeout=60: FakeResp()
    )
    out = eval_mod.judge_one("q", "fact", "answer with fact", "key")
    assert out["verdict"] == "PASS"


def test_judge_fail_and_error_paths(monkeypatch):
    class FakeResp:
        def __init__(self, text):
            self._text = text

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{"content": {"parts": [{"text": self._text}]}}]
            }).encode()

    monkeypatch.setattr(
        eval_mod.urllib.request, "urlopen",
        lambda req, timeout=60: FakeResp("VERDICT: FAIL\nWrong price."),
    )
    assert eval_mod.judge_one("q", "fact", "wrong", "key")["verdict"] == "FAIL"

    def boom(req, timeout=60):
        raise RuntimeError("network down")

    monkeypatch.setattr(eval_mod.urllib.request, "urlopen", boom)
    out = eval_mod.judge_one("q", "fact", "answer", "key")
    assert out["verdict"] == "ERROR"


def _run(run_id, passed_flags, prompt="v1", mode="live"):
    return {
        "run_id": run_id,
        "mode": mode,
        "prompt_version": prompt,
        "total": len(passed_flags),
        "passed": sum(passed_flags),
        "accuracy": sum(passed_flags) / len(passed_flags),
        "results": [
            {"question": f"Q{i+1}", "passed": p}
            for i, p in enumerate(passed_flags)
        ],
    }


def test_drift_flags_score_drop_and_flip():
    a = _run("a", [True] * 10)
    b = _run("b", [True] * 8 + [False] * 2)
    report = drift.compare(a, b)
    assert report["regression"] is True
    assert report["delta_accuracy"] == -0.2
    assert report["flips_down"] == ["Q9", "Q10"]


def test_drift_no_regression_on_improvement():
    a = _run("a", [True] * 8 + [False] * 2)
    b = _run("b", [True] * 10)
    report = drift.compare(a, b)
    assert report["regression"] is False
    assert report["flips_up"] == ["Q9", "Q10"]


def test_drift_flags_flip_even_when_total_unchanged():
    # One fix hiding one break: same total, still drift.
    a = _run("a", [True, False])
    b = _run("b", [False, True])
    report = drift.compare(a, b)
    assert report["regression"] is True
    assert report["flips_down"] == ["Q1"]
    assert report["flips_up"] == ["Q2"]


def test_drift_threshold_tolerates_small_drop():
    a = _run("a", [True] * 34)
    b = _run("b", [True] * 33 + [False])
    assert drift.compare(a, b, threshold=0.05)["regression"] is True  # flip still flags
    assert drift.compare(a, b, threshold=0.05)["delta_accuracy"] < 0


def test_save_run_writes_json_and_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_mod, "ROOT", tmp_path)
    monkeypatch.setenv("TRACE_DB_PATH", str(tmp_path / "traces.db"))
    run = _run("live_v1_test", [True] * 3)
    run["started_at"] = 1700000000.0
    run["judge_passed"] = 0
    run["judge_total"] = 0
    path = eval_mod.save_run(run)
    assert path.is_file()
    assert json.loads(path.read_text())["run_id"] == "live_v1_test"
    from app.observability import TraceStore

    assert len(TraceStore(tmp_path / "traces.db").list_eval_runs()) == 1


def _write_cases(tmp_path, cases):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def test_load_cases_shipped_set_is_valid():
    cases = eval_mod.load_cases(eval_mod.ROOT / "scripts" / "eval_cases.json")
    assert len(cases) == 34
    assert max(eval_mod.JUDGE_CASE_INDICES) <= len(cases)


def test_load_cases_rejects_empty_and_unreadable(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        eval_mod.load_cases(_write_cases(tmp_path, []))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        eval_mod.load_cases(bad)


def test_load_cases_names_the_broken_case(tmp_path):
    good = {"question": "q?", "expected": "fact", "citation": None}
    typo = dict(good, question="other?", refusla=True)
    with pytest.raises(ValueError, match="case 2.*unknown key"):
        eval_mod.load_cases(_write_cases(tmp_path, [good, typo]))
    refusal_with_citation = dict(
        good, question="btc?", refusal=True, citation="docs/faq.md"
    )
    with pytest.raises(ValueError, match="refusal cases must have citation null"):
        eval_mod.load_cases(_write_cases(tmp_path, [refusal_with_citation]))


def test_load_cases_rejects_duplicate_questions(tmp_path):
    case = {"question": "same?", "expected": "fact", "citation": None}
    with pytest.raises(ValueError, match="duplicate question"):
        eval_mod.load_cases(_write_cases(tmp_path, [case, dict(case)]))
