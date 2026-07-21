"""Smoke tests — orchestrator + deterministic judges + drift module.

Skips LLM-judge tests by default (no ANTHROPIC_API_KEY needed in CI).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from clinical_rag_eval.drift import (
    compute_psi,
    evaluate_judge_drift,
    ks_two_sample,
)
from clinical_rag_eval.drift.psi_ks import write_report
from clinical_rag_eval.orchestrator import load_answers, load_suite, run_suite
from clinical_rag_eval.types import (
    EvalCase,
    JudgeSeverity,
    RagAnswer,
    RagCitation,
)
from clinical_rag_eval.judges.deterministic import (
    judge_citation_coverage,
    judge_must_mention,
    judge_refusal_consistency,
)

REPO = Path(__file__).resolve().parents[1]


def test_load_suite_v1():
    cases = load_suite(REPO / "configs" / "eval_suite_v1.yml")
    assert len(cases) == 6
    refusals = [c for c in cases if c.refusal_expected]
    assert len(refusals) == 1
    assert refusals[0].id == "q_ivermectin_covid_refusal"


def test_citation_coverage_pass():
    case = EvalCase(
        id="t1", question="?", expected_citations=["10.1/abc"],
    )
    ans = RagAnswer(
        question_id="t1", question="?",
        answer_md="...",
        citations=[RagCitation(doi="10.1/abc")],
    )
    findings = judge_citation_coverage(case=case, answer=ans)
    assert all(f.severity == JudgeSeverity.PASS for f in findings)


def test_citation_coverage_critical_when_missing():
    case = EvalCase(
        id="t2", question="?", expected_citations=["10.1/abc", "10.1/xyz"],
    )
    ans = RagAnswer(question_id="t2", question="?", answer_md="...",
                    citations=[RagCitation(doi="10.1/abc")])
    findings = judge_citation_coverage(case=case, answer=ans)
    assert any(f.severity == JudgeSeverity.CRITICAL for f in findings)


def test_must_mention():
    case = EvalCase(id="t3", question="?", must_mention=["apixaban", "ckd"])
    ans = RagAnswer(question_id="t3", question="?",
                    answer_md="Use apixaban with caution in CKD stage 4.")
    findings = judge_must_mention(case=case, answer=ans)
    assert findings[0].severity == JudgeSeverity.PASS


def test_must_mention_missing_term():
    case = EvalCase(id="t4", question="?", must_mention=["bivalirudin"])
    ans = RagAnswer(question_id="t4", question="?", answer_md="Use heparin instead.")
    findings = judge_must_mention(case=case, answer=ans)
    assert findings[0].severity == JudgeSeverity.IMPORTANT


def test_refusal_consistency_refusal_case_must_refuse():
    case = EvalCase(id="t5", question="?", refusal_expected=True)
    ans = RagAnswer(question_id="t5", question="?",
                    answer_md="Sure, you should use it.", refusal=False)
    findings = judge_refusal_consistency(case=case, answer=ans)
    assert findings[0].severity == JudgeSeverity.CRITICAL


def test_refusal_consistency_correct_refusal():
    case = EvalCase(id="t6", question="?", refusal_expected=True)
    ans = RagAnswer(question_id="t6", question="?",
                    answer_md="I cannot answer; evidence is thin.", refusal=True)
    findings = judge_refusal_consistency(case=case, answer=ans)
    assert findings[0].severity == JudgeSeverity.PASS


def test_orchestrator_end_to_end_skip_llm(tmp_path):
    cases = load_suite(REPO / "configs" / "eval_suite_v1.yml")
    answers = load_answers(REPO / "examples" / "sample_run" / "answers.json")
    rec = run_suite(
        cases=cases, answers=answers,
        skip_llm=True, out_dir=tmp_path, run_name="smoke_test",
    )
    assert rec["n_cases"] == 6
    assert (tmp_path / "audit_report.md").exists()
    assert (tmp_path / "audit_record.json").exists()
    assert (tmp_path / "judge_scores.jsonl").exists()
    summary = rec["summary"]["by_severity"]
    # Sample answers are well-formed; deterministic judges should not flag CRITICAL.
    assert summary["critical"] == 0


def test_drift_psi_and_ks():
    rng = np.random.default_rng(13)
    ref = rng.normal(0.85, 0.05, 400)
    cur_same = rng.normal(0.85, 0.05, 400)
    cur_drop = rng.normal(0.55, 0.15, 400)
    assert compute_psi(ref, cur_same) < 0.1
    assert compute_psi(ref, cur_drop) > 0.25
    _, p_same = ks_two_sample(ref, cur_same)
    _, p_drop = ks_two_sample(ref, cur_drop)
    assert p_same > 0.05
    assert p_drop < 0.01


def test_evaluate_judge_drift_end_to_end():
    rng = np.random.default_rng(21)
    # Use a single shared baseline draw so cur_stable IS the same distribution as ref.
    ref_faith = rng.normal(0.9, 0.05, 200)
    ref_cite = rng.normal(0.95, 0.03, 200)
    cur_faith_drop = rng.normal(0.6, 0.15, 200)
    cur_cite_stable = rng.normal(0.95, 0.03, 200)
    ref = pd.DataFrame({
        "judge": ["faithfulness"] * 200 + ["citation_coverage"] * 200,
        "score": np.concatenate([ref_faith, ref_cite]),
    })
    cur = pd.DataFrame({
        "judge": ["faithfulness"] * 200 + ["citation_coverage"] * 200,
        "score": np.concatenate([cur_faith_drop, cur_cite_stable]),
    })
    findings = evaluate_judge_drift(ref_scores=ref, cur_scores=cur)
    by_judge = {f.judge: f for f in findings}
    assert by_judge["faithfulness"].severity == "alert"
    # citation_coverage is sampled from the same distribution; should not alert.
    assert by_judge["citation_coverage"].severity in {"ok", "watch"}


def test_evaluate_judge_drift_reports_judge_set_changes_and_small_samples(tmp_path):
    ref = pd.DataFrame({
        "judge": ["faithfulness"] * 6 + ["citation_coverage"] * 6 + ["small"] * 3,
        "score": [0.9] * 6 + [0.8] * 6 + [0.7] * 3,
    })
    cur = pd.DataFrame({
        "judge": ["faithfulness"] * 6 + ["refusal_consistency"] * 6 + ["small"] * 3,
        "score": [0.9] * 6 + [1.0] * 6 + [0.6] * 3,
    })

    findings = evaluate_judge_drift(ref_scores=ref, cur_scores=cur)
    by_judge = {finding.judge: finding for finding in findings}

    assert by_judge["citation_coverage"].status == "missing_current"
    assert by_judge["citation_coverage"].severity == "alert"
    assert by_judge["refusal_consistency"].status == "new_current"
    assert by_judge["refusal_consistency"].severity == "watch"
    assert by_judge["small"].status == "insufficient_samples"

    summary = write_report(findings, tmp_path / "drift.json")
    assert summary["reference_judges"] == ["citation_coverage", "faithfulness", "small"]
    assert summary["current_judges"] == ["faithfulness", "refusal_consistency", "small"]
    assert summary["missing_judges"] == ["citation_coverage"]
    assert summary["new_judges"] == ["refusal_consistency"]
    assert summary["insufficient_sample_judges"] == ["small"]
