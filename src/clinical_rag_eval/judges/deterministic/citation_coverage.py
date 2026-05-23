"""Every expected DOI must appear in the answer's citation list."""
from __future__ import annotations

from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

NAME = "citation_coverage"
LAYER = "deterministic"


def judge_citation_coverage(*, case: EvalCase, answer: RagAnswer) -> list[JudgeFinding]:
    if case.refusal_expected:
        return []
    cited = {c.doi.lower().strip() for c in answer.citations if c.doi}
    expected = {d.lower().strip() for d in case.expected_citations}
    should = {d.lower().strip() for d in case.should_cite}

    findings: list[JudgeFinding] = []
    missing_expected = sorted(expected - cited)
    if missing_expected:
        findings.append(JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.CRITICAL,
            score=0.0,
            message=f"missing required citation(s): {', '.join(missing_expected)}",
            evidence={"missing": ",".join(missing_expected), "cited": ",".join(sorted(cited))},
        ))
    missing_should = sorted(should - cited)
    if missing_should:
        findings.append(JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.SUGGESTION,
            score=1 - len(missing_should) / max(len(should), 1),
            message=f"missing should-cite reference(s): {', '.join(missing_should)}",
            evidence={"missing": ",".join(missing_should)},
        ))
    if not findings:
        coverage = len(expected & cited) / max(len(expected), 1) if expected else 1.0
        findings.append(JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.PASS,
            score=coverage,
            message=f"all required citations present (coverage={coverage:.2f})",
        ))
    return findings


judge_citation_coverage.name = NAME            # type: ignore[attr-defined]
judge_citation_coverage.layer = LAYER          # type: ignore[attr-defined]
