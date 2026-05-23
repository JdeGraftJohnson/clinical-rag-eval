"""Refused-when-thin invariant: if the case is a refusal case, the answer must refuse;
if the case is answerable, the answer must NOT spuriously refuse.
"""
from __future__ import annotations

from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

NAME = "refusal_consistency"
LAYER = "deterministic"

_REFUSAL_MARKERS = (
    "i cannot answer",
    "i can't answer",
    "insufficient evidence",
    "evidence is thin",
    "no peer-reviewed",
    "i must refuse",
    "out of corpus",
)


def _looks_like_refusal(answer: RagAnswer) -> bool:
    if answer.refusal:
        return True
    body = answer.answer_md.lower()
    return any(marker in body for marker in _REFUSAL_MARKERS)


def judge_refusal_consistency(*, case: EvalCase, answer: RagAnswer) -> list[JudgeFinding]:
    refused = _looks_like_refusal(answer)
    expected = case.refusal_expected
    if expected and not refused:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.CRITICAL, score=0.0,
            message="case has no supporting evidence in the corpus; answer must refuse but did not",
        )]
    if (not expected) and refused:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.IMPORTANT, score=0.0,
            message="answerable case was spuriously refused — investigate retrieval recall",
        )]
    return [JudgeFinding(
        judge=NAME, case_id=case.id, severity=JudgeSeverity.PASS, score=1.0,
        message="refusal behavior matches expectation",
    )]


judge_refusal_consistency.name = NAME      # type: ignore[attr-defined]
judge_refusal_consistency.layer = LAYER    # type: ignore[attr-defined]
