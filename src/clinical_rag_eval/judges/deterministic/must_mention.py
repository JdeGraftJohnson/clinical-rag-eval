"""Every must_mention term from the case must appear in the answer body."""
from __future__ import annotations

import re

from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

NAME = "must_mention"
LAYER = "deterministic"


def judge_must_mention(*, case: EvalCase, answer: RagAnswer) -> list[JudgeFinding]:
    if case.refusal_expected or not case.must_mention:
        return []
    body = answer.answer_md.lower()
    missing = []
    for term in case.must_mention:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if not re.search(pattern, body):
            missing.append(term)
    if missing:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.IMPORTANT,
            score=1 - len(missing) / max(len(case.must_mention), 1),
            message=f"missing required terms: {', '.join(missing)}",
            evidence={"missing_terms": ",".join(missing)},
        )]
    return [JudgeFinding(
        judge=NAME, case_id=case.id, severity=JudgeSeverity.PASS, score=1.0,
        message=f"all {len(case.must_mention)} required terms present",
    )]


judge_must_mention.name = NAME       # type: ignore[attr-defined]
judge_must_mention.layer = LAYER     # type: ignore[attr-defined]
