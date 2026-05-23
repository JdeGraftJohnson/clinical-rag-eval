"""Paired auditor for the citation_coverage deterministic judge.

The deterministic judge flags missing DOIs by exact-string match. The auditor
re-inspects: a DOI might be present in spirit (different version, mirror URL,
shortDOI) even when the literal string is absent. Likewise, a citation count
might pass exact-match but still cite a wrong-edition meta-analysis that
doesn't actually support the claim.
"""
from __future__ import annotations

import json
import logging
import re

from clinical_rag_eval.judges.llm._client import grade
from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

LOG = logging.getLogger("clinical_rag_eval.audit.citation")

NAME = "citation_audit"
LAYER = "auditor"
PAIRS_WITH = "citation_coverage"

_SYSTEM = """You are an evidence-citation auditor reviewing a deterministic
judge's verdict on a clinical RAG answer. The deterministic judge does exact
DOI string matching. Your job: independently classify each finding it raised.

For each input finding, decide:
  confirmed  — the deterministic judge is correct; the citation IS missing
  dismissed  — the deterministic judge is wrong; the evidence IS present but
               in a form the string-match missed (shortDOI, version suffix,
               mirror URL, identical paper at a different DOI, etc.)
  escalated  — the deterministic judge was right AND the underlying problem
               is worse than reported (e.g. the answer cites a fundamentally
               wrong paper for the claim, not just the wrong DOI)

Return a JSON array, one object per input finding, in input order:

[
  {"verdict": "confirmed" | "dismissed" | "escalated", "rationale": "..."}
]
"""

_JSON_RE = re.compile(r"\[.*\]", re.DOTALL)


def audit_citation_coverage(
    *, case: EvalCase, answer: RagAnswer, findings: list[JudgeFinding]
) -> list[JudgeFinding]:
    citation_findings = [f for f in findings if f.judge == PAIRS_WITH]
    if not citation_findings:
        return []
    if not any(f.severity != JudgeSeverity.PASS for f in citation_findings):
        return citation_findings  # nothing to audit

    user_text = (
        f"QUESTION: {case.question}\n\n"
        f"EXPECTED CITATIONS: {case.expected_citations}\n"
        f"SHOULD-CITE: {case.should_cite}\n"
        f"ACTUALLY CITED: {[c.model_dump() for c in answer.citations]}\n\n"
        f"ANSWER BODY:\n{answer.answer_md}\n\n"
        f"DETERMINISTIC FINDINGS:\n"
        + "\n".join(
            f"- [{f.severity.value}] {f.message}" for f in citation_findings
        )
        + "\n\nReturn the JSON array only."
    )
    try:
        resp = grade(system=_SYSTEM, user_text=user_text)
    except Exception as e:
        LOG.warning("citation auditor failed for %s: %s", case.id, e)
        return citation_findings  # pass through unaudited

    verdicts = _parse_json(resp["text"])
    if verdicts is None or len(verdicts) != len(citation_findings):
        LOG.warning("auditor returned %d verdicts for %d findings — passing through",
                    len(verdicts or []), len(citation_findings))
        return citation_findings

    audited: list[JudgeFinding] = []
    for f, v in zip(citation_findings, verdicts):
        verdict = (v.get("verdict") or "confirmed").lower().strip()
        rationale = v.get("rationale", "")
        new_sev = f.severity
        if verdict == "dismissed":
            new_sev = JudgeSeverity.PASS
        elif verdict == "escalated":
            new_sev = JudgeSeverity.CRITICAL
        audited.append(JudgeFinding(
            judge=f.judge, case_id=f.case_id,
            severity=new_sev, score=f.score, message=f.message, evidence=f.evidence,
            auditor_verdict=verdict if verdict in {"confirmed", "dismissed", "escalated"} else "confirmed",
            auditor_message=rationale,
        ))
    return audited


def _parse_json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m: return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


audit_citation_coverage.name = NAME            # type: ignore[attr-defined]
audit_citation_coverage.layer = LAYER          # type: ignore[attr-defined]
audit_citation_coverage.pairs_with = PAIRS_WITH  # type: ignore[attr-defined]
