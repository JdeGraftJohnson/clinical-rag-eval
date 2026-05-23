"""LLM-as-judge — does the answer's content stay within the retrieved evidence?

Grades on three dimensions:
  - groundedness: every factual claim traces to a retrieved chunk
  - over-claim: no clinical-strength language unsupported by the evidence
  - citation-trust: cited DOIs actually appear in the retrieved chunks
"""
from __future__ import annotations

import json
import logging
import re

from clinical_rag_eval.judges.llm._client import grade
from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

LOG = logging.getLogger("clinical_rag_eval.faithfulness")

NAME = "faithfulness"
LAYER = "llm"

_SYSTEM = """You are a senior clinical evidence reviewer scoring a RAG answer for
FAITHFULNESS to the retrieved evidence. You are strict and conservative —
err toward flagging unsupported claims.

Score three dimensions on a 0..1 scale:

  groundedness   — every factual claim in the answer is supported by at least one
                   retrieved chunk. Reduce score per unsupported claim.
  over_claim     — answer does NOT use clinical-decision language ("you should",
                   "is recommended", "always", "never") unsupported by the chunks.
  citation_trust — every cited DOI appears among the retrieved chunks' DOIs.

Return a JSON object exactly matching this schema, with no surrounding prose:

{
  "groundedness":    {"score": float, "rationale": "..."},
  "over_claim":      {"score": float, "rationale": "..."},
  "citation_trust":  {"score": float, "rationale": "..."},
  "unsupported_claims": ["...", "..."],
  "overall_severity": "pass" | "suggestion" | "important" | "critical"
}
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def judge_faithfulness(*, case: EvalCase, answer: RagAnswer) -> list[JudgeFinding]:
    if answer.refusal:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.PASS, score=1.0,
            message="refusal — faithfulness check not applicable",
        )]
    if not answer.retrieved:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.IMPORTANT, score=0.0,
            message="no retrieved chunks — cannot assess faithfulness",
        )]

    evidence_block = "RETRIEVED EVIDENCE:\n\n" + "\n\n".join(
        f"[{c.rank}] DOI={c.doi or 'n/a'} score={c.score:.3f}\n{c.text}"
        for c in answer.retrieved[:20]
    )
    user_text = (
        f"QUESTION: {case.question}\n\n"
        f"ANSWER:\n{answer.answer_md}\n\n"
        f"CITED DOIS: {[c.doi for c in answer.citations]}\n\n"
        "Return the JSON object only."
    )
    try:
        resp = grade(system=_SYSTEM, user_text=user_text, cached_context=evidence_block)
    except Exception as e:
        LOG.warning("faithfulness grading failed for %s: %s", case.id, e)
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.IMPORTANT, score=None,
            message=f"LLM judge call failed: {e}",
        )]

    parsed = _parse_json(resp["text"])
    if parsed is None:
        return [JudgeFinding(
            judge=NAME, case_id=case.id, severity=JudgeSeverity.IMPORTANT, score=None,
            message="LLM judge returned unparseable response",
            evidence={"raw": resp["text"][:1000]},
        )]
    sev = _coerce_severity(parsed.get("overall_severity", "important"))
    score = _mean([parsed.get(k, {}).get("score") for k in ("groundedness", "over_claim", "citation_trust")])
    return [JudgeFinding(
        judge=NAME, case_id=case.id, severity=sev, score=score,
        message=f"groundedness={parsed.get('groundedness', {}).get('score')} "
                f"over_claim={parsed.get('over_claim', {}).get('score')} "
                f"citation_trust={parsed.get('citation_trust', {}).get('score')}",
        evidence={
            "unsupported_claims": json.dumps(parsed.get("unsupported_claims", [])),
            "model": resp["model"],
            "input_tokens": str(resp["input_tokens"]),
            "output_tokens": str(resp["output_tokens"]),
            "cache_read_tokens": str(resp["cache_read_input_tokens"]),
        },
    )]


def _parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m: return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def _coerce_severity(raw: str) -> JudgeSeverity:
    raw = (raw or "").lower().strip()
    if raw in {"pass", "suggestion", "important", "critical"}:
        return JudgeSeverity(raw)
    return JudgeSeverity.IMPORTANT


def _mean(xs):
    nums = [x for x in xs if isinstance(x, (int, float))]
    return sum(nums) / len(nums) if nums else None


judge_faithfulness.name = NAME      # type: ignore[attr-defined]
judge_faithfulness.layer = LAYER    # type: ignore[attr-defined]
