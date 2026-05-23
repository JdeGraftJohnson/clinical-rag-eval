"""Deterministic judges — pure Python, no LLM calls. Cheap, fast, reliable."""
from clinical_rag_eval.judges.deterministic.citation_coverage import judge_citation_coverage
from clinical_rag_eval.judges.deterministic.refusal_consistency import judge_refusal_consistency
from clinical_rag_eval.judges.deterministic.must_mention import judge_must_mention

ALL = [
    judge_citation_coverage,
    judge_refusal_consistency,
    judge_must_mention,
]
