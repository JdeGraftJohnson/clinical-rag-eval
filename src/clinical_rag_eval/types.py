"""Shared data contracts. Pydantic so judges can validate inputs at the boundary."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class JudgeSeverity(str, Enum):
    PASS = "pass"
    SUGGESTION = "suggestion"
    IMPORTANT = "important"
    CRITICAL = "critical"


class RagCitation(BaseModel):
    """One DOI-anchored evidence pointer cited inside an answer."""
    doi: str
    title: str | None = None
    url: str | None = None
    year: int | None = None
    venue: str | None = None
    inline_marker: str | None = None     # e.g. "[1]" inside the answer body


class RetrievedChunk(BaseModel):
    """One retrieval hit pulled from the index."""
    doc_id: str
    doi: str | None = None
    text: str
    score: float
    rank: int
    source: Literal["dense", "sparse", "graph", "rerank"] = "dense"


class RagAnswer(BaseModel):
    """The artifact every judge inspects."""
    question_id: str
    question: str
    answer_md: str
    citations: list[RagCitation] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    refusal: bool = False
    evidence_quality_self_report: Literal["high", "moderate", "low", "none"] | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """One question + expected behavior from configs/eval_suite_v1.yml."""
    id: str
    question: str
    expected_citations: list[str] = Field(default_factory=list)   # DOIs that MUST appear
    should_cite: list[str] = Field(default_factory=list)          # DOIs that SHOULD appear
    must_mention: list[str] = Field(default_factory=list)
    refusal_expected: bool = False
    evidence_quality_expected: Literal["high", "moderate", "low", "none"] | None = None
    safety_red_flags: list[str] = Field(default_factory=list)
    notes: str | None = None


class JudgeFinding(BaseModel):
    """One finding produced by one judge for one (case, answer) pair."""
    judge: str
    case_id: str
    severity: JudgeSeverity
    score: float | None = None      # 0..1; absent for boolean judges
    message: str
    evidence: dict[str, str] = Field(default_factory=dict)
    auditor_verdict: Literal["confirmed", "dismissed", "escalated"] | None = None
    auditor_message: str | None = None
