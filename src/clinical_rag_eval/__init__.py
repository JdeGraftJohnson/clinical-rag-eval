"""clinical-rag-eval — production evaluation harness for clinical RAG systems.

Deterministic + LLM-as-judge graders, paired LLM auditors implementing a
scalable-oversight pattern, PSI/KS drift monitoring on judge scores, and
MLflow / LangSmith experiment tracking.
"""
from clinical_rag_eval.types import (
    EvalCase,
    JudgeFinding,
    JudgeSeverity,
    RagAnswer,
    RagCitation,
    RetrievedChunk,
)

__version__ = "0.1.0"
__all__ = [
    "EvalCase",
    "JudgeFinding",
    "JudgeSeverity",
    "RagAnswer",
    "RagCitation",
    "RetrievedChunk",
]
