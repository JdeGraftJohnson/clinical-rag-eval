"""Judge registry — deterministic, LLM, paired auditor.

Implements the scalable-oversight pattern lifted from proposal-ops-judges:
every deterministic finding may be re-inspected by a paired LLM auditor that
can confirm, dismiss, or escalate. The orchestrator merges all three layers
into a single severity-banded AUDIT.md.
"""
from __future__ import annotations

from typing import Callable, Protocol

from clinical_rag_eval.types import EvalCase, JudgeFinding, RagAnswer


class Judge(Protocol):
    name: str
    layer: str  # 'deterministic' | 'llm' | 'auditor'

    def __call__(self, *, case: EvalCase, answer: RagAnswer) -> list[JudgeFinding]:
        ...


JudgeFn = Callable[..., list[JudgeFinding]]
