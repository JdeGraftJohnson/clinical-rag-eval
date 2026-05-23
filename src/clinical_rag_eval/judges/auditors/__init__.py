"""Paired LLM auditors — scalable-oversight pattern.

Every deterministic finding can be confirmed, dismissed, or escalated by a
paired LLM auditor. The auditor reads the same evidence the deterministic
judge saw and independently classifies the finding. Disagreement is itself a
signal: an "escalated" verdict promotes the finding to CRITICAL.

Mirrors proposal-ops-judges/services/judges/auditors/ exactly.
"""
from clinical_rag_eval.judges.auditors.citation_audit import audit_citation_coverage

ALL = [audit_citation_coverage]
