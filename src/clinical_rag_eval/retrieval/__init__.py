"""Retrieval layer — sentence-transformers (PyTorch) + BM25 + optional rerank.

Heavy deps live under the [retrieval] extras. Imports lazily; the orchestrator
can run with skip-retrieval if pre-computed answers + chunks are supplied
(the common case for evaluation harnesses).
"""
from clinical_rag_eval.retrieval.embed import HybridRetriever

__all__ = ["HybridRetriever"]
