"""Hybrid retriever — dense (sentence-transformers, PyTorch) + sparse (BM25).

Skeleton. The eval harness runs against pre-computed answers in the common
case; this module is for when the user wants the harness to drive an actual
RAG pipeline end-to-end.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from clinical_rag_eval.types import RetrievedChunk

LOG = logging.getLogger("clinical_rag_eval.retrieval")


@dataclass
class Document:
    doc_id: str
    text: str
    doi: str | None = None
    meta: dict[str, str] = field(default_factory=dict)


@dataclass
class HybridRetriever:
    dense_model: str = "BAAI/bge-large-en-v1.5"
    top_k: int = 12
    score_floor: float = 0.62
    rerank: bool = False

    def __post_init__(self) -> None:
        self._embedder = None
        self._bm25 = None
        self._docs: list[Document] = []

    def index(self, docs: Iterable[Document]) -> None:
        self._docs = list(docs)
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.dense_model)
            self._embeddings = self._embedder.encode(
                [d.text for d in self._docs], normalize_embeddings=True,
            )
        except ImportError:
            LOG.warning("sentence-transformers not installed; dense retrieval disabled")
            self._embedder = None
        try:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([d.text.lower().split() for d in self._docs])
        except ImportError:
            LOG.warning("rank-bm25 not installed; sparse retrieval disabled")
            self._bm25 = None

    def query(self, q: str) -> list[RetrievedChunk]:
        if not self._docs:
            return []
        candidates: dict[str, RetrievedChunk] = {}
        if self._embedder is not None:
            import numpy as np
            qv = self._embedder.encode([q], normalize_embeddings=True)
            sims = (self._embeddings @ qv.T).flatten()
            order = sims.argsort()[::-1][: self.top_k]
            for rank, idx in enumerate(order, start=1):
                d = self._docs[int(idx)]
                if float(sims[idx]) < self.score_floor: continue
                candidates[d.doc_id] = RetrievedChunk(
                    doc_id=d.doc_id, doi=d.doi, text=d.text,
                    score=float(sims[idx]), rank=rank, source="dense",
                )
        if self._bm25 is not None:
            scores = self._bm25.get_scores(q.lower().split())
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]
            for rank, idx in enumerate(order, start=1):
                d = self._docs[idx]
                key = d.doc_id
                if key not in candidates or candidates[key].score < scores[idx]:
                    candidates[key] = RetrievedChunk(
                        doc_id=d.doc_id, doi=d.doi, text=d.text,
                        score=float(scores[idx]), rank=rank, source="sparse",
                    )
        out = sorted(candidates.values(), key=lambda c: -c.score)[: self.top_k]
        for r, c in enumerate(out, start=1):
            c.rank = r
        return out
