"""Hybrid retrieval over diff chunks: BM25 + static embeddings, fused with RRF."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from strata.chunk import Chunk

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
DEFAULT_MODEL = "minishlab/potion-base-8M"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "so",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Split camelCase/snake_case identifiers and drop English filler words."""
    out: list[str] = []
    for tok in TOKEN_RE.findall(text or ""):
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok)
        for part in spaced.split("_"):
            for word in part.split():
                word = word.strip().lower()
                if len(word) > 1 and word not in STOPWORDS:
                    out.append(word)
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vec_rank: int | None


class HybridIndex:
    def __init__(self, chunks: list[Chunk], model_name: str = DEFAULT_MODEL) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self.corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus)

        from model2vec import StaticModel
        self.model = StaticModel.from_pretrained(model_name)

        emb = np.asarray(self.model.encode([c.text for c in chunks]), dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.embeddings = emb / np.clip(norms, 1e-9, None)

    def _bm25_top(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _vec_top(self, query: str, k: int) -> list[tuple[int, float]]:
        vec = np.asarray(self.model.encode([query]), dtype=np.float32)[0]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-9)
        scores = self.embeddings @ vec
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, k: int = 8, rrf_k: int = 60) -> list[Hit]:
        bm = self._bm25_top(query, k * 3)
        vc = self._vec_top(query, k * 3)

        fused: dict[int, float] = {}
        for rank, (idx, _) in enumerate(bm):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (idx, _) in enumerate(vc):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        bm_ranks = {idx: r for r, (idx, _) in enumerate(bm)}
        vc_ranks = {idx: r for r, (idx, _) in enumerate(vc)}

        return [
            Hit(
                chunk=self.chunks[idx],
                score=score,
                bm25_rank=bm_ranks.get(idx),
                vec_rank=vc_ranks.get(idx),
            )
            for idx, score in best
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "embeddings": self.embeddings,
                    "corpus": self.corpus,
                    "model_name": self.model_name,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "HybridIndex":
        with path.open("rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.chunks = state["chunks"]
        obj.embeddings = state["embeddings"]
        obj.corpus = state["corpus"]
        obj.model_name = state["model_name"]
        obj.bm25 = BM25Okapi(state["corpus"])
        from model2vec import StaticModel
        obj.model = StaticModel.from_pretrained(state["model_name"])
        return obj