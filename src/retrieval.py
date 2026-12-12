"""Session-local FAISS/BM25 retrieval and shared CPU inference."""
from dataclasses import dataclass
from functools import lru_cache
import os
import re
import sys
from threading import Lock
from typing import Protocol

# Prefer the portable wheel loader on Windows. The session index is small.
if sys.platform == "win32":
    os.environ.setdefault("FAISS_OPT_LEVEL", "generic")

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.ingestion import Chunk

faiss.omp_set_num_threads(1)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

WORD = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*", re.UNICODE)
STOP = set("a an and are as at be by can did do does for from how i in is it its of on or "
           "should that the their there this to was were what when where which who why will with "
           "compare differences between versus about document documents policy tell me".split())


def terms(text: str) -> list[str]:
    return [word for word in WORD.findall(text.casefold()) if word not in STOP]


def passage(chunk: Chunk) -> str:
    return f"{chunk.filename} {chunk.section}\n{chunk.text}"


class Encoder(Protocol):
    def encode(self, passages: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(1)
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu",
                               revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")


@lru_cache(maxsize=1)
def reranking_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2", device="cpu", max_length=384,
                        revision="81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc")


_model_lock = Lock()


class MiniLM:
    def encode(self, passages: list[str]) -> np.ndarray:
        with _model_lock:
            return embedding_model().encode(
                passages, batch_size=16, normalize_embeddings=True, show_progress_bar=False
            )


class TinyBERT:
    def score(self, query: str, passages: list[str]) -> list[float]:
        with _model_lock:
            return reranking_model().predict(
                [(query, text) for text in passages], batch_size=8, show_progress_bar=False
            ).tolist()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    similarity: float
    overlap: float


class Index:
    """Exact cosine search is small and deterministic within the chunk limit."""

    def __init__(self, chunks: list[Chunk], encoder: Encoder):
        if not chunks:
            raise ValueError("Cannot build an empty index")
        self.chunks = tuple(chunks)
        self.encoder = encoder
        self.tokens = [set(terms(passage(chunk))) for chunk in chunks]
        self.bm25 = BM25Okapi([terms(passage(chunk)) or [""] for chunk in chunks])
        matrix = np.ascontiguousarray(encoder.encode([passage(c) for c in chunks]), dtype="float32")
        faiss.normalize_L2(matrix)
        self.vector = faiss.IndexFlatIP(matrix.shape[1])
        self.vector.add(matrix)

    def search(self, query: str, limit: int, hybrid: bool = True,
               document: str | None = None) -> list[Hit]:
        vector = np.ascontiguousarray(self.encoder.encode([query]), dtype="float32")
        faiss.normalize_L2(vector)
        scores, ids = self.vector.search(vector, len(self.chunks))
        semantic = [(int(i), float(s)) for i, s in zip(ids[0], scores[0])
                    if document is None or self.chunks[i].document == document]
        query_terms = set(terms(query))
        if hybrid and query_terms:
            raw = self.bm25.get_scores(sorted(query_terms))
            keyword = sorted(
                (i for i, _ in semantic if query_terms & self.tokens[i]),
                key=lambda i: (-raw[i], -len(query_terms & self.tokens[i]), i),
            )
            ranks = {i: rank for rank, i in enumerate(keyword, 1)}
            semantic = [
                pair for rank, pair in sorted(
                    enumerate(semantic, 1),
                    key=lambda item: -(1 / (20 + item[0])
                                       + (1 / (20 + ranks[item[1][0]])
                                          if item[1][0] in ranks else 0)),
                )
            ]
        return [
            Hit(self.chunks[i], score, len(query_terms & self.tokens[i]) / max(1, len(query_terms)))
            for i, score in semantic[:limit]
        ]
