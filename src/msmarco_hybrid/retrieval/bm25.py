from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


class BM25Retriever:
    def __init__(self, pids: list[str], corpus_tokens: list[list[str]], k1: float = 0.9, b: float = 0.4):
        self.pids = pids
        self.bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.lower())

    @classmethod
    def build(cls, collection: dict[str, str], k1: float = 0.9, b: float = 0.4) -> "BM25Retriever":
        pids = list(collection.keys())
        corpus_tokens = [cls.tokenize(collection[pid]) for pid in pids]
        return cls(pids=pids, corpus_tokens=corpus_tokens, k1=k1, b=b)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        tokens = self.tokenize(query)
        scores = self.bm25.get_scores(tokens)
        if top_k <= 0:
            top_k = len(scores)
        top_k = min(top_k, len(scores))
        if top_k == 0:
            return []
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        sorted_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [(self.pids[idx], float(scores[idx])) for idx in sorted_indices]

    def save(self, path: str | Path) -> None:
        payload = {"pids": self.pids, "bm25": self.bm25}
        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Retriever":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        instance = cls.__new__(cls)
        instance.pids = payload["pids"]
        instance.bm25 = payload["bm25"]
        return instance
