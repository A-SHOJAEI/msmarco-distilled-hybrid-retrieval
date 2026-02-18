from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


def build_faiss_index(embeddings: np.ndarray, index_type: str = "flatip") -> faiss.Index:
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    index_type = index_type.lower()
    if index_type == "flatip":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "flatl2":
        index = faiss.IndexFlatL2(dim)
    else:
        raise ValueError(f"Unsupported FAISS index type: {index_type}")

    index.add(embeddings)
    return index


def save_faiss_index(index: faiss.Index, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_faiss_index(path: str | Path) -> faiss.Index:
    return faiss.read_index(str(path))


def search_index(index: faiss.Index, query_embeddings: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    if query_embeddings.dtype != np.float32:
        query_embeddings = query_embeddings.astype(np.float32)
    scores, indices = index.search(query_embeddings, top_k)
    return scores, indices
