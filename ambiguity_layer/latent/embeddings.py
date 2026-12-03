"""MiniLM sentence embeddings for the cosine-equivalence ablation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from ambiguity_layer import config


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    return np.asarray(model.encode(texts, normalize_embeddings=True))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))
