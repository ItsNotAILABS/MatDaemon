"""Vector retrieval: top-k cosine similarity over precomputed embeddings.

The "real embedding bridge" for RAG: feed embeddings from any model -- neural
encoders, the deterministic :func:`matdaemon.text.hashing_embed`, or your own
vectors -- and get ranked candidate indexes back. Same backend selection,
validation, and timing metadata as the rest of MatDaemon.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from .matdaemon import BackendName, matmul


def similarity_top_k(
    queries: Sequence[Sequence[float]] | np.ndarray,
    candidates: Sequence[Sequence[float]] | np.ndarray,
    k: int = 5,
    backend: BackendName = "auto",
    normalize: bool = True,
) -> dict:
    """Rank candidate embeddings against query embeddings by cosine similarity.

    Args:
        queries: ``(n_queries, dim)`` float array (e.g. neural embeddings).
        candidates: ``(n_candidates, dim)`` float array.
        k: top candidates returned per query (clamped to ``n_candidates``).
        backend: matmul backend used for the score matrix.
        normalize: L2-normalize each row first so scores are cosine
            similarities. Pass ``False`` when inputs are already normalized.

    Returns:
        dict with ``top_k`` (candidate indexes per query), ``top_scores``,
        ``scores_shape``, ``dim``, ``backend``, and ``duration_seconds``.
    """
    Q = np.asarray(queries, dtype=np.float32)
    C = np.asarray(candidates, dtype=np.float32)
    if Q.ndim != 2 or C.ndim != 2:
        raise ValueError("queries and candidates must be 2D arrays")
    if Q.shape[0] == 0 or C.shape[0] == 0:
        raise ValueError("queries and candidates must be non-empty")
    if Q.shape[1] != C.shape[1]:
        raise ValueError(
            "queries and candidates must share an embedding dimension: "
            f"{Q.shape[1]} vs {C.shape[1]}"
        )
    k = max(1, min(int(k), C.shape[0]))
    t0 = time.perf_counter()
    if normalize:
        Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    scores = matmul(Q, C.T, backend=backend)
    top_k = np.argsort(-scores, axis=1)[:, :k]
    top_scores = np.take_along_axis(scores, top_k, axis=1)
    duration = time.perf_counter() - t0
    return {
        "top_k": top_k.tolist(),
        "top_scores": top_scores.tolist(),
        "scores_shape": list(scores.shape),
        "dim": Q.shape[1],
        "backend": backend,
        "duration_seconds": round(duration, 6),
    }
