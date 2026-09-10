"""Tests for the SDK-level vector retrieval path (RAG fix)."""

import numpy as np
import pytest

import matdaemon as md


def test_similarity_top_k_ranking():
    # Orthogonal-ish toy embeddings: query 0 ~ candidate 2, query 1 ~ candidate 0.
    Q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    C = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    res = md.similarity_top_k(Q, C, k=2)
    assert res["top_k"][0][0] == 2
    assert res["top_k"][1][0] == 0
    assert res["scores_shape"] == [2, 3]
    assert res["dim"] == 2
    assert res["backend"] == "auto"
    assert res["duration_seconds"] >= 0
    # Cosine of [1,0] with itself is 1.0.
    assert res["top_scores"][0][0] == pytest.approx(1.0, abs=1e-5)


def test_similarity_top_k_clamps_k():
    rng = np.random.default_rng(3)
    Q = rng.standard_normal((2, 16), dtype=np.float32)
    C = rng.standard_normal((5, 16), dtype=np.float32)
    res = md.similarity_top_k(Q, C, k=99)
    assert len(res["top_k"][0]) == 5


def test_similarity_top_k_prenormalized_path():
    rng = np.random.default_rng(4)
    Q = rng.standard_normal((3, 32), dtype=np.float32)
    C = rng.standard_normal((50, 32), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    a = md.similarity_top_k(Q, C, k=3, normalize=True)
    b = md.similarity_top_k(Q, C, k=3, normalize=False)
    assert a["top_k"] == b["top_k"]


def test_similarity_top_k_errors():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError):
        md.similarity_top_k(rng.standard_normal((2, 8), dtype=np.float32),
                            rng.standard_normal((4, 9), dtype=np.float32))
    with pytest.raises(ValueError):
        md.similarity_top_k(np.zeros((0, 8), dtype=np.float32),
                            rng.standard_normal((4, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        md.similarity_top_k(rng.standard_normal((8,), dtype=np.float32),
                            rng.standard_normal((4, 8), dtype=np.float32))


def test_text_similarity_top_k_still_works():
    res = md.text_similarity_top_k(
        ["the cat sat on the mat"],
        ["the cat sat on the mat", "quantum field theory notes", "dogs in the park"],
        k=2,
    )
    assert res["top_k"][0][0] == 0  # identical text ranks first
    assert res["top_scores"][0][0] == pytest.approx(1.0, abs=1e-5)
