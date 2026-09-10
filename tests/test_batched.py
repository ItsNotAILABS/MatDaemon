"""Tests for batched_matmul and attention_scores."""

import numpy as np
import pytest

import matdaemon as md


@pytest.fixture()
def rng():
    return np.random.default_rng(11)


def test_batched_matmul_matches_numpy(rng):
    A = rng.standard_normal((4, 32, 16), dtype=np.float32)
    B = rng.standard_normal((4, 16, 8), dtype=np.float32)
    for backend in ("auto", "numpy", "tiled"):
        out = md.batched_matmul(A, B, backend=backend)
        assert out.shape == (4, 32, 8)
        np.testing.assert_allclose(out, np.matmul(A, B), rtol=1e-4, atol=1e-4)


def test_batched_matmul_broadcast(rng):
    A = rng.standard_normal((2, 8, 8), dtype=np.float32)
    B = rng.standard_normal((8, 8), dtype=np.float32)  # broadcasts over batch
    out = md.batched_matmul(A, B)
    assert out.shape == (2, 8, 8)
    np.testing.assert_allclose(out[0], A[0] @ B, rtol=1e-5, atol=1e-5)


def test_batched_matmul_2d_matches_matmul(rng):
    A = rng.standard_normal((64, 32), dtype=np.float32)
    B = rng.standard_normal((32, 16), dtype=np.float32)
    np.testing.assert_allclose(md.batched_matmul(A, B), md.matmul(A, B), rtol=1e-5, atol=1e-5)


def test_batched_matmul_errors(rng):
    A = rng.standard_normal((2, 4, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        md.batched_matmul(A, rng.standard_normal((2, 7, 3), dtype=np.float32))  # inner dim
    with pytest.raises(ValueError):
        md.batched_matmul(A, rng.standard_normal((3, 8, 3), dtype=np.float32))  # batch
    with pytest.raises(ValueError):
        md.batched_matmul(rng.standard_normal((8,), dtype=np.float32), A)  # ndim
    with pytest.raises(TypeError):
        md.batched_matmul([[1.0]], [[2.0]])  # not ndarray


def test_attention_scores_matches_per_head_loop(rng):
    heads, seq, d = 8, 128, 32
    Q = rng.standard_normal((heads, seq, d), dtype=np.float32)
    K = rng.standard_normal((heads, seq, d), dtype=np.float32)
    out = md.attention_scores(Q, K)
    assert out.shape == (heads, seq, seq)
    for h in range(heads):
        np.testing.assert_allclose(out[h], Q[h] @ K[h].T, rtol=1e-4, atol=1e-4)


def test_attention_scores_errors(rng):
    Q = rng.standard_normal((4, 16, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        md.attention_scores(Q, rng.standard_normal((4, 16, 9), dtype=np.float32))
    with pytest.raises(ValueError):
        md.attention_scores(rng.standard_normal((16, 8), dtype=np.float32),
                            rng.standard_normal((16, 8), dtype=np.float32))


def test_attention_block_matches_reference(rng):
    heads, seq, d = 2, 32, 16
    Q = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    K = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    V = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    out = md.attention_block(Q, K, V)
    assert out.shape == (heads, seq, d)
    Q64, K64, V64 = (x.astype(np.float64) for x in (Q, K, V))
    sc = Q64 @ K64.transpose(0, 2, 1) / np.sqrt(d)
    sc = sc - sc.max(axis=-1, keepdims=True)
    e = np.exp(sc)
    ref = (e / e.sum(axis=-1, keepdims=True)) @ V64
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_attention_block_errors(rng):
    good = rng.standard_normal((2, 8, 4), dtype=np.float32)
    bad2d = rng.standard_normal((8, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        md.attention_block(good, good, bad2d)
    with pytest.raises(ValueError):
        md.attention_block(good, rng.standard_normal((2, 8, 5), dtype=np.float32), good)
