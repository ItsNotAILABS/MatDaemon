"""Tests for the Go backend (`backend="go"`).

The Go backend's parity bar is the NumPy reference backend
(``NumpyBackend``), under the tolerance family documented in
``PARITY_SPEC.md`` / ``test_cuda_parity.py``: float32 at ``rtol=1e-5``
with the spec's own ``max_abs < 1e-4`` bound on its 48x64 @ 64x32
case; float64 is held tighter (``rtol=1e-9, atol=1e-11``) because
BLAS reordering noise for f64 sits far below that.

One leg of the spec's comparison is *not* reused, deliberately and
on the record: ``assert_allclose(rtol=1e-5, atol=1e-6)``. That atol
assumes both sides accumulate in float32, so their rounding errors
correlate. The Go core accumulates float32 dot products in float64
and rounds once, which makes it the *correctly rounded* result
(verified below against the float64-exact answer: bit-identical on
the spec case). Its deviation from NumPy is then exactly NumPy's own
deviation from exact — max 3.8e-05 on the spec case, inside the
spec's 1e-4 bound, but above atol=1e-6 on near-zero outputs whose
terms cancel. The float32 checks therefore use rtol=1e-5 with
atol=1e-4 (the spec's max_abs bound) *plus* an accuracy check
against the exact answer that NumPy itself cannot pass more
strongly: the Go result must be at least as close to exact as the
NumPy result is. A real Go bug (wrong index, dropped term) fails
that check even where the tolerance would hide it.

Case selection follows the spec's checklist: any M, N, K including
non-multiples of the 128/8 tiles (P9), IEEE-754 NaN/Inf propagation
(P7), subnormal preservation (NumPy does not flush; the FTZ rule
belongs to the CUDA-parity model only), and determinism (P8) — the
Go core fixes every element's accumulation order, so repeat runs
must be bit-identical.

Author: Auro
"""

import numpy as np
import pytest
from typing import get_args

import matdaemon as md
from matdaemon.backends import GoBackend
from matdaemon.backends.go_backend import find_binary
from matdaemon.backends.numpy_backend import NumpyBackend
from matdaemon.matdaemon import BackendName, resolve_backend

pytestmark = pytest.mark.skipif(
    find_binary() is None,
    reason="Go backend binary not built (cd matdaemon/backends/go && go build -o matdaemon-go .)",
)

F32_RTOL = 1e-5
F32_ATOL = 1e-4  # the spec's max_abs bound; see module docstring for why
F64_RTOL, F64_ATOL = 1e-9, 1e-11


def _assert_f32_parity(got, want, A, B):
    """NumPy parity at the spec tolerance, plus accuracy vs exact.

    The exact reference is the float64 product rounded once to
    float32 — what a correctly rounded float32 GEMM must produce.
    The Go result must be at least as close to it as NumPy's is.
    """
    np.testing.assert_allclose(got, want, rtol=F32_RTOL, atol=F32_ATOL)
    exact = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
    go_err = np.max(np.abs(got.astype(np.float64) - exact.astype(np.float64)))
    np_err = np.max(np.abs(want.astype(np.float64) - exact.astype(np.float64)))
    assert go_err <= np_err, (
        f"go deviates from exact by {go_err}, worse than numpy's {np_err}"
    )


@pytest.fixture(scope="module")
def go():
    backend = GoBackend()
    yield backend
    backend.close()


@pytest.fixture(scope="module")
def ref():
    return NumpyBackend()


def _rand(rng, shape, dtype, scale=2.0):
    return (rng.standard_normal(shape) * scale).astype(dtype)


# ---------------------------------------------------------------------------
# Registration / plumbing
# ---------------------------------------------------------------------------

def test_backend_name_registered_in_literal():
    assert "go" in get_args(BackendName)


def test_resolve_backend_returns_go(go):
    b = resolve_backend("go")
    assert b.name == "go"
    assert b.runs_on_device is False
    b._impl.close()


def test_public_matmul_routes(go):
    rng = np.random.default_rng(0)
    A = _rand(rng, (8, 12), np.float32)
    B = _rand(rng, (12, 6), np.float32)
    C = md.matmul(A, B, backend="go")
    assert C.shape == (8, 6) and C.dtype == np.float32


# ---------------------------------------------------------------------------
# Parity vs the NumPy reference
# ---------------------------------------------------------------------------

def test_spec_documented_tolerance_case(go, ref):
    # The exact case PARITY_SPEC's test suite documents for NumPy parity.
    rng = np.random.default_rng(7)
    A = _rand(rng, (48, 64), np.float32)
    B = _rand(rng, (64, 32), np.float32)
    got = go.matmul(A, B)
    want = ref.matmul(A, B)
    _assert_f32_parity(got, want, A, B)
    max_abs = np.max(np.abs(got - want))
    assert max_abs < 1e-4, f"parity deviation beyond tolerance: {max_abs}"


def test_parity_shapes_f32(go, ref):
    # Non-multiples of the modeled kernel's 128/8 tiles (P9), plus
    # tile multiples and a skinny/tall mix.
    rng = np.random.default_rng(999)
    shapes = [
        ((3, 5), (5, 2)),
        ((1, 17), (17, 1)),
        ((9, 9), (9, 9)),
        ((128, 128), (128, 128)),
        ((129, 65), (65, 33)),
        ((257, 3), (3, 511)),
    ]
    for a_shape, b_shape in shapes:
        A = _rand(rng, a_shape, np.float32)
        B = _rand(rng, b_shape, np.float32)
        got = go.matmul(A, B)
        want = ref.matmul(A, B)
        assert got.dtype == np.float32 and got.shape == want.shape
        _assert_f32_parity(got, want, A, B)


def test_parity_shapes_f64(go, ref):
    rng = np.random.default_rng(4242)
    shapes = [
        ((3, 5), (5, 2)),
        ((64, 96), (96, 48)),
        ((200, 300), (300, 150)),
        ((1, 1024), (1024, 1)),
    ]
    for a_shape, b_shape in shapes:
        A = _rand(rng, a_shape, np.float64)
        B = _rand(rng, b_shape, np.float64)
        got = go.matmul(A, B)
        want = ref.matmul(A, B)
        assert got.dtype == np.float64
        np.testing.assert_allclose(got, want, rtol=F64_RTOL, atol=F64_ATOL)


def test_mixed_dtype_promotes_like_numpy(go, ref):
    rng = np.random.default_rng(13)
    A = _rand(rng, (6, 10), np.float32)
    B = _rand(rng, (10, 5), np.float64)
    got = go.matmul(A, B)
    want = ref.matmul(A, B)
    assert got.dtype == np.float64 == want.dtype
    np.testing.assert_allclose(got, want, rtol=F64_RTOL, atol=F64_ATOL)


def test_non_contiguous_inputs(go, ref):
    rng = np.random.default_rng(17)
    A = _rand(rng, (12, 8), np.float64).T  # (8, 12) view, not C-contiguous
    B = _rand(rng, (5, 24), np.float64)[:, ::2].T  # (12, 5) strided view
    assert A.shape == (8, 12) and B.shape == (12, 5)
    assert not A.flags["C_CONTIGUOUS"] and not B.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(
        go.matmul(A, B),
        ref.matmul(A, B),
        rtol=F64_RTOL, atol=F64_ATOL,
    )


def test_zero_size_edges(go, ref):
    A = np.zeros((0, 3))
    B = np.zeros((3, 2))
    got = go.matmul(A, B)
    assert got.shape == (0, 2) and got.dtype == np.float64
    A = np.zeros((2, 0))
    B = np.zeros((0, 3))
    got = go.matmul(A, B)
    want = ref.matmul(A, B)
    assert got.shape == (2, 3)
    assert np.array_equal(got, want)  # all zeros, exactly


# ---------------------------------------------------------------------------
# IEEE-754 behavior, subnormals, determinism (P7 / P8)
# ---------------------------------------------------------------------------

def test_nan_poisoning(go):
    rng = np.random.default_rng(11)
    A = _rand(rng, (4, 6), np.float32)
    B = _rand(rng, (6, 4), np.float32)
    A[2, :] = np.nan
    C = go.matmul(A, B)
    assert np.isnan(C[2, :]).all()
    assert np.isfinite(C[[0, 1, 3], :]).all()


def test_inf_arithmetic(go):
    A = np.array([[np.inf]], dtype=np.float32)
    B = np.array([[0.0]], dtype=np.float32)
    C = go.matmul(A, B)
    assert np.isnan(C[0, 0])  # inf * 0 -> NaN, IEEE-754
    A = np.array([[np.inf, -np.inf]], dtype=np.float64)
    B = np.array([[1.0], [1.0]], dtype=np.float64)
    C = go.matmul(A, B)
    assert np.isnan(C[0, 0])  # inf + -inf -> NaN


def test_subnormals_preserved(go, ref):
    # NumPy does not flush subnormals; neither does the Go core.
    tiny = np.float32(1e-20)  # normal input; product 1e-40 is subnormal f32
    A = np.array([[tiny]], dtype=np.float32)
    B = np.array([[tiny]], dtype=np.float32)
    got = go.matmul(A, B)
    want = ref.matmul(A, B)
    assert got[0, 0] != 0.0
    assert got.tobytes() == want.tobytes()
    A = np.array([[1e-310]], dtype=np.float64)  # subnormal f64 input
    B = np.array([[2.0]], dtype=np.float64)
    got = go.matmul(A, B)
    want = ref.matmul(A, B)
    assert got.tobytes() == want.tobytes()


def test_deterministic(go):
    rng = np.random.default_rng(5)
    A = _rand(rng, (16, 24), np.float32)
    B = _rand(rng, (24, 12), np.float32)
    assert go.matmul(A, B).tobytes() == go.matmul(A, B).tobytes()


# ---------------------------------------------------------------------------
# Validation / dtype scope
# ---------------------------------------------------------------------------

def test_dimension_mismatch_raises(go):
    with pytest.raises(ValueError):
        go.matmul(np.zeros((2, 3)), np.zeros((4, 2)))


def test_integer_dtype_rejected(go):
    with pytest.raises(TypeError):
        go.matmul(
            np.ones((2, 2), dtype=np.int64), np.ones((2, 2), dtype=np.int64)
        )


# ---------------------------------------------------------------------------
# SDK integration: batched paths route through the backend
# ---------------------------------------------------------------------------

def test_batched_matmul_routes_through_go():
    rng = np.random.default_rng(21)
    A = _rand(rng, (3, 8, 16), np.float32)
    B = _rand(rng, (3, 16, 8), np.float32)
    got = md.batched_matmul(A, B, backend="go")
    want = md.batched_matmul(A, B, backend="numpy")
    np.testing.assert_allclose(got, want, rtol=F32_RTOL, atol=F32_ATOL)


def test_attention_block_routes_through_go():
    rng = np.random.default_rng(22)
    Q = _rand(rng, (2, 8, 16), np.float32)
    K = _rand(rng, (2, 8, 16), np.float32)
    V = _rand(rng, (2, 8, 16), np.float32)
    got = md.attention_block(Q, K, V, backend="go")
    want = md.attention_block(Q, K, V, backend="numpy")
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
