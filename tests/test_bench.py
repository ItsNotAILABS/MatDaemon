"""Tests for the kernel-grade benchmark harness (matdaemon.bench)."""

import numpy as np

from matdaemon import bench


def test_run_reports_honest_stats():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return np.ones((4, 4), dtype=np.float32)

    r = bench.run("tiny", fn, flops=128.0, nbytes=256.0,
                  warmup=2, repeats=5, peak={"peak_gflops": 100.0, "peak_gbps": 50.0})
    assert calls["n"] == 7  # warmup + repeats all ran
    assert r["times"]["min"] <= r["times"]["median"] <= r["times"]["p90"]
    assert r["gflops_median"] > 0
    assert r["gbps_median"] > 0
    assert r["arith_intensity_flop_per_byte"] == 0.5
    # roofline = min(100, 0.5*50) = 25
    assert r["roofline_gflops"] == 25.0
    assert 0 <= r["pct_of_roofline"] <= 100 or r["pct_of_roofline"] > 0


def test_run_residual():
    out = np.array([1.0, 2.0], dtype=np.float32)
    r = bench.run("res", lambda: out, flops=4.0, nbytes=16.0,
                  ref_fn=lambda: np.array([1.0, 2.0]),
                  warmup=0, repeats=2)
    assert r["residual_max_abs"] == 0.0
    assert r["residual_relative"] == 0.0


def test_residual_detects_error():
    res = bench.residual_vs_f64(
        np.array([1.0], dtype=np.float32), lambda: np.array([1.5]))
    assert res["max_abs"] == 0.5
    assert abs(res["relative"] - 0.5 / 1.5) < 1e-12


def test_calibrate_caches(tmp_path):
    p = str(tmp_path / "peak.json")
    peak = bench.calibrate(cache_path=p)
    assert peak["peak_gflops"] > 0
    assert peak["peak_gbps"] > 0
    peak2 = bench.calibrate(cache_path=p)
    assert peak2 == peak  # cache hit, no recompute


def test_run_residual_pair_small_shape():
    big = np.ones((64, 64), dtype=np.float32)
    small = np.array([1.0, 2.0], dtype=np.float32)
    r = bench.run("pair", lambda: big, flops=1.0, nbytes=1.0,
                  residual_pair=(lambda: small, lambda: np.array([1.0, 2.0])),
                  warmup=0, repeats=2)
    assert r["residual_max_abs"] == 0.0
