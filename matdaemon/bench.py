"""Kernel-grade benchmark harness for MatDaemon.

Methodology -- honest numbers for a bounded agent compute plane:

1. Name the GEMM after the transformer op it stands in for, then benchmark
   the *full op* (attention block, FFN with activation, MoE with routing),
   not just the multiply.
2. Warm up, then take wall-clock times with ``time.perf_counter`` and report
   min / median / p90 -- never a single sample.
3. FLOP accounting is explicit and documented: ``2*M*N*K`` per GEMM plus
   stated per-element estimates for softmax/activations (see ``FLOP_RULES``).
4. Bytes-moved accounting per op gives achieved memory bandwidth (GB/s) and
   arithmetic intensity (FLOP/byte).
5. ``calibrate()`` measures this machine's peak GEMM throughput and STREAM-
   style triad bandwidth once; every workload reports % of roofline, i.e.
   ``achieved / min(peak_compute, intensity * peak_bandwidth)``.
6. Every workload ships a NumPy float64 residual (max abs + relative) on a
   small shape, so a fast number that is wrong cannot hide.

This is the methodology that lets MatDaemon stand in for kernel-level
attention/FFN/MoE benchmarks: same discipline, bounded execution.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable

import numpy as np

from .matdaemon import matmul

FLOP_RULES = {
    "gemm": "2*M*N*K per multiply",
    "softmax": "4 flops/element (max-sub, exp, sum, div)",
    "relu": "1 flop/element",
    "bias_add": "1 flop/element",
    "gating_argmax": "not counted (index op, negligible)",
}

CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "results", "machine_peak.json")


def _summarize(times: list[float]) -> dict:
    s = sorted(times)
    n = len(s)
    p90 = s[min(n - 1, int(n * 0.9))]
    return {"n": n, "min": s[0], "median": s[n // 2], "p90": p90}


def calibrate(cache_path: str = CALIBRATION_PATH, seed: int = 0) -> dict:
    """Measure this machine's roofline: peak GEMM GFLOPS + triad GB/s.

    Results are cached to ``cache_path``; delete the file to re-measure.
    """
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    rng = np.random.default_rng(seed)

    # Peak compute: large square GEMM, best of 5 after warmup.
    n = 4096
    A = rng.standard_normal((n, n), dtype=np.float32)
    B = rng.standard_normal((n, n), dtype=np.float32)
    matmul(A, B)  # warmup (thread pool, page faults)
    best = min(
        (lambda t0=time.perf_counter(): (matmul(A, B), time.perf_counter() - t0)[1])()
        for _ in range(5)
    )
    peak_gflops = (2 * n**3 / 1e9) / best

    # Peak bandwidth: STREAM-style triad a = b + c, best of 5 after warmup.
    m = 32_000_000
    b = rng.standard_normal(m, dtype=np.float32)
    c = rng.standard_normal(m, dtype=np.float32)
    a = np.empty(m, dtype=np.float32)
    np.add(b, c, out=a)  # warmup
    best_bw = min(
        (lambda t0=time.perf_counter(): (np.add(b, c, out=a), time.perf_counter() - t0)[1])()
        for _ in range(5)
    )
    peak_gbps = (3 * m * 4 / 1e9) / best_bw

    peak = {
        "peak_gflops": round(peak_gflops, 1),
        "peak_gbps": round(peak_gbps, 1),
        "gemm_n": n,
        "triad_elements": m,
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(peak, f, indent=1)
    return peak


def residual_vs_f64(out_fp32: np.ndarray, ref_fn: Callable[[], np.ndarray]) -> dict:
    """Max-abs and relative residual of an fp32 result vs a float64 reference."""
    ref = np.asarray(ref_fn(), dtype=np.float64)
    out = np.asarray(out_fp32, dtype=np.float64)
    abs_err = float(np.max(np.abs(out - ref)))
    denom = float(np.max(np.abs(ref)))
    return {
        "max_abs": abs_err,
        "relative": abs_err / denom if denom else 0.0,
    }


def run(
    name: str,
    fn: Callable[[], np.ndarray],
    flops: float,
    nbytes: float,
    ref_fn: Callable[[], np.ndarray] | None = None,
    residual_pair: tuple[Callable[[], np.ndarray], Callable[[], np.ndarray]] | None = None,
    warmup: int = 2,
    repeats: int = 7,
    peak: dict | None = None,
) -> dict:
    """Benchmark ``fn`` with kernel-bench discipline.

    Args:
        name: workload name, e.g. ``attention_block_seq1024``.
        fn: zero-arg callable returning the op output (timed region only).
        flops: FLOP count per call (see ``FLOP_RULES``).
        nbytes: bytes moved per call (reads + writes, fp32 = 4 bytes/elem).
        ref_fn: zero-arg callable returning the float64 reference output for
            the residual check (must match ``fn``'s output shape).
        residual_pair: optional ``(fp32_fn, f64_fn)`` pair for the residual
            check when the reference is computed on a smaller shape than the
            timed workload.
        warmup: untimed warmup calls. repeats: timed calls.
        peak: ``calibrate()`` output for roofline % computation.

    Returns a dict with timing stats, GFLOPS, GB/s, arithmetic intensity,
    % of roofline, and the residual.
    """
    for _ in range(warmup):
        fn()
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    stats = _summarize(times)
    med = stats["median"]
    gflops = flops / 1e9 / med
    gbps = nbytes / 1e9 / med
    intensity = flops / nbytes if nbytes else 0.0
    result = {
        "workload": name,
        "flops": flops,
        "bytes": nbytes,
        "times": {k: round(v, 6) for k, v in stats.items() if k != "n"},
        "repeats": stats["n"],
        "gflops_median": round(gflops, 1),
        "gbps_median": round(gbps, 1),
        "arith_intensity_flop_per_byte": round(intensity, 2),
        "flop_rules": FLOP_RULES,
    }
    if peak:
        roofline = min(peak["peak_gflops"], intensity * peak["peak_gbps"])
        result["roofline_gflops"] = round(roofline, 1)
        result["pct_of_roofline"] = round(100 * gflops / roofline, 1) if roofline else 0.0
        result["machine_peak"] = peak
    if residual_pair is not None:
        fp32_fn, f64_fn = residual_pair
        res = residual_vs_f64(fp32_fn(), f64_fn)
    elif ref_fn is not None:
        res = residual_vs_f64(out, ref_fn)
    if residual_pair is not None or ref_fn is not None:
        result["residual_max_abs"] = res["max_abs"]
        result["residual_relative"] = res["relative"]
    return result
