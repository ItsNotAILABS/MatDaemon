#!/usr/bin/env python3
"""Kernel-grade AI workload benchmarks for MatDaemon.

Substitutes for kernel-level attention/FFN/MoE benchmarks with the same
discipline: full ops (not just GEMMs), warmup + min/median/p90 wall times,
explicit FLOP accounting, bytes-moved -> GB/s, roofline % of machine peak,
and float64 residuals.

Writes:
    benchmarks/results/ai_workloads.json   (machine-readable + sha256)
    benchmarks/results/ai_workloads.md     (kernel-bench style table)

Usage:
    python benchmarks/ai_workloads.py [--quick]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matdaemon as md
from matdaemon import bench

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FP32 = 4  # bytes per element


def gemm_bytes(m: int, n: int, k: int) -> int:
    """Bytes moved by one GEMM: read A (m*k) + B (k*n), write C (m*n)."""
    return FP32 * (m * k + k * n + m * n)


def attention_block_workload(seq: int, heads: int = 16, d: int = 128,
                             repeats: int = 5, peak: dict | None = None,
                             rng: np.random.Generator | None = None) -> dict:
    """Full attention block: softmax(QK^T/sqrt(d))V, (heads, seq, d)."""
    rng = rng or np.random.default_rng(7)
    Q = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    K = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    V = (rng.standard_normal((heads, seq, d)) * 0.5).astype(np.float32)
    flops = 2 * heads * seq * seq * d + 4 * heads * seq * seq + 2 * heads * seq * seq * d
    # Batched GEMMs: Q,K,V each (heads*seq*d) elems; scores (heads*seq*seq).
    qkv_bytes = FP32 * heads * seq * d
    scores_bytes = FP32 * heads * seq * seq
    nbytes = (2 * qkv_bytes + scores_bytes      # QK^T: read Q,K write scores
              + 2 * scores_bytes                 # softmax read+write
              + scores_bytes + qkv_bytes + qkv_bytes)  # AV: read scores,V write out
    h, s, dd = 2, 32, 16
    Qr = (rng.standard_normal((h, s, dd)) * 0.5).astype(np.float32)
    Kr = (rng.standard_normal((h, s, dd)) * 0.5).astype(np.float32)
    Vr = (rng.standard_normal((h, s, dd)) * 0.5).astype(np.float32)

    def ref():
        Q64, K64, V64 = (x.astype(np.float64) for x in (Qr, Kr, Vr))
        sc = Q64 @ K64.transpose(0, 2, 1) / np.sqrt(dd)
        sc = sc - sc.max(axis=-1, keepdims=True)
        e = np.exp(sc)
        return (e / e.sum(axis=-1, keepdims=True)) @ V64

    return bench.run(
        f"attention_block_seq{seq}",
        lambda: md.attention_block(Q, K, V),
        flops, nbytes,
        residual_pair=(lambda: md.attention_block(Qr, Kr, Vr), ref),
        repeats=repeats, peak=peak,
    )


def qk_scores_workload(seq: int, heads: int = 32, d: int = 128,
                       repeats: int = 5, peak: dict | None = None,
                       rng: np.random.Generator | None = None) -> dict:
    """Attention score blocks only: QK^T per head."""
    rng = rng or np.random.default_rng(7)
    Q = rng.standard_normal((heads, seq, d), dtype=np.float32)
    K = rng.standard_normal((heads, seq, d), dtype=np.float32)
    flops = 2 * heads * seq * seq * d
    nbytes = FP32 * (2 * heads * seq * d + heads * seq * seq)  # read Q,K write scores
    return bench.run(
        f"qk_scores_seq{seq}",
        lambda: md.attention_scores(Q, K),
        flops, nbytes, repeats=repeats, peak=peak,
    )


def ffn_block_workload(tokens: int = 2048, d: int = 4096, dff: int = 16384,
                       repeats: int = 5, peak: dict | None = None,
                       rng: np.random.Generator | None = None) -> dict:
    """7B-class FFN: bias + ReLU between up/down projections."""
    rng = rng or np.random.default_rng(7)
    X = rng.standard_normal((tokens, d), dtype=np.float32)
    W1 = (rng.standard_normal((d, dff), dtype=np.float32) * 0.02).astype(np.float32)
    b1 = np.zeros(dff, dtype=np.float32)
    W2 = (rng.standard_normal((dff, d), dtype=np.float32) * 0.02).astype(np.float32)
    b2 = np.zeros(d, dtype=np.float32)

    def ffn():
        h = md.matmul(X, W1) + b1
        np.maximum(h, 0, out=h)
        return md.matmul(h, W2) + b2

    flops = 2 * tokens * d * dff + 2 * tokens * dff + 2 * tokens * dff * d + 2 * tokens * d
    nbytes = (gemm_bytes(tokens, dff, d) + gemm_bytes(tokens, d, dff)
              + 2 * FP32 * tokens * dff)  # activation read+write
    tr, dr, dfr = 16, 32, 64
    Xr = (rng.standard_normal((tr, dr), dtype=np.float32) * 0.5).astype(np.float32)
    W1r = (rng.standard_normal((dr, dfr), dtype=np.float32) * 0.2).astype(np.float32)
    W2r = (rng.standard_normal((dfr, dr), dtype=np.float32) * 0.2).astype(np.float32)

    def ref():
        X64, A64, B64 = (x.astype(np.float64) for x in (Xr, W1r, W2r))
        return np.maximum(X64 @ A64, 0) @ B64

    def ffn_small():
        h = Xr.astype(np.float32) @ W1r.astype(np.float32)
        return np.maximum(h, 0) @ W2r.astype(np.float32)

    return bench.run("ffn_block_7b", ffn, flops, nbytes,
                     residual_pair=(ffn_small, ref), repeats=repeats, peak=peak)


def moe_block_workload(tokens: int = 1024, d: int = 1024, dff: int = 2048,
                       experts: int = 8, repeats: int = 5,
                       peak: dict | None = None,
                       rng: np.random.Generator | None = None) -> dict:
    """MoE block: gating matmul, top-1 routing, per-expert FFN."""
    rng = rng or np.random.default_rng(7)
    X = rng.standard_normal((tokens, d), dtype=np.float32)
    Wg = (rng.standard_normal((d, experts), dtype=np.float32) * 0.1).astype(np.float32)
    W1 = [(rng.standard_normal((d, dff), dtype=np.float32) * 0.05).astype(np.float32)
          for _ in range(experts)]
    W2 = [(rng.standard_normal((dff, d), dtype=np.float32) * 0.05).astype(np.float32)
          for _ in range(experts)]

    def moe():
        gates = md.matmul(X, Wg)
        assign = np.argmax(gates, axis=1)
        out = np.zeros((tokens, d), dtype=np.float32)
        for e in range(experts):
            idx = np.where(assign == e)[0]
            if len(idx) == 0:
                continue
            Xe = X[idx]
            he = np.maximum(md.matmul(Xe, W1[e]), 0)
            out[idx] = md.matmul(he, W2[e])
        return out

    flops = 2 * tokens * d * experts + 4 * tokens * d * dff + tokens * dff
    # gating: read X,Wg write gates; experts: sum over experts of
    # read Xe,W1e write he + read he,W2e write out (sum Te = tokens).
    nbytes = (FP32 * (tokens * d + d * experts + tokens * experts)
              + FP32 * (2 * tokens * d + 2 * tokens * dff + 2 * experts * d * dff))
    return bench.run("moe_block_top1", moe, flops, nbytes, repeats=repeats, peak=peak)


def rag_workload(ndocs: int = 50000, dim: int = 768, k: int = 10,
                 repeats: int = 5, peak: dict | None = None,
                 rng: np.random.Generator | None = None) -> dict:
    """RAG top-k retrieval over precomputed embeddings."""
    rng = rng or np.random.default_rng(7)
    D = rng.standard_normal((ndocs, dim), dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    q = rng.standard_normal((dim,), dtype=np.float32)
    q /= np.linalg.norm(q)
    flops = 2 * ndocs * dim
    nbytes = gemm_bytes(1, ndocs, dim)
    out = {}
    res = bench.run(
        "rag_top10_50k",
        lambda: md.similarity_top_k(q.reshape(1, -1), D, k=k, normalize=False),
        flops, nbytes, repeats=repeats, peak=peak,
    )
    return res


def write_markdown(rows: list[dict], path: str) -> None:
    lines = [
        "# MatDaemon AI workload benchmarks",
        "",
        "| Workload | Median | GFLOPS | % of roofline | GB/s | Arith. intensity | Residual (rel) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        res = r.get("residual_relative", None)
        lines.append(
            f"| {r['workload']} | {r['times']['median']:.4f}s | {r['gflops_median']:.1f} "
            f"| {r.get('pct_of_roofline', 'n/a')} | {r['gbps_median']:.1f} "
            f"| {r['arith_intensity_flop_per_byte']:.1f} "
            f"| {res:.2e}" if res is not None else
            f"| {r['workload']} | {r['times']['median']:.4f}s | {r['gflops_median']:.1f} "
            f"| {r.get('pct_of_roofline', 'n/a')} | {r['gbps_median']:.1f} "
            f"| {r['arith_intensity_flop_per_byte']:.1f} | n/a |"
        )
    lines += ["", "Methodology: see `matdaemon/bench.py` (warmup, min/median/p90, "
              "2*M*N*K FLOP counting, bytes-moved accounting, roofline vs "
              "calibrated machine peak, float64 residuals)."]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller shapes, fewer repeats")
    args = ap.parse_args()
    repeats = 3 if args.quick else 5
    seqs = (512, 1024) if args.quick else (512, 1024, 2048)

    print("calibrating machine peak...", flush=True)
    peak = bench.calibrate()
    print(f"peak: {peak['peak_gflops']} GFLOPS, {peak['peak_gbps']} GB/s", flush=True)
    rng = np.random.default_rng(7)
    rows = []
    for seq in seqs:
        rows.append(attention_block_workload(seq, repeats=repeats, peak=peak, rng=rng))
        print(f"{rows[-1]['workload']:24s} {rows[-1]['times']['median']:.3f}s "
              f"{rows[-1]['gflops_median']:.1f} GFLOPS "
              f"({rows[-1]['pct_of_roofline']:.0f}% roofline)", flush=True)
    for seq in ((1024, 2048) if args.quick else (1024, 2048, 4096)):
        rows.append(qk_scores_workload(seq, repeats=repeats, peak=peak, rng=rng))
        print(f"{rows[-1]['workload']:24s} {rows[-1]['times']['median']:.3f}s "
              f"{rows[-1]['gflops_median']:.1f} GFLOPS", flush=True)
    for fn in (ffn_block_workload, moe_block_workload, rag_workload):
        rows.append(fn(repeats=repeats, peak=peak, rng=rng))
        print(f"{rows[-1]['workload']:24s} {rows[-1]['times']['median']:.3f}s "
              f"{rows[-1]['gflops_median']:.1f} GFLOPS", flush=True)

    payload = {
        "workloads": rows,
        "provenance": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "matdaemon": md.__version__,
            "methodology": "matdaemon/bench.py",
            "quick": args.quick,
        },
    }
    payload["provenance"]["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jp, mp = os.path.join(RESULTS_DIR, "ai_workloads.json"), os.path.join(RESULTS_DIR, "ai_workloads.md")
    with open(jp, "w") as f:
        json.dump(payload, f, indent=1)
    write_markdown(rows, mp)
    print(f"\nwrote {jp}\nwrote {mp}")


if __name__ == "__main__":
    main()
