#!/usr/bin/env python3
"""AI-model workload benchmark for MatDaemon.

Measures the matmul shapes that dominate transformer inference and RAG:

- attention score blocks (QK^T) at several sequence lengths, per-head loop vs
  the fused ``attention_scores`` path
- a 7B-class FFN block (d_model=4096 -> d_ff=16384 -> d_model)
- RAG top-10 retrieval over 50k x 768 embeddings via ``similarity_top_k``
- MoE router gating

Writes machine-readable JSON to ``benchmarks/results/ai_workloads.json``.

Usage:
    python benchmarks/ai_workloads.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matdaemon as md

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results", "ai_workloads.json")

rng = np.random.default_rng(7)
rows = []


def timed(fn, repeats=1):
    best = float("inf")
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def record(name, desc, flops, seconds, extra=None):
    row = {
        "workload": name,
        "description": desc,
        "flops": flops,
        "seconds": round(seconds, 4),
        "gflops": round(flops / 1e9 / seconds, 1),
    }
    if extra:
        row.update(extra)
    rows.append(row)
    print(f"{name:28s} {seconds:8.3f}s  {row['gflops']:7.1f} GFLOPS", flush=True)


def main() -> None:
    # 1. Attention QK^T: per-head loop vs fused attention_scores
    for seq in (1024, 2048, 4096):
        heads, d = 32, 128
        Q = rng.standard_normal((heads, seq, d), dtype=np.float32)
        K = rng.standard_normal((heads, seq, d), dtype=np.float32)
        s_loop, _ = timed(lambda: [md.matmul(Q[h], K[h].T) for h in range(heads)])
        s_fused, out = timed(lambda: md.attention_scores(Q, K))
        assert out.shape == (heads, seq, seq)
        record(
            f"attention_qk_seq{seq}",
            f"QK^T, {heads} heads x d={d}",
            2 * heads * seq * seq * d,
            s_fused,
            extra={"per_head_loop_seconds": round(s_loop, 4),
                   "speedup_vs_loop": round(s_loop / s_fused, 2)},
        )

    # 2. FFN block (7B-class)
    tokens, dm, dff = 2048, 4096, 16384
    X = rng.standard_normal((tokens, dm), dtype=np.float32)
    W1 = rng.standard_normal((dm, dff), dtype=np.float32)
    W2 = rng.standard_normal((dff, dm), dtype=np.float32)

    def ffn():
        h = md.matmul(X, W1)
        return md.matmul(np.maximum(h, 0), W2)

    s, out = timed(ffn)
    assert out.shape == (tokens, dm)
    record("ffn_7b_block", "FFN 2048 tok, 4096->16384->4096", 2 * (2 * tokens * dm * dff), s)

    # 3. RAG retrieval via the SDK vector path
    ndocs, dim = 50000, 768
    D = rng.standard_normal((ndocs, dim), dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    q = rng.standard_normal((dim,), dtype=np.float32)
    q /= np.linalg.norm(q)
    s, res = timed(lambda: md.similarity_top_k(q.reshape(1, -1), D, k=10, normalize=False),
                   repeats=5)
    assert res["top_k"][0] and len(res["top_k"][0]) == 10
    record("rag_top10_50k", "top-10 over 50k x 768 (min of 5)", 2 * ndocs * dim, s,
           extra={"duration_seconds_reported": res["duration_seconds"]})

    # 4. MoE gating
    tokens, dm, experts = 4096, 4096, 8
    Xg = rng.standard_normal((tokens, dm), dtype=np.float32)
    Wg = rng.standard_normal((dm, experts), dtype=np.float32)
    s, gates = timed(lambda: md.matmul(Xg, Wg))
    assert gates.shape == (tokens, experts)
    record("moe_gating", "4096 tok x 4096 -> 8 experts", 2 * tokens * dm * experts, s)

    payload = {
        "workloads": rows,
        "provenance": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "matdaemon": md.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
    }
    payload["provenance"]["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
