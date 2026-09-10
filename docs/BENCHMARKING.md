# Benchmarking MatDaemon

MatDaemon includes benchmark tooling for CPU, tiled CPU, auto backend selection, and CUDA hosts.

## Quick Smoke

```bash
python benchmarks/benchmark_suite.py --quick
```

## Launch Profile

```bash
python benchmarks/benchmark_suite.py --profile launch --backends numpy tiled --output benchmarks/results
```

## AI Profile

```bash
python benchmarks/benchmark_suite.py --profile ai --backends auto numpy tiled --output benchmarks/results-ai
```

The AI profile covers embedding projection, attention-style blocks, RAG similarity, and agent memory scan shapes.

## AI Workloads

```bash
python benchmarks/ai_workloads.py [--quick]
```

Kernel-grade AI benchmarks: full transformer ops (attention block, FFN with
activation, top-1 MoE with routing), QK^T score blocks, and RAG retrieval.
Writes `benchmarks/results/ai_workloads.json` (with a sha256 provenance
stamp) and `benchmarks/results/ai_workloads.md` (results table).

### Methodology (`matdaemon/bench.py`)

The discipline that lets these numbers substitute for kernel-level
attention/FFN/MoE benchmarks:

1. **Full ops, not just GEMMs.** Attention is `softmax(QK^T/sqrt(d))V`
   end to end (`md.attention_block`); FFN includes bias + ReLU; MoE
   includes gating matmul, argmax routing, and per-expert FFNs.
2. **Honest timing.** Warmup, then `time.perf_counter` wall times --
   min / median / p90 reported, never a single sample.
3. **Explicit FLOP accounting.** `2*M*N*K` per GEMM; softmax 4 flops/elem
   (max-sub, exp, sum, div); ReLU and bias-add 1 flop/elem. Documented in
   `bench.FLOP_RULES`.
4. **Bytes-moved accounting.** Every tensor read/write counted -> achieved
   GB/s and arithmetic intensity (FLOP/byte) per workload.
5. **Roofline.** `bench.calibrate()` measures this machine's peak GEMM
   GFLOPS and STREAM-triad GB/s once (cached in
   `benchmarks/results/machine_peak.json`); each workload reports % of
   roofline = achieved / min(peak_compute, intensity * peak_bandwidth).
6. **Float64 residuals.** Every workload ships a NumPy float64 residual
   (max abs + relative) on a small shape -- a fast wrong number can't hide.

New in this area: `md.batched_matmul` (`(..., m, k) @ (..., k, n)` in one
call), `md.attention_scores(Q, K)` for multi-head score blocks,
`md.attention_block(Q, K, V)` for the full attention op, the SDK-level
`md.similarity_top_k` that accepts precomputed (e.g. neural) embeddings,
and the `matdaemon.bench` harness itself -- the MCP
`matdaemon_similarity_top_k` tool delegates to the SDK, so there is a
single top-k implementation.

## CUDA Profile

```bash
python -m pip install -e .[cuda]
python benchmarks/benchmark_suite.py --profile launch --backends numpy cuda --output benchmarks/results-cuda
```

## Custom Shapes

```bash
python benchmarks/benchmark_suite.py \
  --shape rag-large:4096x768x50000 \
  --shape attention-wide:2048x4096x2048 \
  --backends numpy tiled
```

## Outputs

When `--output` is passed, the suite writes:

- `benchmark-results.json`
- `benchmark-results.md`

Use the Markdown output for release notes, README snippets, launch posts, and benchmark issues.
