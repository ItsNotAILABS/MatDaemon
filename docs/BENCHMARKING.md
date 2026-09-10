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
python benchmarks/ai_workloads.py
```

Measures transformer/RAG shapes end to end and writes
`benchmarks/results/ai_workloads.json` (with a sha256 provenance stamp):

| Workload | Time (CPU, fp32) |
|---|---|
| Attention QK^T, 32 heads, seq 1024/2048/4096 | 0.42s / 0.42s / 2.55s |
| FFN block, 2048 tokens, 4096->16384->4096 | 4.99s |
| RAG top-10 over 50k x 768 (`similarity_top_k`) | 0.004s |
| MoE gating, 4096 tokens -> 8 experts | 0.016s |

New in this area: `md.batched_matmul` (`(..., m, k) @ (..., k, n)` in one
call), `md.attention_scores(Q, K)` for multi-head score blocks, and the
SDK-level `md.similarity_top_k` that accepts precomputed (e.g. neural)
embeddings -- the MCP `matdaemon_similarity_top_k` tool now delegates to it,
so there is a single top-k implementation.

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
