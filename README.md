<p align="center">
  <img src="docs/assets/matdaemon-platform.svg" alt="MatDaemon platform architecture" width="100%">
</p>

# MatDaemon

**Bounded matrix and numerical-compute worker for agents, RAG, simulations, benchmarks and the NEXUS ecosystem.**

MatDaemon packages dense numerical work behind stable SDK, CLI, HTTP, MCP and benchmark surfaces. It is intentionally small enough to embed in agent systems while still providing job contracts, backend selection, validation, timing metadata and execution receipts.

## Install

```bash
python -m pip install "git+https://github.com/ItsNotAILABS/MatDaemon.git"
```

From source:

```bash
git clone https://github.com/ItsNotAILABS/MatDaemon.git
cd MatDaemon
python -m pip install -e ".[dev,api]"
pytest -q
```

## First compute

```python
import numpy as np
import matdaemon as md

A = np.random.randn(1024, 1024).astype(np.float32)
B = np.random.randn(1024, 1024).astype(np.float32)
C = md.matmul(A, B, backend="auto")
```

## Product surfaces

| Surface | Entry point |
|---|---|
| Python SDK | `import matdaemon as md` |
| async daemon | `md.MatDaemon()` |
| CLI | `matdaemon ...` |
| HTTP API | `matdaemon serve` |
| HTTP tool API | `/v1/tools` |
| MCP | `matdaemon mcp` |
| GitHub benchmark action | `.github/actions/matdaemon-benchmark` |
| optional CUDA | `backend="cuda"` |

## HTTP

```bash
matdaemon serve --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/platform
curl http://127.0.0.1:8000/v1/tools
```

Submit an async job:

```bash
curl -X POST http://127.0.0.1:8000/v1/jobs/matmul \
  -H 'content-type: application/json' \
  -d '{"a":[[1,2],[3,4]],"b":[[5,6],[7,8]],"backend":"numpy"}'
```

## MCP

```bash
matdaemon mcp
```

Primary tools include platform/backend inspection, matrix validation, matrix multiplication, similarity top-k, use-case discovery and bounded benchmark operations.

Generic client config:

```json
{
  "mcpServers": {
    "matdaemon": {
      "command": "matdaemon",
      "args": ["mcp"]
    }
  }
}
```

## NEXUS federation

MatDaemon is the **compute plane** in NEXUS. The ecosystem adapter in `matdaemon/ecosystem.py` accepts bounded `nexus.task.v1` work and emits NEXUS-compatible receipts.

Supported federation behavior includes:

- explicit compute-action allowlist;
- task schema validation;
- required wall-time/artifact budgets;
- bounded matrix validation and compute;
- telemetry-friendly timing metadata;
- digest-backed `nexus.execution-receipt.v1`;
- no identity/policy ownership inside the compute worker.

The component declaration is [`ecosystem.surface.json`](ecosystem.surface.json).

Typical flow:

```text
POCKET/NEXUS task
   -> budget validation
   -> MatDaemon compute
   -> artifact
   -> execution receipt
   -> POCKET/Agent/Memory handoff
```

## AI use cases

```text
agent memory routing
local RAG similarity
embedding projection
attention score blocks
simulation transitions
physics algorithms
small specialist/MoE compute
benchmark workers
```

Examples:

```bash
python examples/agent_embedding_router.py
python examples/local_rag_similarity.py
```

```python
import matdaemon as md

# Attention score blocks: (heads, seq, d) -> (heads, seq, seq), one call
scores = md.attention_scores(Q, K)

# RAG over real neural embeddings (any encoder): top-k cosine ranking
hits = md.similarity_top_k(query_vectors, doc_vectors, k=10)
```

## Benchmarks

```bash
python benchmarks/benchmark_suite.py --quick
python benchmarks/benchmark_suite.py --profile ai --backends auto numpy tiled --output benchmarks/results-ai
python benchmarks/ai_workloads.py   # kernel-grade attention / FFN / MoE / RAG benchmarks
```

With `--output`, MatDaemon writes machine-readable JSON plus Markdown benchmark evidence.

The AI workloads (`matdaemon/bench.py` methodology) are a substitute for
kernel-level attention/FFN/MoE benchmarks: full ops (not just GEMMs),
warmup + min/median/p90 wall times, explicit `2*M*N*K` FLOP accounting,
bytes-moved -> GB/s, % of roofline vs calibrated machine peak, and float64
residuals. See `docs/BENCHMARKING.md` and `benchmarks/results/ai_workloads.md`.

## Docker

```bash
docker compose up --build
```

## Verify

```bash
python -m pip install -e ".[dev,api]"
pytest -q
python -m compileall -q matdaemon
matdaemon platform
```

## Repository map

```text
matdaemon/            SDK, daemon, API, MCP and ecosystem adapter
backends/             NumPy/tiled/CUDA compute backends
tests/                correctness and contract tests
benchmarks/           benchmark harness
examples/             agent/RAG examples
docs/                 platform, MCP, cloud, publishing and benchmark guides
ecosystem.surface.json
```

## Documentation

- [`docs/PLATFORM.md`](docs/PLATFORM.md)
- [`docs/MCP.md`](docs/MCP.md)
- [`docs/CLOUD.md`](docs/CLOUD.md)
- [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)
- [`docs/PUBLISHING.md`](docs/PUBLISHING.md)

## Ecosystem

- [NEXUS](https://github.com/ItsNotAILABS/nexus) — task/protocol federation
- [POCKET](https://github.com/ItsNotAILABS/pocket) — identity/policy/product host
- [POCKET Agent](https://github.com/ItsNotAILABS/pocket-agent) — long-running execution
- [CAPSULA](https://github.com/ItsNotAILABS/CAPSULA) — isolated runtime/build lane
- [Medina Memory](https://github.com/ItsNotAILABS/MedinaMemorySystems) — durable outcomes

## License

MIT.
