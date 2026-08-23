"""Product platform manifest for MatDaemon surfaces.

The manifest is intentionally plain data so the SDK, API, CLI, MCP server,
docs, and launch surfaces can describe the same platform contract.
"""

from __future__ import annotations

from importlib import metadata
from typing import Any

from .use_cases import USE_CASES


def _package_version() -> str:
    try:
        return metadata.version("matdaemon")
    except metadata.PackageNotFoundError:
        return "0.3.2"


MCP_TOOLS = [
    "matdaemon_platform_manifest",
    "matdaemon_backend_status",
    "matdaemon_validate_matrices",
    "matdaemon_matmul",
    "matdaemon_similarity_top_k",
    "matdaemon_embed_text",
    "matdaemon_text_similarity_top_k",
    "matdaemon_train_classifier",
    "matdaemon_train_mixture",
    "matdaemon_use_cases",
    "matdaemon_physics_algorithms",
    "matdaemon_pairwise_distances",
    "matdaemon_ising_energy",
    "matdaemon_boltzmann_distribution",
    "matdaemon_generate_api_payload",
    "matdaemon_generate_github_action",
    "matdaemon_smoke_benchmark",
]

PLATFORM_SURFACES: list[dict[str, str]] = [
    {
        "id": "sdk",
        "title": "Python SDK",
        "entrypoint": "import matdaemon as md",
        "contract": "md.matmul(A, B, backend='auto')",
        "operator": "developer, agent runtime, notebook, worker",
        "value": "Embed matrix compute directly into AI and scientific Python code.",
    },
    {
        "id": "daemon",
        "title": "In-process daemon",
        "entrypoint": "MatDaemon()",
        "contract": "submit MatrixTask objects and collect MatrixResult outputs",
        "operator": "local worker, simulation loop, agent runtime",
        "value": "Queue matrix jobs without introducing an external service dependency.",
    },
    {
        "id": "cli",
        "title": "Command line interface",
        "entrypoint": "matdaemon",
        "contract": "matdaemon matmul | benchmark | serve | mcp | platform",
        "operator": "developer, CI runner, local automation",
        "value": "Run matrix jobs, smoke benchmarks, API service, MCP server, and manifest checks from a shell.",
    },
    {
        "id": "api",
        "title": "HTTP mini platform",
        "entrypoint": "matdaemon serve",
        "contract": "GET /health, GET /v1/platform, POST /v1/matmul, POST /v1/jobs/matmul",
        "operator": "service client, AI worker, remote job caller",
        "value": "Expose synchronous and async matrix jobs over a small FastAPI service.",
    },
    {
        "id": "cloud-tool-api",
        "title": "HTTP tool API",
        "entrypoint": "GET /v1/tools and POST /v1/tools/{tool_name}",
        "contract": ", ".join(MCP_TOOLS),
        "operator": "cloud platform, hosted agent, serverless workflow, external automation",
        "value": "Expose the same bounded AI tool suite over HTTP for platforms that cannot spawn a local MCP stdio process.",
    },
    {
        "id": "mcp",
        "title": "Self-contained MCP server",
        "entrypoint": "matdaemon mcp",
        "contract": ", ".join(MCP_TOOLS),
        "operator": "MCP-compatible AI client or coding platform",
        "value": "Let coding agents discover, validate, benchmark, train specialists, and invoke matrix/physics compute over stdio without broad machine access.",
    },
    {
        "id": "github-action",
        "title": "GitHub Action",
        "entrypoint": ".github/actions/matdaemon-benchmark",
        "contract": "profile, backends, repetitions, strict inputs produce JSON and Markdown artifacts",
        "operator": "maintainer, release workflow, benchmark runner",
        "value": "Run AI-shaped benchmark proof directly from GitHub Actions.",
    },
    {
        "id": "cuda-backend",
        "title": "Optional CUDA backend",
        "entrypoint": "backend='cuda'",
        "contract": "CuPy RawKernel GEMM path with CPU install kept lightweight",
        "operator": "GPU host, benchmark runner, high-throughput worker",
        "value": "Use the specialized CUDA backend when a compatible GPU runtime exists.",
    },
]

RUNTIME_STACK: list[dict[str, str]] = [
    {"layer": "client", "role": "SDK, CLI, HTTP, MCP, cloud tool API, or GitHub Action caller"},
    {"layer": "contracts", "role": "typed payloads, platform manifest, use-case/physics registries, benchmark profiles, MCP tool schemas"},
    {"layer": "orchestration", "role": "MatDaemon queue, API job lifecycle, CLI dispatch, MCP JSON-RPC tools, HTTP tool calls"},
    {"layer": "compute", "role": "auto, numpy, tiled CPU, or optional CUDA RawKernel backend"},
    {"layer": "intelligence", "role": "small classifier and mixture-of-experts training routed through MatDaemon matmul"},
    {"layer": "proof", "role": "unit tests, API lifecycle tests, MCP tool tests, physics/MoE tests, benchmark JSON, benchmark Markdown, CI artifacts"},
]

PROOF_GATES: list[dict[str, str]] = [
    {"gate": "correctness", "evidence": "matrix, physics and model outputs validated against deterministic expected results"},
    {"gate": "platform", "evidence": "health, platform manifest, use cases, sync jobs, async jobs, and HTTP tools covered by API tests"},
    {"gate": "agent surface", "evidence": "self-contained MCP server exposes bounded JSON-RPC tools without external MCP dependencies"},
    {"gate": "cloud surface", "evidence": "HTTP tool API exposes the MCP tool suite to hosted platforms without shell access"},
    {"gate": "benchmark", "evidence": "benchmark suite writes JSON and Markdown artifacts and supports strict failure mode"},
    {"gate": "packaging", "evidence": "pyproject metadata, optional extras, console script, Dockerfile, publish workflow, and GitHub Action surface"},
]


def get_platform_manifest() -> dict[str, Any]:
    """Return the public MatDaemon platform contract."""
    return {
        "name": "MatDaemon",
        "version": _package_version(),
        "status": "production-beta",
        "tagline": "AI-native matrix compute platform for agents, RAG, simulations, physics, and ML automation.",
        "surfaces": PLATFORM_SURFACES,
        "runtime_stack": RUNTIME_STACK,
        "use_cases": USE_CASES,
        "mcp_tools": MCP_TOOLS,
        "http_tool_api": {
            "list_tools": "GET /v1/tools",
            "call_tool": "POST /v1/tools/{tool_name}",
            "payload_shape": {"arguments": "object"},
        },
        "proof_gates": PROOF_GATES,
        "install": {
            "source": "git clone https://github.com/ItsNotAILABS/MatDaemon.git && cd MatDaemon && python -m pip install -e .",
            "api": "python -m pip install -e .[api]",
            "mcp": "python -m pip install -e .[mcp]",
            "dev": "python -m pip install -e .[dev,api]",
            "pypi_status": "PyPI publishing is pending; use source install until the first package release is uploaded.",
        },
        "operator_commands": {
            "serve_api": "matdaemon serve --host 0.0.0.0 --port 8000",
            "run_mcp": "matdaemon mcp",
            "show_manifest": "matdaemon platform",
            "quick_benchmark": "python benchmarks/benchmark_suite.py --quick",
            "ai_benchmark": "python benchmarks/benchmark_suite.py --profile ai --backends auto numpy tiled --output benchmarks/results-ai",
        },
    }
