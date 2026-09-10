"""Public MatDaemon SDK API."""

from .matdaemon import (
    BackendName,
    CudaUnavailableError,
    MatDaemon,
    MatrixHelperDaemon,
    MatrixResult,
    MatrixTask,
    MemoryPolicy,
    VectorizedMatrixMultiplier,
    attention_block,
    attention_scores,
    batched_matmul,
    cuda_available,
    matmul,
    register_signal_handler,
    resolve_backend,
    validate_matrices,
)
from .moe import MixtureOfExperts, make_regional_tasks, train_softmax_router
from .physics import (
    PHYSICS_ALGORITHMS,
    get_physics_algorithm,
    pairwise_distances,
    pairwise_squared_distances,
)
from .platform import PLATFORM_SURFACES, get_platform_manifest
from . import bench
from .similarity import similarity_top_k
from .text import hashing_embed, text_similarity_top_k
from .train import train_classifier, train_logistic_regression, train_mlp

__version__ = "0.3.2"

__all__ = [
    "BackendName",
    "CudaUnavailableError",
    "MatDaemon",
    "MatrixHelperDaemon",
    "MatrixResult",
    "MatrixTask",
    "MemoryPolicy",
    "MixtureOfExperts",
    "PHYSICS_ALGORITHMS",
    "PLATFORM_SURFACES",
    "VectorizedMatrixMultiplier",
    "attention_block",
    "bench",
    "attention_scores",
    "batched_matmul",
    "cuda_available",
    "get_physics_algorithm",
    "get_platform_manifest",
    "hashing_embed",
    "make_regional_tasks",
    "matmul",
    "pairwise_distances",
    "pairwise_squared_distances",
    "register_signal_handler",
    "resolve_backend",
    "similarity_top_k",
    "text_similarity_top_k",
    "train_classifier",
    "train_logistic_regression",
    "train_mlp",
    "train_softmax_router",
    "validate_matrices",
]
