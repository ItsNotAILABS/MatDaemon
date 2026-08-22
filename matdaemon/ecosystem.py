"""NEXUS ecosystem adapter for MatDaemon.

The adapter is deliberately small: it describes existing compute capabilities,
validates bounded task envelopes, and produces operational receipts. It does not
create a second execution engine.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping

TASK_SCHEMA = "nexus.task.v1"
RECEIPT_SCHEMA = "nexus.execution-receipt.v1"
CAPABILITY_SCHEMA = "nexus.capability.v1"
ALLOWED_ACTIONS = {
    "compute.matmul",
    "compute.similarity_top_k",
    "compute.validate_matrices",
    "compute.train_bounded",
    "compute.benchmark_smoke",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def capability_descriptor() -> dict[str, Any]:
    return {
        "schema": CAPABILITY_SCHEMA,
        "component": "matdaemon",
        "repository": "ItsNotAILABS/MatDaemon",
        "role": "bounded-matrix-compute-plane",
        "actions": sorted(ALLOWED_ACTIONS),
        "produces": [RECEIPT_SCHEMA, "nexus.telemetry.v1"],
        "consumes": [TASK_SCHEMA, "nexus.budget.v1", "nexus.policy-decision.v1"],
        "limits": {
            "arbitrary_shell": False,
            "network_required": False,
            "gpu_optional": True,
            "private_reasoning_export": False,
        },
        "proof": {"state": "source", "tests_required_for_promotion": True},
    }


def validate_task(task: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if task.get("schema") != TASK_SCHEMA:
        errors.append("invalid_schema")
    if task.get("action") not in ALLOWED_ACTIONS:
        errors.append("unsupported_action")
    if not task.get("request_id"):
        errors.append("missing_request_id")
    if not isinstance(task.get("payload"), Mapping):
        errors.append("payload_must_be_object")
    budget = task.get("budget") or {}
    limits = budget.get("limits") if isinstance(budget, Mapping) else None
    if not isinstance(limits, Mapping):
        errors.append("missing_budget_limits")
    else:
        if int(limits.get("wall_seconds", 0) or 0) <= 0:
            errors.append("wall_seconds_required")
        if int(limits.get("artifact_bytes", 0) or 0) <= 0:
            errors.append("artifact_bytes_required")
    return {"ok": not errors, "errors": errors}


def make_receipt(task: Mapping[str, Any], *, status: str, runtime_ms: int, metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if status not in {"accepted", "running", "succeeded", "failed", "denied", "cancelled", "budget_exhausted"}:
        raise ValueError("unsupported_status")
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "request_id": str(task.get("request_id") or ""),
        "component": "matdaemon",
        "action": task.get("action"),
        "status": status,
        "runtime_ms": max(0, int(runtime_ms)),
        "metrics": dict(metrics or {}),
        "started_at": task.get("issued_at") or _now(),
        "finished_at": _now(),
    }
    receipt["digest"] = _digest(receipt)
    return receipt
