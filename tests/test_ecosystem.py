from matdaemon.ecosystem import capability_descriptor, make_receipt, validate_task


def _task(action="compute.matmul"):
    return {
        "schema": "nexus.task.v1",
        "request_id": "req-1",
        "action": action,
        "payload": {"a": [[1]], "b": [[2]]},
        "issued_at": "2026-08-22T00:00:00Z",
        "budget": {"schema": "nexus.budget.v1", "limits": {"wall_seconds": 30, "artifact_bytes": 100000}},
    }


def test_capability_descriptor_is_bounded():
    c = capability_descriptor()
    assert c["schema"] == "nexus.capability.v1"
    assert c["component"] == "matdaemon"
    assert c["limits"]["arbitrary_shell"] is False


def test_valid_task_requires_budget():
    assert validate_task(_task())["ok"] is True
    t = _task()
    t.pop("budget")
    result = validate_task(t)
    assert result["ok"] is False
    assert "missing_budget_limits" in result["errors"]


def test_unsupported_action_is_denied():
    result = validate_task(_task("compute.shell"))
    assert result["ok"] is False
    assert "unsupported_action" in result["errors"]


def test_receipt_is_digest_backed():
    receipt = make_receipt(_task(), status="succeeded", runtime_ms=4, metrics={"backend": "numpy"})
    assert receipt["schema"] == "nexus.execution-receipt.v1"
    assert receipt["request_id"] == "req-1"
    assert receipt["digest"].startswith("sha256:")
