"""Go backend: matmul computed by the compiled Go core.

Author: Auro

The compute lives in a stdlib-only Go binary (``backends/go/main.go``,
built to ``backends/go/matdaemon-go``) that runs as a persistent child
process speaking JSON lines over stdin/stdout; matrix payloads travel
as base64 of the raw little-endian buffer so values cross the boundary
bit-exactly. A subprocess (not a localhost service) because the SDK is
an in-process library: the child inherits the caller's lifecycle, needs
no port, and never outlives its parent.

Numerics: per output element the Go core accumulates MACs in strictly
ascending k order with one rounding per MAC (float64 via FMA; float32
widened exactly to float64, accumulated there, rounded once to
binary32 on store — the correctly rounded result). That is the parity
contract with the NumPy reference backend, machine-checked in
``tests/test_go_parity.py`` under PARITY_SPEC.md's documented
tolerance family (float32 rtol=1e-5 with the spec's max_abs < 1e-4
bound, plus an at-least-as-accurate-as-NumPy check against the exact
answer; float64 rtol=1e-9/atol=1e-11).

Scope: float32 and float64 inputs (mixed promotes to float64, matching
``np.result_type``). Other dtypes raise ``TypeError`` — casting them
silently would change ``np.matmul`` semantics.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from ..matdaemon import validate_matrices

_SUPPORTED = (np.dtype(np.float32), np.dtype(np.float64))
_BUILD_HINT = (
    "Build it with: cd matdaemon/backends/go && "
    "go build -o matdaemon-go .  (or set MATDAEMON_GO_BINARY)"
)


def default_binary_path() -> Path:
    """Where the compiled Go core is expected to live."""
    return Path(__file__).resolve().parent / "go" / "matdaemon-go"


def find_binary() -> Path | None:
    override = os.environ.get("MATDAEMON_GO_BINARY")
    if override:
        p = Path(override)
        return p if p.is_file() else None
    p = default_binary_path()
    return p if p.is_file() else None


class GoBackend:
    """MatDaemon backend whose matmul runs in the Go compute core."""

    name = "go"
    runs_on_device = False

    def __init__(self, binary: str | Path | None = None):
        self._binary = Path(binary) if binary is not None else None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._closed = False
        atexit.register(self._shutdown_child)

    # -- subprocess lifecycle -------------------------------------------------

    def _ensure_child(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        binary = self._binary or find_binary()
        if binary is None:
            raise RuntimeError(
                "Go backend binary not found. " + _BUILD_HINT
            )
        self._proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return self._proc

    def _shutdown_child(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(b'{"id":0,"op":"shutdown"}\n')
                proc.stdin.flush()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._shutdown_child()

    # -- the one operation ----------------------------------------------------

    def matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        validate_matrices(A, B)
        dtype = np.result_type(A.dtype, B.dtype)
        if dtype not in _SUPPORTED:
            raise TypeError(
                f"go backend supports float32/float64 inputs, got "
                f"{A.dtype} and {B.dtype} (result type {dtype})."
            )
        A = np.ascontiguousarray(A, dtype=dtype)
        B = np.ascontiguousarray(B, dtype=dtype)
        payload = self._roundtrip(A, B, dtype)
        out = np.frombuffer(base64.b64decode(payload), dtype=dtype)
        return out.reshape(A.shape[0], B.shape[1]).copy()

    def _roundtrip(self, A: np.ndarray, B: np.ndarray, dtype: np.dtype) -> str:
        request = {
            "op": "matmul",
            "dtype": dtype.name,
            "a_shape": list(A.shape),
            "b_shape": list(B.shape),
            "a_b64": base64.b64encode(A.tobytes()).decode("ascii"),
            "b_b64": base64.b64encode(B.tobytes()).decode("ascii"),
        }
        with self._lock:
            if self._closed:
                raise RuntimeError("GoBackend is closed.")
            last_error: Exception | None = None
            for _attempt in range(2):  # one respawn retry, then surface it
                try:
                    proc = self._ensure_child()
                    self._next_id += 1
                    request["id"] = self._next_id
                    proc.stdin.write((json.dumps(request) + "\n").encode("ascii"))
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError("Go backend process exited mid-request.")
                    resp = json.loads(line)
                    if resp.get("id") != self._next_id:
                        raise RuntimeError("Go backend protocol desync.")
                    if "error" in resp:
                        raise RuntimeError(f"Go backend error: {resp['error']}")
                    return resp["data_b64"]
                except (BrokenPipeError, RuntimeError) as exc:
                    last_error = exc
                    self._shutdown_child()
            raise RuntimeError(f"Go backend request failed: {last_error}")
