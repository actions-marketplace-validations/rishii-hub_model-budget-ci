"""Isolated ONNX CPU benchmark runner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from model_budget_ci.metrics import compute_latency_stats


class ModelRunnerError(Exception):
    """Raised when a model file is missing, unreadable, or cannot be benchmarked."""


@dataclass(frozen=True)
class BenchmarkResult:
    """Result and environment metadata for an isolated ONNX benchmark run."""

    p50_ms: float
    p95_ms: float
    file_size_mb: float
    providers: list[str]
    outputs: list[np.ndarray]
    peak_rss_mb: float
    sha256: str
    os: str
    python_version: str
    onnxruntime_version: str
    cpu_count: int
    intra_op_num_threads: int
    iqr_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "iqr_ms": self.iqr_ms,
            "file_size_mb": self.file_size_mb,
            "providers": self.providers,
            "outputs": [array.tolist() for array in self.outputs],
            "peak_rss_mb": self.peak_rss_mb,
            "sha256": self.sha256,
            "os": self.os,
            "python_version": self.python_version,
            "onnxruntime_version": self.onnxruntime_version,
            "cpu_count": self.cpu_count,
            "intra_op_num_threads": self.intra_op_num_threads,
        }


def _sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a model file."""
    with path.open("rb") as model_file:
        return hashlib.file_digest(model_file, "sha256").hexdigest()


def run_onnx_benchmark(
    model_path: str | Path,
    *,
    warmup_iterations: int = 10,
    benchmark_iterations: int = 100,
    intra_op_num_threads: int = 1,
    input_data: dict[str, np.ndarray] | None = None,
    seed: int = 42,
    timeout_seconds: float = 300.0,
) -> BenchmarkResult:
    """Benchmark an ONNX model on CPU in a fresh child process.

    Args:
        model_path: Path to the .onnx model file.
        warmup_iterations: Number of warmup inference runs (not timed).
        benchmark_iterations: Number of timed inference runs.
        intra_op_num_threads: Number of threads for intra-op parallelism.
        input_data: Optional input arrays keyed by the model's input names.
        seed: Random seed for deterministic dummy input generation.
        timeout_seconds: Maximum time to wait for the worker process (default 300s).

    Raises:
        ModelRunnerError: If validation, inference, or the worker process fails.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelRunnerError(f"Model file not found: {model_path}")
    if not model_path.is_file():
        raise ModelRunnerError(f"Path is not a file: {model_path}")
    if not os.access(model_path, os.R_OK):
        raise ModelRunnerError(f"Model file is not readable: {model_path}")

    with tempfile.TemporaryDirectory(prefix="model-budget-ci-") as temporary_directory:
        temporary_path = Path(temporary_directory)
        input_path = temporary_path / "inputs.npz"
        output_path = temporary_path / "outputs.npz"
        if input_data is not None:
            np.savez(input_path, **input_data)

        config = {
            "model_path": str(model_path.resolve()),
            "input_path": str(input_path) if input_data is not None else None,
            "output_path": str(output_path),
            "warmup_iterations": warmup_iterations,
            "benchmark_iterations": benchmark_iterations,
            "intra_op_num_threads": intra_op_num_threads,
            "seed": seed,
        }
        worker_path = Path(__file__).with_name("_runner_worker.py")
        try:
            completed = subprocess.run(
                [sys.executable, str(worker_path), json.dumps(config)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelRunnerError(
                f"Benchmark worker timed out after {timeout_seconds:g}s"
            ) from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise ModelRunnerError(
                f"Benchmark worker failed: {detail or 'unknown worker error'}"
            )

        try:
            worker_result = json.loads(completed.stdout)
            with np.load(output_path, allow_pickle=False) as archive:
                outputs = [archive[f"arr_{index}"] for index in range(len(archive.files))]
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ModelRunnerError(f"Invalid benchmark worker result: {exc}") from exc

    latency_stats = compute_latency_stats(worker_result["latencies_ms"])
    return BenchmarkResult(
        p50_ms=latency_stats["p50_ms"],
        p95_ms=latency_stats["p95_ms"],
        iqr_ms=latency_stats["iqr_ms"],
        file_size_mb=worker_result["file_size_mb"],
        providers=worker_result["providers"],
        outputs=outputs,
        peak_rss_mb=worker_result["peak_rss_mb"],
        sha256=_sha256_file(model_path),
        os=worker_result["os"],
        python_version=worker_result["python_version"],
        onnxruntime_version=worker_result["onnxruntime_version"],
        cpu_count=worker_result["cpu_count"],
        intra_op_num_threads=worker_result["intra_op_num_threads"],
    )
