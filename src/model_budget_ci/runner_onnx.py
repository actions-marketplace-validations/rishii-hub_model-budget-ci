"""ONNX CPU benchmark runner."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


class ModelRunnerError(Exception):
    """Raised when a model file is missing, unreadable, or corrupt."""

    pass


@dataclass(frozen=True)
class BenchmarkResult:
    """Result of an ONNX model benchmark run."""

    p50_ms: float
    p95_ms: float
    file_size_mb: float
    providers: list[str]
    outputs: list[np.ndarray]

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "file_size_mb": self.file_size_mb,
            "providers": self.providers,
            "outputs": [arr.tolist() for arr in self.outputs],
        }


def run_onnx_benchmark(
    model_path: str | Path,
    *,
    warmup_iterations: int = 10,
    benchmark_iterations: int = 100,
    intra_op_num_threads: int = 1,
    input_data: dict[str, np.ndarray] | None = None,
    seed: int = 42,
) -> BenchmarkResult:
    """
    Run an ONNX model benchmark on CPU.

    Args:
        model_path: Path to the .onnx model file.
        warmup_iterations: Number of warmup inference runs (not timed).
        benchmark_iterations: Number of timed inference runs.
        intra_op_num_threads: Number of threads for intra-op parallelism.
        input_data: Optional dict mapping input names to numpy arrays.
            If not provided, deterministic dummy inputs are generated from the model signature.
        seed: Random seed for deterministic dummy input generation.

    Returns:
        BenchmarkResult with p50_ms, p95_ms, file_size_mb, providers, and raw outputs.

    Raises:
        ModelRunnerError: If the model file is missing, unreadable, or corrupt.
    """
    model_path = Path(model_path)

    # Check file exists and is readable
    if not model_path.exists():
        raise ModelRunnerError(f"Model file not found: {model_path}")
    if not model_path.is_file():
        raise ModelRunnerError(f"Path is not a file: {model_path}")
    if not os.access(model_path, os.R_OK):
        raise ModelRunnerError(f"Model file is not readable: {model_path}")

    # Get file size in MB
    file_size_mb = model_path.stat().st_size / (1024 * 1024)

    # Configure session options
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = intra_op_num_threads
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Force CPUExecutionProvider only
    providers = ["CPUExecutionProvider"]

    try:
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )
    except Exception as e:
        raise ModelRunnerError(f"Failed to load ONNX model: {e}") from e

    # Verify CPUExecutionProvider is active
    active_providers = session.get_providers()
    if "CPUExecutionProvider" not in active_providers:
        raise ModelRunnerError(
            f"CPUExecutionProvider not active. Active providers: {active_providers}"
        )

    # Get input metadata
    input_meta = session.get_inputs()
    if not input_meta:
        raise ModelRunnerError("Model has no inputs")

    # Prepare input data
    if input_data is None:
        rng = np.random.default_rng(seed)
        input_data = {}
        for inp in input_meta:
            # Generate deterministic dummy input based on shape and type
            shape = [
                dim if isinstance(dim, int) and dim > 0 else 1
                for dim in inp.shape
            ]
            # Use appropriate dtype
            if inp.type.startswith("tensor(float"):
                dtype = np.float32
            elif inp.type.startswith("tensor(double"):
                dtype = np.float64
            elif inp.type.startswith("tensor(int"):
                dtype = np.int64
            else:
                dtype = np.float32
            input_data[inp.name] = rng.standard_normal(shape).astype(dtype)

    # Validate input_data matches expected inputs
    expected_names = {inp.name for inp in input_meta}
    provided_names = set(input_data.keys())
    if expected_names != provided_names:
        raise ModelRunnerError(
            f"Input names mismatch. Expected: {expected_names}, Got: {provided_names}"
        )

    # Warmup runs
    for _ in range(warmup_iterations):
        session.run(None, input_data)

    # Timed benchmark runs
    latencies_ns: list[int] = []
    outputs: list[np.ndarray] | None = None

    for _ in range(benchmark_iterations):
        start_ns = time.perf_counter_ns()
        outputs = session.run(None, input_data)
        end_ns = time.perf_counter_ns()
        latencies_ns.append(end_ns - start_ns)

    if outputs is None:
        raise ModelRunnerError("No outputs produced during benchmark")

    # Compute percentiles
    latencies_ms = np.array(latencies_ns, dtype=np.float64) / 1_000_000.0
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))

    return BenchmarkResult(
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        file_size_mb=file_size_mb,
        providers=active_providers,
        outputs=outputs,
    )
