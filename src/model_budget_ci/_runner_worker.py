"""Private ONNX inference worker; invoked only as a standalone subprocess."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_BYTES_PER_MB = 1024 * 1024


def _peak_rss_mb() -> float:
    """Return this process's peak resident set size in MiB."""
    if sys.platform == "win32":
        import psutil

        return float(psutil.Process().memory_info().peak_wset / _BYTES_PER_MB)

    import resource

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(peak_rss / _BYTES_PER_MB)
    return float(peak_rss / 1024)


def _dummy_inputs(session: ort.InferenceSession, seed: int) -> dict[str, np.ndarray]:
    """Generate deterministic inputs from an ONNX session's input signature."""
    rng = np.random.default_rng(seed)
    input_data: dict[str, np.ndarray] = {}
    for input_meta in session.get_inputs():
        shape = [
            dimension if isinstance(dimension, int) and dimension > 0 else 1
            for dimension in input_meta.shape
        ]
        if input_meta.type.startswith("tensor(float"):
            dtype = np.float32
        elif input_meta.type.startswith("tensor(double"):
            dtype = np.float64
        elif input_meta.type.startswith("tensor(int"):
            dtype = np.int64
        else:
            dtype = np.float32
        input_data[input_meta.name] = rng.standard_normal(shape).astype(dtype)
    return input_data


def _run_worker(config: dict[str, Any]) -> dict[str, Any]:
    model_path = Path(config["model_path"])
    warmup_iterations = int(config["warmup_iterations"])
    benchmark_iterations = int(config["benchmark_iterations"])
    intra_op_num_threads = int(config["intra_op_num_threads"])
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be non-negative")
    if benchmark_iterations <= 0:
        raise ValueError("benchmark_iterations must be positive")
    if intra_op_num_threads <= 0:
        raise ValueError("intra_op_num_threads must be positive")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = intra_op_num_threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    try:
        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load ONNX model: {exc}") from exc

    active_providers = session.get_providers()
    if "CPUExecutionProvider" not in active_providers:
        raise RuntimeError(
            f"CPUExecutionProvider not active. Active providers: {active_providers}"
        )

    input_meta = session.get_inputs()
    if not input_meta:
        raise RuntimeError("Model has no inputs")

    input_path = config["input_path"]
    if input_path is None:
        input_data = _dummy_inputs(session, int(config["seed"]))
    else:
        with np.load(input_path, allow_pickle=False) as archive:
            input_data = {name: archive[name] for name in archive.files}

    expected_names = {item.name for item in input_meta}
    provided_names = set(input_data)
    if expected_names != provided_names:
        raise ValueError(
            f"Input names mismatch. Expected: {expected_names}, Got: {provided_names}"
        )

    for _ in range(warmup_iterations):
        session.run(None, input_data)

    latencies_ns: list[int] = []
    outputs: list[np.ndarray] | None = None
    for _ in range(benchmark_iterations):
        start_ns = time.perf_counter_ns()
        outputs = session.run(None, input_data)
        latencies_ns.append(time.perf_counter_ns() - start_ns)
    if outputs is None:
        raise RuntimeError("No outputs produced during benchmark")

    peak_rss_mb = _peak_rss_mb()
    with model_path.open("rb") as model_file:
        sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()

    np.savez(config["output_path"], *outputs)
    return {
        "latencies_ms": [latency_ns / 1_000_000 for latency_ns in latencies_ns],
        "file_size_mb": model_path.stat().st_size / _BYTES_PER_MB,
        "providers": active_providers,
        "peak_rss_mb": peak_rss_mb,
        "sha256": sha256,
        "os": platform.system(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "cpu_count": os.cpu_count() or 1,
        "intra_op_num_threads": intra_op_num_threads,
    }


def main() -> int:
    """Read one JSON configuration argument and emit one JSON result."""
    try:
        result = _run_worker(json.loads(sys.argv[1]))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
