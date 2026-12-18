"""Tests for the ONNX runner."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from model_budget_ci.runner_onnx import BenchmarkResult, ModelRunnerError, run_onnx_benchmark


def create_tiny_onnx_model(output_path: Path) -> None:
    """Create a minimal valid ONNX model (identity/linear) for testing."""
    # Input
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 4, 4])
    # Weight for Conv
    weights = np.random.default_rng(42).standard_normal((3, 3, 3, 3), dtype=np.float32)
    W = helper.make_tensor("W", TensorProto.FLOAT, [3, 3, 3, 3], weights)
    # Output
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 2, 2])
    # Conv node
    conv = helper.make_node(
        "Conv",
        inputs=["X", "W"],
        outputs=["Y"],
        kernel_shape=[3, 3],
        pads=[0, 0, 0, 0],
        strides=[1, 1],
    )
    # Graph
    graph = helper.make_graph(
        nodes=[conv],
        name="test_graph",
        inputs=[X],
        outputs=[Y],
        initializer=[W],
    )
    # Model
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        producer_name="model-budget-ci-test",
    )
    onnx.save(model, str(output_path))


def test_valid_model_runs_cleanly(tmp_path: Path) -> None:
    """Test that a valid ONNX model runs and returns expected metrics."""
    model_path = tmp_path / "test_model.onnx"
    create_tiny_onnx_model(model_path)

    result = run_onnx_benchmark(
        model_path,
        warmup_iterations=2,
        benchmark_iterations=5,
        intra_op_num_threads=1,
    )

    # Check result structure
    assert isinstance(result, BenchmarkResult)
    assert result.p50_ms > 0, "p50_ms should be positive"
    assert result.p95_ms > 0, "p95_ms should be positive"
    assert result.p95_ms >= result.p50_ms, "p95 should be >= p50"
    assert result.file_size_mb > 0, "file_size_mb should be positive"
    assert "CPUExecutionProvider" in result.providers, "CPUExecutionProvider should be active"
    assert len(result.outputs) > 0, "Should have outputs"
    assert isinstance(result.outputs[0], np.ndarray), "Output should be numpy array"
    assert result.peak_rss_mb > 0
    assert re.fullmatch(r"[0-9a-f]{64}", result.sha256)
    with model_path.open("rb") as model_file:
        assert result.sha256 == hashlib.file_digest(model_file, "sha256").hexdigest()
    assert result.os == platform.system()
    assert result.python_version == platform.python_version()
    assert result.onnxruntime_version == ort.__version__
    assert result.cpu_count == (os.cpu_count() or 1)
    assert result.intra_op_num_threads == 1


def test_corrupt_model_raises_error(tmp_path: Path) -> None:
    """Test that a corrupt .onnx file raises ModelRunnerError."""
    model_path = tmp_path / "corrupt_model.onnx"
    model_path.write_bytes(b"not a valid onnx model")

    with pytest.raises(ModelRunnerError) as exc_info:
        run_onnx_benchmark(model_path, warmup_iterations=1, benchmark_iterations=1)

    assert "Failed to load ONNX model" in str(exc_info.value) or "corrupt" in str(exc_info.value).lower()


def test_missing_model_raises_error(tmp_path: Path) -> None:
    """Test that a missing .onnx file raises ModelRunnerError."""
    model_path = tmp_path / "nonexistent.onnx"

    with pytest.raises(ModelRunnerError) as exc_info:
        run_onnx_benchmark(model_path, warmup_iterations=1, benchmark_iterations=1)

    assert "not found" in str(exc_info.value).lower()


def test_unreadable_model_raises_error(tmp_path: Path) -> None:
    """Test that an unreadable path (directory) raises ModelRunnerError."""
    # On Windows, chmod doesn't make files unreadable reliably.
    # Instead, test with a directory path which should fail the is_file() check.
    model_path = tmp_path / "not_a_file"
    model_path.mkdir()

    with pytest.raises(ModelRunnerError) as exc_info:
        run_onnx_benchmark(model_path, warmup_iterations=1, benchmark_iterations=1)

    assert "not a file" in str(exc_info.value).lower()


def test_benchmark_result_to_dict() -> None:
    """Test BenchmarkResult.to_dict() produces JSON-serializable output."""
    dummy_output = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    result = BenchmarkResult(
        p50_ms=1.5,
        p95_ms=2.5,
        file_size_mb=0.5,
        providers=["CPUExecutionProvider"],
        outputs=[dummy_output],
        peak_rss_mb=128.0,
        sha256="a" * 64,
        os="Windows",
        python_version="3.12.0",
        onnxruntime_version="1.0.0",
        cpu_count=8,
        intra_op_num_threads=1,
    )
    d = result.to_dict()
    assert d["p50_ms"] == 1.5
    assert d["p95_ms"] == 2.5
    assert d["file_size_mb"] == 0.5
    assert d["providers"] == ["CPUExecutionProvider"]
    assert d["outputs"] == [[[1.0, 2.0], [3.0, 4.0]]]
    assert d["peak_rss_mb"] == 128.0
    assert d["sha256"] == "a" * 64
    assert d["os"] == "Windows"
    assert d["python_version"] == "3.12.0"
    assert d["onnxruntime_version"] == "1.0.0"
    assert d["cpu_count"] == 8
    assert d["intra_op_num_threads"] == 1
    json.dumps(d)


def test_custom_input_data(tmp_path: Path) -> None:
    """Test benchmark with custom input data."""
    model_path = tmp_path / "test_model.onnx"
    create_tiny_onnx_model(model_path)

    custom_input = {"X": np.ones((1, 3, 4, 4), dtype=np.float32) * 0.5}
    result = run_onnx_benchmark(
        model_path,
        warmup_iterations=1,
        benchmark_iterations=3,
        input_data=custom_input,
    )

    assert result.p50_ms > 0
    assert len(result.outputs) > 0


def test_invalid_input_names_raises_error(tmp_path: Path) -> None:
    """Test that mismatched input names raise ModelRunnerError."""
    model_path = tmp_path / "test_model.onnx"
    create_tiny_onnx_model(model_path)

    # Wrong input name
    bad_input = {"WRONG_NAME": np.ones((1, 3, 4, 4), dtype=np.float32)}

    with pytest.raises(ModelRunnerError) as exc_info:
        run_onnx_benchmark(model_path, input_data=bad_input, warmup_iterations=1, benchmark_iterations=1)

    assert "mismatch" in str(exc_info.value).lower()
