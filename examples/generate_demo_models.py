#!/usr/bin/env python3
"""Generate deterministic ONNX models that demonstrate passing and failing gates."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _make_model(weights: np.ndarray, *, include_padding: bool = False) -> onnx.ModelProto:
    """Build a small matrix-multiplication model with optional bulky weights."""
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16])
    initializers = [numpy_helper.from_array(weights, name="weights")]
    if include_padding:
        padding = np.full(262_144, 0.125, dtype=np.float32)
        initializers.append(numpy_helper.from_array(padding, name="padding"))

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weights"], ["output"])],
        "demo_matmul",
        [input_info],
        [output_info],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        producer_name="model-budget-ci-demo",
    )
    # Keep the model compatible with a broad range of ONNX Runtime releases.
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    return model


def generate_demo_models(out_dir: str | Path) -> dict[str, Path]:
    """Write the baseline, passing candidate, and failing candidate models."""
    output_directory = Path(out_dir).resolve()
    cwd_root = Path.cwd().resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if not (
        output_directory.is_relative_to(cwd_root)
        or output_directory.is_relative_to(temp_root)
    ):
        raise ValueError(
            "Output directory must reside within the working or temp directory: "
            f"{output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    baseline_weights = rng.normal(0.0, 0.25, size=(32, 16)).astype(np.float32)
    passing_weights = baseline_weights + np.float32(0.00001)
    failing_weights = baseline_weights * np.float32(-4.0)

    models = {
        "baseline": _make_model(baseline_weights),
        "candidate_pass": _make_model(passing_weights),
        "candidate_fail": _make_model(failing_weights, include_padding=True),
    }
    paths: dict[str, Path] = {}
    for name, model in models.items():
        path = output_directory / f"{name}.onnx"
        onnx.save_model(model, path)
        paths[name] = path
    return paths


def main() -> int:
    """Parse the output directory and generate all three demo models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("demo-models"),
        help="Directory for generated ONNX files (default: demo-models).",
    )
    args = parser.parse_args()

    for name, path in generate_demo_models(args.out_dir).items():
        print(f"Generated {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
