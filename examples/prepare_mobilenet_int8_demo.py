#!/usr/bin/env python3
"""Download MobileNetV2 (FP32) and generate a statically quantized INT8 QDQ candidate."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

_MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx"
)
_MODEL_SHA256 = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _make_normalized_image_batch(rng: np.random.Generator) -> np.ndarray:
    """Create a synthetic ImageNet-normalized NCHW float32 tensor (1, 3, 224, 224)."""
    pixels = rng.uniform(0.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    return (pixels - _IMAGENET_MEAN) / _IMAGENET_STD


class _SyntheticImageCalibrationReader(CalibrationDataReader):
    """Deterministic calibration reader for ONNX Runtime static quantization."""

    def __init__(self, input_name: str, num_samples: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self._samples = [
            {input_name: _make_normalized_image_batch(rng)} for _ in range(num_samples)
        ]
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def rewind(self) -> None:
        self._index = 0


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _download_verified_model(destination: Path) -> None:
    if destination.is_file() and _sha256_file(destination) == _MODEL_SHA256:
        return
    if not _MODEL_URL.startswith("https://"):
        raise ValueError("Model download URL must use HTTPS")

    request = urllib.request.Request(
        _MODEL_URL,
        headers={"User-Agent": "model-budget-ci-mobilenet-demo"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())

    actual_sha256 = _sha256_file(destination)
    if actual_sha256 != _MODEL_SHA256:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for downloaded model: expected {_MODEL_SHA256}, got {actual_sha256}"
        )


def prepare_mobilenet_demo(out_dir: str | Path) -> dict[str, Path]:
    """Download FP32 MobileNetV2, quantize to INT8 QDQ, and save a shared input tensor."""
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

    fp32_path = output_directory / "mobilenetv2_fp32.onnx"
    prep_path = output_directory / "mobilenetv2_prep.onnx"
    int8_path = output_directory / "mobilenetv2_int8.onnx"
    input_npz_path = output_directory / "sample_input.npz"

    print("Downloading verified MobileNetV2 FP32 model (~13.3 MiB)...")
    _download_verified_model(fp32_path)

    session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    print("Upgrading working copy to ONNX opset 13 for per-channel QDQ...")
    opset13_path = output_directory / "mobilenetv2_opset13.onnx"
    opset13_model = onnx.version_converter.convert_version(onnx.load_model(fp32_path), 13)
    onnx.save_model(opset13_model, opset13_path)

    print("Running ONNX Runtime quantization pre-processing...")
    quant_pre_process(str(opset13_path), str(prep_path), skip_symbolic_shape=True)
    opset13_path.unlink(missing_ok=True)

    print("Running static INT8 QDQ quantization...")
    reader = _SyntheticImageCalibrationReader(input_name=input_name, num_samples=16, seed=42)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
    )
    prep_path.unlink(missing_ok=True)
    onnx.checker.check_model(str(int8_path))

    sample_rng = np.random.default_rng(123)
    np.savez(input_npz_path, **{input_name: _make_normalized_image_batch(sample_rng)})

    return {
        "baseline_fp32": fp32_path,
        "candidate_int8": int8_path,
        "sample_input": input_npz_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("mobilenet-demo"),
        help="Directory for generated ONNX files and sample input (default: mobilenet-demo).",
    )
    args = parser.parse_args()

    paths = prepare_mobilenet_demo(args.out_dir)
    for label, path in paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"Prepared {label}: {path} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
