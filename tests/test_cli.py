"""End-to-end Typer CLI tests using small synthetic ONNX models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from typer.testing import CliRunner

from model_budget_ci.cli import app
from model_budget_ci.config import load_budget_config

runner = CliRunner()


def create_identity_model(path: Path) -> None:
    input_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])
    output_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["X"], ["Y"])],
        "identity",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        producer_name="model-budget-ci-tests",
    )
    onnx.save(model, path)


def write_config(path: Path, extra: str = "") -> None:
    path.write_text(
        "warmup_runs = 0\n"
        "timed_runs = 1\n"
        "intra_op_num_threads = 1\n"
        "seed = 42\n" + extra,
        encoding="utf-8",
    )


def assert_clean_exit(result, code: int) -> None:
    text = result.output
    try:
        text += result.stderr
    except ValueError:
        pass
    assert result.exit_code == code, text or repr(result.exception)
    assert "Traceback (most recent call last)" not in text


def result_text(result) -> str:
    try:
        return result.output + result.stderr
    except ValueError:
        return result.output


def test_init_refuses_overwrite_unless_forced(tmp_path: Path) -> None:
    config = tmp_path / "starter.toml"

    created = runner.invoke(app, ["init", "--out", str(config)])
    assert_clean_exit(created, 0)
    assert load_budget_config(config).timed_runs == 30
    assert "# Optional absolute limits" in config.read_text(encoding="utf-8")

    refused = runner.invoke(app, ["init", "--out", str(config)])
    assert_clean_exit(refused, 2)
    assert "--force" in result_text(refused)

    forced = runner.invoke(app, ["init", "--out", str(config), "--force"])
    assert_clean_exit(forced, 0)


def test_candidate_only_check_writes_json_and_markdown(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    config = tmp_path / "budget.toml"
    json_out = tmp_path / "report.json"
    markdown_out = tmp_path / "summary.md"
    create_identity_model(model)
    write_config(config, "max_file_size_mb = 1.0\nmax_p50_ms = 10000.0\n")

    result = runner.invoke(
        app,
        [
            "check",
            "--candidate",
            str(model),
            "--config",
            str(config),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(markdown_out),
        ],
    )

    assert_clean_exit(result, 0)
    assert "Gate PASSED" in result.output
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["baseline"] is None
    assert len(payload["candidate"]["sha256"]) == 64
    markdown = markdown_out.read_text(encoding="utf-8")
    assert "# Model Budget Gate: PASS" in markdown
    assert "| Metric | Baseline | Candidate | Delta | Budget | Status |" in markdown


def test_check_returns_one_for_budget_failure(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    config = tmp_path / "budget.toml"
    create_identity_model(model)
    write_config(config, "max_file_size_mb = 0.000001\n")

    result = runner.invoke(app, ["check", "--candidate", str(model), "--config", str(config)])

    assert_clean_exit(result, 1)
    assert "Gate FAILED" in result.output
    assert "file_size_mb" in result.output


def test_baseline_command_and_baseline_json_check(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    config = tmp_path / "budget.toml"
    baseline_json = tmp_path / "baseline.json"
    create_identity_model(model)
    write_config(config, "max_size_regression_pct = 0.0\nmin_cosine_similarity = 0.99\n")

    saved = runner.invoke(
        app,
        [
            "baseline",
            "--model",
            str(model),
            "--out",
            str(baseline_json),
            "--config",
            str(config),
        ],
    )
    assert_clean_exit(saved, 0)
    snapshot = json.loads(baseline_json.read_text(encoding="utf-8"))
    assert snapshot["schema_version"] == "1.0"
    assert snapshot["p50_ms"] > 0
    assert "outputs" not in snapshot

    checked = runner.invoke(
        app,
        [
            "check",
            "--candidate",
            str(model),
            "--config",
            str(config),
            "--baseline-json",
            str(baseline_json),
        ],
    )
    assert_clean_exit(checked, 0)
    assert "SKIP" in checked.output  # Drift requires a baseline .onnx model.
    assert "size_regression_pct" in checked.output


def test_onnx_baseline_uses_matching_inputs_for_drift(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    config = tmp_path / "budget.toml"
    create_identity_model(model)
    write_config(config, "min_cosine_similarity = 0.999\nmax_l2_distance = 0.0\n")

    result = runner.invoke(
        app,
        [
            "check",
            "--candidate",
            str(model),
            "--config",
            str(config),
            "--baseline",
            str(model),
        ],
    )

    assert_clean_exit(result, 0)
    assert "output_0_cosine_similarity" in result.output
    assert "Gate PASSED" in result.output


def test_check_rejects_both_baseline_options(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "check",
            "--candidate",
            "candidate.onnx",
            "--baseline",
            "baseline.onnx",
            "--baseline-json",
            "baseline.json",
        ],
    )

    assert_clean_exit(result, 2)
    assert "not both" in result_text(result)


def test_check_returns_two_for_missing_model(tmp_path: Path) -> None:
    config = tmp_path / "budget.toml"
    write_config(config)

    result = runner.invoke(
        app,
        ["check", "--candidate", str(tmp_path / "missing.onnx"), "--config", str(config)],
    )

    assert_clean_exit(result, 2)
    assert "Model file not found" in result_text(result)


def test_check_returns_two_for_input_shape_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    config = tmp_path / "budget.toml"
    inputs = tmp_path / "inputs.npz"
    create_identity_model(model)
    write_config(config)
    np.savez(inputs, X=np.ones((1, 4), dtype=np.float32))

    result = runner.invoke(
        app,
        [
            "check",
            "--candidate",
            str(model),
            "--config",
            str(config),
            "--input-npz",
            str(inputs),
        ],
    )

    assert_clean_exit(result, 2)
    assert "Benchmark worker failed" in result_text(result)
