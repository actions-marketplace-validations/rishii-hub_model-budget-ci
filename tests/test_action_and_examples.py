"""Integration tests for the composite action and runnable demo assets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import onnx
from typer.testing import CliRunner

from model_budget_ci.cli import app
from model_budget_ci.config import load_budget_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
runner = CliRunner()


def _result_text(result) -> str:
    try:
        return result.output + result.stderr
    except ValueError:
        return result.output


def _section_keys(document: str, section: str) -> set[str]:
    """Read two-space-indented YAML mapping keys without a YAML dependency."""
    lines = document.split(f"{section}:\n", maxsplit=1)[1].splitlines()
    keys: set[str] = set()
    for line in lines:
        if line and not line.startswith(" "):
            break
        if line.startswith("  ") and not line.startswith("   ") and line.endswith(":"):
            keys.add(line.strip()[:-1])
    return keys


def _check_candidate(
    candidate: Path,
    baseline: Path,
    json_out: Path,
    markdown_out: Path,
):
    return runner.invoke(
        app,
        [
            "check",
            "--candidate",
            str(candidate),
            "--config",
            str(EXAMPLES / "budget.toml"),
            "--baseline",
            str(baseline),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(markdown_out),
        ],
    )


def test_example_budget_loads_with_expected_demo_limits() -> None:
    config = load_budget_config(EXAMPLES / "budget.toml")

    assert config.warmup_runs == 2
    assert config.timed_runs == 5
    assert config.intra_op_num_threads == 1
    assert config.seed == 42
    assert config.max_file_size_mb == 0.5
    assert config.max_size_regression_pct == 5.0
    assert config.min_cosine_similarity == 0.999
    assert config.max_l2_distance == 0.01
    assert config.max_kl_divergence == 0.001


def test_demo_models_are_valid_and_drive_expected_gate_results(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    generated = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES / "generate_demo_models.py"),
            "--out-dir",
            str(model_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert generated.returncode == 0, generated.stdout + generated.stderr

    model_paths = {name: model_dir / f"{name}.onnx" for name in (
        "baseline",
        "candidate_pass",
        "candidate_fail",
    )}
    for path in model_paths.values():
        assert path.is_file()
        onnx.checker.check_model(onnx.load_model(path), full_check=True)

    passing_json = tmp_path / "pass.json"
    passing_markdown = tmp_path / "pass.md"
    passing = _check_candidate(
        model_paths["candidate_pass"],
        model_paths["baseline"],
        passing_json,
        passing_markdown,
    )
    assert passing.exit_code == 0, _result_text(passing)
    assert json.loads(passing_json.read_text(encoding="utf-8"))["passed"] is True
    assert passing_markdown.read_text(encoding="utf-8").startswith(
        "# Model Budget Gate: PASS"
    )

    failing_json = tmp_path / "fail.json"
    failing_markdown = tmp_path / "fail.md"
    failing = _check_candidate(
        model_paths["candidate_fail"],
        model_paths["baseline"],
        failing_json,
        failing_markdown,
    )
    assert failing.exit_code == 1, _result_text(failing)
    failing_payload = json.loads(failing_json.read_text(encoding="utf-8"))
    assert failing_payload["passed"] is False
    assert failing_markdown.read_text(encoding="utf-8").startswith(
        "# Model Budget Gate: FAIL"
    )
    failed_metrics = {
        check["metric"]
        for check in failing_payload["checks"]
        if check["status"] == "FAIL"
    }
    assert {
        "file_size_mb",
        "size_regression_pct",
        "output_0_cosine_similarity",
        "output_0_l2_distance",
    } <= failed_metrics


def test_composite_action_declares_expected_interface() -> None:
    action_path = ROOT / "action.yml"
    assert action_path.is_file()
    action = action_path.read_text(encoding="utf-8")

    assert _section_keys(action, "inputs") == {
        "candidate",
        "config",
        "baseline",
        "baseline-json",
        "input-npz",
        "python-version",
        "json-out",
        "markdown-out",
    }
    assert _section_keys(action, "outputs") == {
        "passed",
        "json-report",
        "markdown-report",
    }
    assert "using: composite" in action
    assert "uses: actions/setup-python@v5" in action
    assert 'default: "3.12"' in action
    assert "default: budget.toml" in action
    assert "default: model-budget-report.json" in action
    assert "default: model-budget-report.md" in action
    assert 'value: ${{ steps.check.outputs.passed }}' in action
    assert 'value: ${{ steps.check.outputs.json-report }}' in action
    assert 'value: ${{ steps.check.outputs.markdown-report }}' in action
    assert 'exit "$exit_code"' in action
