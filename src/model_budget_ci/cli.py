"""Typer command-line interface for model-budget-ci."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from model_budget_ci.config import BudgetConfig, BudgetConfigError, load_budget_config
from model_budget_ci.gate import GateReport, evaluate_budget
from model_budget_ci.metrics import compute_drift
from model_budget_ci.report import render_json, render_markdown
from model_budget_ci.runner_onnx import (
    BenchmarkResult,
    ModelRunnerError,
    run_onnx_benchmark,
)

app = typer.Typer(
    name="model-budget-ci",
    help="Enforce size, latency, memory, and output-drift budgets for ONNX models.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
_console = Console()
_error_console = Console(stderr=True)

_STARTER_CONFIG = """# model-budget-ci configuration
# All sizes are MiB, latencies are milliseconds, and regressions are percentages.

# Benchmark runner settings.
warmup_runs = 5
timed_runs = 30
intra_op_num_threads = 1
seed = 42
timeout_seconds = 300.0

# Optional absolute limits. Uncomment and adjust for your model.
# max_file_size_mb = 100.0
# max_p50_ms = 20.0
# max_p95_ms = 35.0
# max_peak_rss_mb = 512.0

# Optional limits relative to a baseline model or baseline JSON snapshot.
# max_size_regression_pct = 5.0
# max_p50_regression_pct = 10.0
# max_p95_regression_pct = 10.0
# max_rss_regression_pct = 10.0

# Optional output-drift limits (requires a baseline .onnx model).
# min_cosine_similarity = 0.99
# max_l2_distance = 0.10
# max_kl_divergence = 0.01

# Warn (without failing) when latency IQR / p50 exceeds this ratio.
max_latency_iqr_ratio = 0.25
"""


class _CliError(Exception):
    """An expected command error that should not display a traceback."""


def _abort(message: str, *, code: int = 2) -> None:
    _error_console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=code)


def _write_text(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(content)


def _load_inputs(path: Path | None) -> dict[str, np.ndarray] | None:
    if path is None:
        return None
    if not path.is_file():
        raise _CliError(f"Input NPZ file not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            inputs = {name: archive[name].copy() for name in archive.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise _CliError(f"Could not load input NPZ {path}: {exc}") from exc
    if not inputs:
        raise _CliError(f"Input NPZ contains no arrays: {path}")
    return inputs


def _load_baseline_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise _CliError(f"Baseline JSON file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as source:
            value = json.load(source)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise _CliError(f"Could not load baseline JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise _CliError(f"Baseline JSON must contain an object: {path}")
    return value


def _benchmark(
    model: Path,
    config: BudgetConfig,
    inputs: dict[str, np.ndarray] | None,
) -> BenchmarkResult:
    return run_onnx_benchmark(
        model,
        warmup_iterations=config.warmup_runs,
        benchmark_iterations=config.timed_runs,
        intra_op_num_threads=config.intra_op_num_threads,
        input_data=inputs,
        seed=config.seed,
        timeout_seconds=config.timeout_seconds,
    )


def _snapshot(result: BenchmarkResult) -> dict[str, Any]:
    # Outputs are intentionally omitted: JSON baselines do not evaluate drift.
    return {key: value for key, value in result.to_dict().items() if key != "outputs"}


def _print_summary(report: GateReport) -> None:
    table = Table(title="Model Budget Gate", show_lines=False)
    for column in ("Metric", "Actual", "Budget", "Status"):
        table.add_column(column)
    for check in report.checks:
        style = {"PASS": "green", "FAIL": "red", "SKIP": "yellow"}[check.status]
        table.add_row(
            check.metric,
            "—" if check.actual is None else f"{check.actual:.6g}",
            "—" if check.threshold is None else f"{check.threshold:.6g}",
            f"[{style}]{check.status}[/{style}]",
        )
    _console.print(table)
    for warning in report.warnings:
        _console.print(f"[yellow]Warning:[/yellow] {warning}")
    if report.passed:
        _console.print("[bold green]Gate PASSED[/bold green]")
    else:
        _console.print("[bold red]Gate FAILED[/bold red]")


@app.command("init")
def init_command(
    out: Path = typer.Option(Path("budget.toml"), "--out", help="Configuration path."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Write a commented starter budget.toml."""
    try:
        if out.exists() and not force:
            raise _CliError(f"Refusing to overwrite {out}; use --force to replace it")
        _write_text(out, _STARTER_CONFIG)
    except (_CliError, OSError) as exc:
        _abort(str(exc))
    _console.print(f"Wrote starter configuration to [bold]{out}[/bold]")


@app.command("baseline")
def baseline_command(
    model: Path = typer.Option(..., "--model", help="ONNX model to benchmark."),
    out: Path = typer.Option(..., "--out", help="Baseline JSON output path."),
    config: Path | None = typer.Option(None, "--config", help="Optional budget.toml."),
    input_npz: Path | None = typer.Option(
        None, "--input-npz", help="Optional named input arrays in an NPZ archive."
    ),
) -> None:
    """Benchmark one ONNX model and save a reusable JSON baseline."""
    try:
        settings = load_budget_config(config) if config is not None else BudgetConfig()
        inputs = _load_inputs(input_npz)
        result = _benchmark(model, settings, inputs)
        payload = {"schema_version": "1.0", **_snapshot(result)}
        content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        _write_text(out, content)
    except (BudgetConfigError, ModelRunnerError, _CliError, OSError, ValueError) as exc:
        _abort(str(exc))
    _console.print(f"Saved baseline for [bold]{model}[/bold] to [bold]{out}[/bold]")


@app.command("check")
def check_command(
    candidate: Path = typer.Option(..., "--candidate", help="Candidate ONNX model."),
    config: Path = typer.Option(Path("budget.toml"), "--config", help="Budget TOML path."),
    baseline: Path | None = typer.Option(
        None, "--baseline", help="Optional baseline ONNX model for regressions and drift."
    ),
    baseline_json: Path | None = typer.Option(
        None, "--baseline-json", help="Optional baseline JSON snapshot for regressions."
    ),
    input_npz: Path | None = typer.Option(
        None, "--input-npz", help="Optional named input arrays in an NPZ archive."
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON report."),
    markdown_out: Path | None = typer.Option(
        None, "--markdown-out", help="Write GitHub Markdown report."
    ),
) -> None:
    """Run the budget gate and return a CI-friendly exit status."""
    try:
        if baseline is not None and baseline_json is not None:
            raise _CliError("Pass either --baseline or --baseline-json, not both")
        settings = load_budget_config(config)
        baseline_snapshot = _load_baseline_json(baseline_json) if baseline_json else None
        inputs = _load_inputs(input_npz)

        candidate_result = _benchmark(candidate, settings, inputs)
        baseline_result: BenchmarkResult | None = None
        drift: list[dict[str, float]] | None = None
        if baseline is not None:
            # The same seed and input mapping are deliberately reused for both runs.
            baseline_result = _benchmark(baseline, settings, inputs)
            if len(candidate_result.outputs) != len(baseline_result.outputs):
                raise _CliError(
                    "Output count mismatch: "
                    f"candidate has {len(candidate_result.outputs)}, "
                    f"baseline has {len(baseline_result.outputs)}"
                )
            drift = []
            for index, (baseline_output, candidate_output) in enumerate(
                zip(baseline_result.outputs, candidate_result.outputs, strict=True)
            ):
                try:
                    output_drift = compute_drift(baseline_output, candidate_output)
                except ValueError as exc:
                    raise _CliError(f"Output {index} drift error: {exc}") from exc
                drift.append({"output_index": index, **output_drift})

        report = evaluate_budget(
            settings,
            candidate_result,
            baseline=baseline_result if baseline_result is not None else baseline_snapshot,
            drift=drift,
        )
        if json_out is not None:
            _write_text(json_out, render_json(report))
        if markdown_out is not None:
            _write_text(markdown_out, render_markdown(report))
    except (
        BudgetConfigError,
        ModelRunnerError,
        _CliError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        _abort(str(exc))

    _print_summary(report)
    if not report.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
