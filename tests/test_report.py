"""Tests for deterministic JSON and GitHub Markdown reports."""

from __future__ import annotations

import json

from test_gate import make_result

from model_budget_ci.config import BudgetConfig
from model_budget_ci.gate import CheckResult, evaluate_budget
from model_budget_ci.report import render_json, render_markdown


def make_report():
    return evaluate_budget(
        BudgetConfig(
            max_file_size_mb=20,
            max_p50_regression_pct=10,
            min_cosine_similarity=0.99,
            max_latency_iqr_ratio=0.1,
        ),
        make_result(p50=11, iqr=2),
        baseline=make_result(),
        drift={"cosine_similarity": 0.995, "l2_distance": 0.01, "kl_divergence": 0.001},
    )


def test_json_report_is_deterministic_and_round_trips() -> None:
    report = make_report()

    first = render_json(report)
    second = render_json(report)
    payload = json.loads(first)

    assert first == second
    assert first.endswith("\n")
    assert first.startswith('{\n  "baseline"')
    assert payload["schema_version"] == "1.0"
    assert payload["passed"] is True
    assert payload["candidate"]["p50_ms"] == report.candidate["p50_ms"]
    assert payload["candidate"]["sha256"] == "a" * 64
    assert payload["candidate"]["onnxruntime_version"] == "1.20.0"
    assert payload["baseline"]["p50_ms"] == 10
    assert payload["drift"][0]["cosine_similarity"] == 0.995
    assert CheckResult(**payload["checks"][0]) == report.checks[0]
    assert payload["warnings"] == report.warnings


def test_json_report_supports_candidate_only_mode() -> None:
    report = evaluate_budget(BudgetConfig(max_file_size_mb=20), make_result())

    payload = json.loads(render_json(report))

    assert payload["baseline"] is None
    assert payload["drift"] is None
    assert payload["passed"] is True


def test_markdown_has_comparison_table_warning_and_metadata() -> None:
    markdown = render_markdown(make_report())

    assert markdown.startswith("# Model Budget Gate: PASS")
    assert "| Metric | Baseline | Candidate | Delta | Budget | Status |" in markdown
    assert "| File size (MiB) | 10 | 10 | +0.000% |" in markdown
    assert "p50 latency (ms)" in markdown
    assert "Output 0 cosine similarity" in markdown
    assert "## Warnings" in markdown
    assert "Latency variance warning" in markdown
    assert "os=Windows" in markdown
    assert "python_version=3.12.0" in markdown
    assert "onnxruntime_version=1.20.0" in markdown
    assert "intra_op_num_threads=1" in markdown
    assert "candidate sha256=" + "a" * 64 in markdown


def test_markdown_marks_overall_failure() -> None:
    report = evaluate_budget(BudgetConfig(max_file_size_mb=1), make_result())

    markdown = render_markdown(report)

    assert markdown.startswith("# Model Budget Gate: FAIL")
    assert "| File size (MiB) | — | 10 | — | ≤ 1 MiB | FAIL |" in markdown
