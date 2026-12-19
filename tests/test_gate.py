"""Tests for absolute, relative, drift, and variance gate evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from model_budget_ci.config import BudgetConfig
from model_budget_ci.gate import evaluate_budget
from model_budget_ci.metrics import compute_drift
from model_budget_ci.runner_onnx import BenchmarkResult


def make_result(
    *,
    size: float = 10.0,
    p50: float = 10.0,
    p95: float = 20.0,
    rss: float = 100.0,
    iqr: float = 1.0,
) -> BenchmarkResult:
    return BenchmarkResult(
        p50_ms=p50,
        p95_ms=p95,
        file_size_mb=size,
        providers=["CPUExecutionProvider"],
        outputs=[np.array([1.0, 2.0], dtype=np.float32)],
        peak_rss_mb=rss,
        sha256="a" * 64,
        os="Windows",
        python_version="3.12.0",
        onnxruntime_version="1.20.0",
        cpu_count=8,
        intra_op_num_threads=1,
        iqr_ms=iqr,
    )


def check_by_metric(report, metric: str):
    return next(check for check in report.checks if check.metric == metric)


def test_absolute_caps_pass_and_fail() -> None:
    passing = evaluate_budget(
        BudgetConfig(max_file_size_mb=11, max_p50_ms=10, max_p95_ms=25, max_peak_rss_mb=101),
        make_result(),
    )
    assert passing.passed
    assert {check.status for check in passing.checks} == {"PASS"}

    failing = evaluate_budget(
        BudgetConfig(max_file_size_mb=9, max_p50_ms=9, max_p95_ms=19, max_peak_rss_mb=99),
        make_result(),
    )
    assert not failing.passed
    assert {check.status for check in failing.checks} == {"FAIL"}
    assert "exceeds" in check_by_metric(failing, "file_size_mb").message


def test_candidate_only_skips_baseline_and_drift_checks() -> None:
    report = evaluate_budget(
        BudgetConfig(
            max_p50_regression_pct=5,
            min_cosine_similarity=0.99,
            max_l2_distance=0.1,
        ),
        make_result(),
    )

    assert report.passed
    assert report.baseline is None
    assert check_by_metric(report, "p50_regression_pct").status == "SKIP"
    assert check_by_metric(report, "cosine_similarity").status == "SKIP"
    assert check_by_metric(report, "l2_distance").status == "SKIP"


def test_relative_regression_limits() -> None:
    config = BudgetConfig(
        max_size_regression_pct=5,
        max_p50_regression_pct=5,
        max_p95_regression_pct=5,
        max_rss_regression_pct=5,
    )

    passing = evaluate_budget(config, make_result(), baseline=make_result())
    assert passing.passed
    assert check_by_metric(passing, "size_regression_pct").actual == pytest.approx(0)

    failing = evaluate_budget(
        config,
        make_result(size=12, p50=11, p95=20, rss=105),
        baseline=make_result(),
    )
    assert not failing.passed
    assert check_by_metric(failing, "size_regression_pct").status == "FAIL"
    assert check_by_metric(failing, "p50_regression_pct").actual == pytest.approx(10)
    assert check_by_metric(failing, "p95_regression_pct").status == "PASS"
    assert check_by_metric(failing, "rss_regression_pct").status == "PASS"


def test_baseline_json_snapshot_can_be_nested_or_direct() -> None:
    baseline = make_result().to_dict()
    config = BudgetConfig(max_size_regression_pct=0)

    direct = evaluate_budget(config, make_result(), baseline=baseline)
    nested = evaluate_budget(config, make_result(), baseline={"candidate": baseline})

    assert direct.passed
    assert nested.passed
    assert nested.baseline is not None
    assert nested.baseline["sha256"] == "a" * 64


def test_output_drift_pass_and_failure() -> None:
    baseline_output = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    candidate_output = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    drift = {"output_index": 0, **compute_drift(baseline_output, candidate_output)}
    config = BudgetConfig(
        min_cosine_similarity=0.999,
        max_l2_distance=0.01,
        max_kl_divergence=0.01,
    )

    passing = evaluate_budget(config, make_result(), baseline=make_result(), drift=drift)
    assert passing.passed
    assert len([check for check in passing.checks if check.metric.startswith("output_0")]) == 3

    changed = compute_drift(baseline_output, np.array([3.0, 2.0, 1.0]))
    failing = evaluate_budget(
        config,
        make_result(),
        baseline=make_result(),
        drift=[{"output_index": 0, **changed}],
    )
    assert not failing.passed
    assert check_by_metric(failing, "output_0_cosine_similarity").status == "FAIL"
    assert check_by_metric(failing, "output_0_l2_distance").status == "FAIL"


def test_high_iqr_adds_non_blocking_warning() -> None:
    report = evaluate_budget(
        BudgetConfig(max_latency_iqr_ratio=0.25, max_p50_ms=20),
        make_result(p50=10, iqr=3),
    )

    assert report.passed
    assert len(report.warnings) == 1
    assert "Latency variance warning" in report.warnings[0]
    assert "non-blocking" in report.warnings[0]


def test_low_iqr_does_not_warn() -> None:
    report = evaluate_budget(BudgetConfig(max_latency_iqr_ratio=0.25), make_result(iqr=2.5))

    assert report.warnings == []


def test_zero_baseline_regression_check() -> None:
    """Test regression check with zero baseline: 0->0 passes, 0->positive fails."""
    config = BudgetConfig(
        max_size_regression_pct=0,
        max_p50_regression_pct=0,
    )

    # baseline=0, actual=0 -> delta_pct=0.0, should PASS
    baseline_zero = make_result(size=0, p50=0)
    candidate_zero = make_result(size=0, p50=0)
    passing = evaluate_budget(config, candidate_zero, baseline=baseline_zero)
    assert passing.passed
    assert check_by_metric(passing, "size_regression_pct").actual == pytest.approx(0.0)
    assert check_by_metric(passing, "p50_regression_pct").actual == pytest.approx(0.0)

    # baseline=0, actual>0 -> delta_pct=None (undefined), should FAIL because actual > baseline
    candidate_positive = make_result(size=1, p50=1)
    failing = evaluate_budget(config, candidate_positive, baseline=baseline_zero)
    assert not failing.passed
    assert check_by_metric(failing, "size_regression_pct").status == "FAIL"
    assert check_by_metric(failing, "p50_regression_pct").status == "FAIL"
    assert check_by_metric(failing, "size_regression_pct").actual is None  # undefined
    assert "undefined because the baseline is zero" in check_by_metric(failing, "size_regression_pct").message


def test_skipped_checks_warning_surfaces_missing_baseline() -> None:
    """Test that SKIP checks produce a visible warning listing skipped metrics."""
    config = BudgetConfig(
        max_size_regression_pct=5,
        max_p50_regression_pct=5,
        min_cosine_similarity=0.99,
    )

    # No baseline, no drift -> regression and drift checks skipped
    report = evaluate_budget(config, make_result())

    assert report.passed
    skipped = [check.metric for check in report.checks if check.status == "SKIP"]
    assert "size_regression_pct" in skipped
    assert "p50_regression_pct" in skipped
    assert "cosine_similarity" in skipped
    assert "l2_distance" not in skipped  # no threshold configured

    # Warning should list all skipped metrics
    assert len(report.warnings) == 1
    warning = report.warnings[0]
    assert "Skipped checks" in warning
    assert "size_regression_pct" in warning
    assert "p50_regression_pct" in warning
    assert "cosine_similarity" in warning


def test_skipped_checks_warning_with_baseline_but_no_drift() -> None:
    """Test warning when baseline provided but no drift data for configured drift thresholds."""
    config = BudgetConfig(
        max_size_regression_pct=5,
        min_cosine_similarity=0.99,
    )

    # Baseline provided but no drift data
    report = evaluate_budget(config, make_result(), baseline=make_result())

    assert report.passed
    skipped = [check.metric for check in report.checks if check.status == "SKIP"]
    # Regression should NOT be skipped (baseline exists)
    assert "size_regression_pct" not in skipped
    # Drift should be skipped (no drift data)
    assert "cosine_similarity" in skipped

    assert len(report.warnings) == 1
    warning = report.warnings[0]
    assert "Skipped checks" in warning
    assert "cosine_similarity" in warning
    assert "size_regression_pct" not in warning
