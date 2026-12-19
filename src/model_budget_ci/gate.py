"""Evaluate absolute, relative, and output-drift model budgets."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from model_budget_ci.config import BudgetConfig
from model_budget_ci.runner_onnx import BenchmarkResult

_CORE_METRICS = {
    "file_size_mb": ("max_file_size_mb", "max_size_regression_pct", "MiB"),
    "p50_ms": ("max_p50_ms", "max_p50_regression_pct", "ms"),
    "p95_ms": ("max_p95_ms", "max_p95_regression_pct", "ms"),
    "peak_rss_mb": ("max_peak_rss_mb", "max_rss_regression_pct", "MiB"),
}
_REGRESSION_NAMES = {
    "file_size_mb": "size_regression_pct",
    "p50_ms": "p50_regression_pct",
    "p95_ms": "p95_regression_pct",
    "peak_rss_mb": "rss_regression_pct",
}
_DRIFT_THRESHOLDS = {
    "cosine_similarity": "min_cosine_similarity",
    "l2_distance": "max_l2_distance",
    "kl_divergence": "max_kl_divergence",
}


@dataclass(frozen=True)
class CheckResult:
    """The result of one configured budget check."""

    metric: str
    status: str
    actual: float | None
    baseline: float | None
    delta_pct: float | None
    threshold: float | None
    message: str

    def __post_init__(self) -> None:
        if self.status not in {"PASS", "FAIL", "SKIP"}:
            raise ValueError(f"Invalid check status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable check result."""
        return asdict(self)


@dataclass
class GateReport:
    """Structured output from a complete budget evaluation."""

    candidate: dict[str, Any]
    baseline: dict[str, Any] | None = None
    drift: list[dict[str, Any]] | None = None
    checks: list[CheckResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    passed: bool = True
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON report payload."""
        return {
            "schema_version": self.schema_version,
            "passed": self.passed,
            "candidate": self.candidate,
            "baseline": self.baseline,
            "drift": self.drift,
            "checks": [check.to_dict() for check in self.checks],
            "warnings": self.warnings,
        }


def _as_metric_dict(
    value: BenchmarkResult | Mapping[str, Any], *, label: str
) -> dict[str, Any]:
    if isinstance(value, BenchmarkResult):
        raw = value.to_dict()
    elif isinstance(value, Mapping):
        raw = dict(value)
        # Baseline files produced by the CLI use the report's candidate object.
        if label == "baseline" and isinstance(raw.get("candidate"), Mapping):
            raw = dict(raw["candidate"])
    else:
        raise TypeError(f"{label} must be a BenchmarkResult or metric mapping")

    result: dict[str, Any] = {}
    for key in (
        "p50_ms",
        "p95_ms",
        "file_size_mb",
        "peak_rss_mb",
        "providers",
        "sha256",
        "os",
        "python_version",
        "onnxruntime_version",
        "cpu_count",
        "intra_op_num_threads",
    ):
        if key in raw:
            result[key] = raw[key]
    result["iqr_ms"] = raw.get("iqr_ms", 0.0)

    for key in _CORE_METRICS:
        if key not in result:
            raise ValueError(f"{label} metrics are missing required field: {key}")
        number = float(result[key])
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{label} metric {key} must be a finite non-negative number")
        result[key] = number
    iqr_ms = float(result["iqr_ms"])
    if not math.isfinite(iqr_ms) or iqr_ms < 0:
        raise ValueError(f"{label} metric iqr_ms must be a finite non-negative number")
    result["iqr_ms"] = iqr_ms
    return result


def _delta_pct(actual: float, baseline: float | None) -> float | None:
    if baseline is None:
        return None
    if baseline == 0:
        return 0.0 if actual == 0 else None
    return (actual - baseline) / baseline * 100.0


def _normalise_drift(
    drift: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if drift is None:
        return None
    if isinstance(drift, Mapping):
        if isinstance(drift.get("outputs"), Sequence):
            entries = drift["outputs"]
        elif isinstance(drift.get("drift"), Sequence):
            entries = drift["drift"]
        else:
            entries = [drift]
    elif isinstance(drift, Sequence) and not isinstance(drift, (str, bytes)):
        entries = drift
    else:
        raise TypeError("drift must be a metric mapping or a sequence of metric mappings")

    normalised: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TypeError(f"drift entry {index} must be a mapping")
        item = dict(entry)
        item["output_index"] = int(item.get("output_index", index))
        for metric in _DRIFT_THRESHOLDS:
            if metric in item:
                value = float(item[metric])
                if not math.isfinite(value):
                    raise ValueError(f"drift metric {metric} must be finite")
                item[metric] = value
        normalised.append(item)
    return normalised


def evaluate_budget(
    config: BudgetConfig,
    candidate: BenchmarkResult | Mapping[str, Any],
    baseline: BenchmarkResult | Mapping[str, Any] | None = None,
    drift: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> GateReport:
    """Evaluate candidate metrics against configured budgets.

    Relative checks are skipped when no baseline is supplied. Drift checks are
    skipped when no drift metrics are supplied, including baseline-JSON mode.
    Warnings never affect the overall pass/fail result.
    """
    candidate_metrics = _as_metric_dict(candidate, label="candidate")
    baseline_metrics = (
        _as_metric_dict(baseline, label="baseline") if baseline is not None else None
    )
    drift_metrics = _normalise_drift(drift)
    checks: list[CheckResult] = []

    for metric, (cap_name, regression_name, unit) in _CORE_METRICS.items():
        actual = candidate_metrics[metric]
        baseline_value = baseline_metrics[metric] if baseline_metrics is not None else None
        delta_pct = _delta_pct(actual, baseline_value)

        cap = getattr(config, cap_name)
        if cap is not None:
            passed = actual <= cap
            relation = "within" if passed else "exceeds"
            checks.append(
                CheckResult(
                    metric=metric,
                    status="PASS" if passed else "FAIL",
                    actual=actual,
                    baseline=baseline_value,
                    delta_pct=delta_pct,
                    threshold=cap,
                    message=(
                        f"{metric} {actual:.6g} {unit} is {relation} "
                        f"the absolute budget {cap:.6g} {unit}"
                    ),
                )
            )

        regression_limit = getattr(config, regression_name)
        if regression_limit is None:
            continue
        regression_metric = _REGRESSION_NAMES[metric]
        if baseline_value is None:
            checks.append(
                CheckResult(
                    metric=regression_metric,
                    status="SKIP",
                    actual=None,
                    baseline=None,
                    delta_pct=None,
                    threshold=regression_limit,
                    message="Baseline metrics unavailable; regression check skipped",
                )
            )
            continue

        if delta_pct is None:
            regression_passed = actual <= baseline_value
            actual_delta = None
            detail = "undefined because the baseline is zero"
        else:
            regression_passed = delta_pct <= regression_limit
            actual_delta = delta_pct
            detail = f"{delta_pct:+.3f}%"
        checks.append(
            CheckResult(
                metric=regression_metric,
                status="PASS" if regression_passed else "FAIL",
                actual=actual_delta,
                baseline=0.0,
                delta_pct=delta_pct,
                threshold=regression_limit,
                message=(
                    f"{metric} regression is {detail}; "
                    f"allowed maximum is {regression_limit:.3f}%"
                ),
            )
        )

    for metric, threshold_name in _DRIFT_THRESHOLDS.items():
        threshold = getattr(config, threshold_name)
        if threshold is None:
            continue
        if not drift_metrics:
            checks.append(
                CheckResult(
                    metric=metric,
                    status="SKIP",
                    actual=None,
                    baseline=None,
                    delta_pct=None,
                    threshold=threshold,
                    message="Output drift unavailable; drift check skipped",
                )
            )
            continue
        for output in drift_metrics:
            output_index = output["output_index"]
            if metric not in output:
                raise ValueError(f"drift output {output_index} is missing metric: {metric}")
            actual = output[metric]
            drift_passed = actual >= threshold if metric == "cosine_similarity" else actual <= threshold
            relation = "minimum" if metric == "cosine_similarity" else "maximum"
            checks.append(
                CheckResult(
                    metric=f"output_{output_index}_{metric}",
                    status="PASS" if drift_passed else "FAIL",
                    actual=actual,
                    baseline=None,
                    delta_pct=None,
                    threshold=threshold,
                    message=(
                        f"Output {output_index} {metric} is {actual:.6g}; "
                        f"required {relation} is {threshold:.6g}"
                    ),
                )
            )

    warnings: list[str] = []

    # Warn about skipped checks (e.g., missing --baseline / --baseline-json)
    skipped_metrics = [check.metric for check in checks if check.status == "SKIP"]
    if skipped_metrics:
        warnings.append(
            f"Skipped checks (no baseline or drift data): {', '.join(sorted(skipped_metrics))}"
        )

    noise_limit = config.max_latency_iqr_ratio
    p50_ms = candidate_metrics["p50_ms"]
    iqr_ms = candidate_metrics["iqr_ms"]
    if noise_limit is not None and p50_ms > 0 and iqr_ms / p50_ms > noise_limit:
        warnings.append(
            "Latency variance warning: "
            f"iqr_ms / p50_ms = {iqr_ms / p50_ms:.3f} exceeds {noise_limit:.3f} "
            f"(IQR {iqr_ms:.3f} ms, p50 {p50_ms:.3f} ms). "
            "This is non-blocking; consider more timed runs or a quieter CI host."
        )

    return GateReport(
        candidate=candidate_metrics,
        baseline=baseline_metrics,
        drift=drift_metrics,
        checks=checks,
        warnings=warnings,
        passed=all(check.status != "FAIL" for check in checks),
    )
