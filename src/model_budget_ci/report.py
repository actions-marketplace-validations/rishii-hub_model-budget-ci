"""Deterministic JSON and GitHub Markdown renderers for gate reports."""

from __future__ import annotations

import json
from typing import Any

from model_budget_ci.gate import GateReport

_CORE_ROWS = (
    ("file_size_mb", "File size (MiB)", "MiB", "size_regression_pct"),
    ("p50_ms", "p50 latency (ms)", "ms", "p50_regression_pct"),
    ("p95_ms", "p95 latency (ms)", "ms", "p95_regression_pct"),
    ("peak_rss_mb", "Peak RSS (MiB)", "MiB", "rss_regression_pct"),
)


def render_json(report: GateReport) -> str:
    """Serialize a gate report as stable, indented, standards-compliant JSON."""
    return json.dumps(
        report.to_dict(),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.6g}"
    return _cell(value)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any] | None, metric: str) -> str:
    if baseline is None or metric not in baseline:
        return "—"
    before = float(baseline[metric])
    after = float(candidate[metric])
    if before == 0:
        return "0.000%" if after == 0 else "n/a"
    return f"{(after - before) / before * 100:+.3f}%"


def _combined_status(statuses: list[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "PASS" in statuses:
        return "PASS"
    if "SKIP" in statuses:
        return "SKIP"
    return "—"


def _drift_label(metric: str) -> str:
    for prefix in ("cosine_similarity", "l2_distance", "kl_divergence"):
        if metric == prefix:
            return prefix.replace("_", " ").capitalize()
        marker = f"_{prefix}"
        if metric.startswith("output_") and metric.endswith(marker):
            index = metric[len("output_") : -len(marker)]
            return f"Output {index} {prefix.replace('_', ' ')}"
    return metric


def render_markdown(report: GateReport) -> str:
    """Render a gate report for a pull request or GitHub Actions job summary."""
    outcome = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Model Budget Gate: {outcome}",
        "",
        "| Metric | Baseline | Candidate | Delta | Budget | Status |",
        "| --- | ---: | ---: | ---: | --- | :---: |",
    ]

    for metric, label, unit, regression_metric in _CORE_ROWS:
        related = [
            check
            for check in report.checks
            if check.metric in {metric, regression_metric}
        ]
        budgets: list[str] = []
        for check in related:
            if check.threshold is None:
                continue
            if check.metric == metric:
                budgets.append(f"≤ {_number(check.threshold)} {unit}")
            else:
                budgets.append(f"regression ≤ {_number(check.threshold)}%")
        lines.append(
            "| "
            + " | ".join(
                (
                    label,
                    _number(report.baseline.get(metric)) if report.baseline else "—",
                    _number(report.candidate.get(metric)),
                    _delta(report.candidate, report.baseline, metric),
                    _cell("<br>".join(budgets)) if budgets else "—",
                    _combined_status([check.status for check in related]),
                )
            )
            + " |"
        )

    core_and_regression = {
        name for row in _CORE_ROWS for name in (row[0], row[3])
    }
    for check in report.checks:
        if check.metric in core_and_regression:
            continue
        operator = "≥" if check.metric.endswith("cosine_similarity") else "≤"
        budget = (
            f"{operator} {_number(check.threshold)}"
            if check.threshold is not None
            else "—"
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    _cell(_drift_label(check.metric)),
                    _number(check.baseline) if check.baseline not in (None, 0.0) else "—",
                    _number(check.actual),
                    "—",
                    budget,
                    check.status,
                )
            )
            + " |"
        )

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- ⚠️ {_cell(warning)}" for warning in report.warnings)

    lines.extend(
        [
            "",
            "---",
            (
                "**Metadata:** "
                f"`os={_cell(report.candidate.get('os', 'unknown'))}` · "
                f"`python_version={_cell(report.candidate.get('python_version', 'unknown'))}` · "
                "`onnxruntime_version="
                f"{_cell(report.candidate.get('onnxruntime_version', 'unknown'))}` · "
                "`intra_op_num_threads="
                f"{_cell(report.candidate.get('intra_op_num_threads', 'unknown'))}` · "
                f"`candidate sha256={_cell(report.candidate.get('sha256', 'unknown'))}`"
            ),
            "",
        ]
    )
    return "\n".join(lines)
