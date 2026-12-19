"""Tests for TOML budget configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_budget_ci.config import BudgetConfig, BudgetConfigError, load_budget_config


def write_config(tmp_path: Path, contents: str) -> Path:
    config_path = tmp_path / "budget.toml"
    config_path.write_text(contents, encoding="utf-8")
    return config_path


def test_load_budget_config_uses_defaults_for_empty_file(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, "")

    config = load_budget_config(config_path)

    assert config == BudgetConfig()
    assert config.warmup_runs == 5
    assert config.timed_runs == 30
    assert config.intra_op_num_threads == 1
    assert config.seed == 42
    assert config.timeout_seconds == 300.0
    assert config.max_latency_iqr_ratio == 0.25
    assert config.max_file_size_mb is None
    assert config.max_size_regression_pct is None
    assert config.min_cosine_similarity is None


def test_load_budget_config_reads_all_values(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        """
warmup_runs = 2
timed_runs = 12
intra_op_num_threads = 4
seed = 123
timeout_seconds = 60.0
max_file_size_mb = 100.5
max_p50_ms = 20.0
max_p95_ms = 35.5
max_peak_rss_mb = 512
max_size_regression_pct = 2.5
max_p50_regression_pct = 5.0
max_p95_regression_pct = 7.5
max_rss_regression_pct = 10.0
min_cosine_similarity = 0.99
max_l2_distance = 0.01
max_kl_divergence = 0.001
max_latency_iqr_ratio = 0.4
""",
    )

    config = load_budget_config(config_path)

    assert config.model_dump() == {
        "warmup_runs": 2,
        "timed_runs": 12,
        "intra_op_num_threads": 4,
        "seed": 123,
        "timeout_seconds": 60.0,
        "max_file_size_mb": 100.5,
        "max_p50_ms": 20.0,
        "max_p95_ms": 35.5,
        "max_peak_rss_mb": 512.0,
        "max_size_regression_pct": 2.5,
        "max_p50_regression_pct": 5.0,
        "max_p95_regression_pct": 7.5,
        "max_rss_regression_pct": 10.0,
        "min_cosine_similarity": 0.99,
        "max_l2_distance": 0.01,
        "max_kl_divergence": 0.001,
        "max_latency_iqr_ratio": 0.4,
    }


def test_load_budget_config_reports_missing_file(tmp_path: Path) -> None:
    config_path = tmp_path / "missing.toml"

    with pytest.raises(BudgetConfigError, match="not found") as exc_info:
        load_budget_config(config_path)

    assert str(config_path) in str(exc_info.value)


def test_load_budget_config_reports_malformed_toml(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, "timed_runs = [")

    with pytest.raises(BudgetConfigError, match="Invalid TOML") as exc_info:
        load_budget_config(config_path)

    assert str(config_path) in str(exc_info.value)


def test_load_budget_config_wraps_os_errors(tmp_path: Path) -> None:
    with pytest.raises(BudgetConfigError, match="Could not read") as exc_info:
        load_budget_config(tmp_path)

    assert str(tmp_path) in str(exc_info.value)


@pytest.mark.parametrize(
    ("contents", "field_name"),
    [
        ("warmup_runs = -1", "warmup_runs"),
        ("timed_runs = 0", "timed_runs"),
        ("intra_op_num_threads = 0", "intra_op_num_threads"),
        ("timeout_seconds = 0", "timeout_seconds"),
        ("timeout_seconds = -1.0", "timeout_seconds"),
        ("max_file_size_mb = -1", "max_file_size_mb"),
        ("max_size_regression_pct = -0.1", "max_size_regression_pct"),
        ("max_l2_distance = -0.1", "max_l2_distance"),
        ("max_kl_divergence = -0.1", "max_kl_divergence"),
        ("max_latency_iqr_ratio = -0.1", "max_latency_iqr_ratio"),
        ("min_cosine_similarity = 1.01", "min_cosine_similarity"),
        ("min_cosine_similarity = -1.01", "min_cosine_similarity"),
    ],
)
def test_load_budget_config_rejects_invalid_numbers(
    tmp_path: Path, contents: str, field_name: str
) -> None:
    config_path = write_config(tmp_path, contents)

    with pytest.raises(BudgetConfigError, match=field_name) as exc_info:
        load_budget_config(config_path)

    assert str(config_path) in str(exc_info.value)


def test_load_budget_config_rejects_unknown_keys(tmp_path: Path) -> None:
    config_path = write_config(tmp_path, "unknown_setting = 1")

    with pytest.raises(BudgetConfigError, match="unknown_setting") as exc_info:
        load_budget_config(config_path)

    assert "Extra inputs are not permitted" in str(exc_info.value)


def test_nonnegative_thresholds_accept_zero(tmp_path: Path) -> None:
    config_path = write_config(
        tmp_path,
        """
warmup_runs = 0
max_file_size_mb = 0
max_p50_ms = 0
max_p95_ms = 0
max_peak_rss_mb = 0
max_size_regression_pct = 0
max_p50_regression_pct = 0
max_p95_regression_pct = 0
max_rss_regression_pct = 0
max_l2_distance = 0
max_kl_divergence = 0
max_latency_iqr_ratio = 0
min_cosine_similarity = -1
""",
    )

    config = load_budget_config(config_path)

    assert config.warmup_runs == 0
    assert config.max_file_size_mb == 0
    assert config.max_latency_iqr_ratio == 0
    assert config.min_cosine_similarity == -1

def test_load_budget_config_accepts_utf8_bom(tmp_path: Path) -> None:
    config_path = tmp_path / "bom_budget.toml"
    config_path.write_bytes(b"\xef\xbb\xbfmax_file_size_mb = 5.0\nwarmup_runs = 2\n")
    config = load_budget_config(config_path)
    assert config.max_file_size_mb == 5.0
    assert config.warmup_runs == 2
