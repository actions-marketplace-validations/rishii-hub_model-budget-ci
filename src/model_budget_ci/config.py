"""Load and validate model budget configuration from TOML."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class BudgetConfigError(Exception):
    """Raised when a budget configuration cannot be read or validated."""


class BudgetConfig(BaseModel):
    """Benchmark settings and optional thresholds for the budget gate."""

    model_config = ConfigDict(extra="forbid")

    warmup_runs: int = Field(default=5, ge=0)
    timed_runs: int = Field(default=30, gt=0)
    intra_op_num_threads: int = Field(default=1, gt=0)
    seed: int = 42
    timeout_seconds: float = Field(default=300.0, gt=0)

    max_file_size_mb: float | None = Field(default=None, ge=0)
    max_p50_ms: float | None = Field(default=None, ge=0)
    max_p95_ms: float | None = Field(default=None, ge=0)
    max_peak_rss_mb: float | None = Field(default=None, ge=0)

    max_size_regression_pct: float | None = Field(default=None, ge=0)
    max_p50_regression_pct: float | None = Field(default=None, ge=0)
    max_p95_regression_pct: float | None = Field(default=None, ge=0)
    max_rss_regression_pct: float | None = Field(default=None, ge=0)

    min_cosine_similarity: float | None = Field(default=None, ge=-1, le=1)
    max_l2_distance: float | None = Field(default=None, ge=0)
    max_kl_divergence: float | None = Field(default=None, ge=0)

    max_latency_iqr_ratio: float | None = Field(default=0.25, ge=0)


def load_budget_config(path: str | Path = "budget.toml") -> BudgetConfig:
    """Read a TOML budget file and return its validated configuration."""
    config_path = Path(path)
    try:
        raw_text = config_path.read_text(encoding="utf-8-sig")
        raw_config = tomllib.loads(raw_text)
    except FileNotFoundError as exc:
        raise BudgetConfigError(f"Budget config file not found: {config_path}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise BudgetConfigError(f"Invalid TOML in budget config {config_path}: {exc}") from exc
    except OSError as exc:
        raise BudgetConfigError(f"Could not read budget config {config_path}: {exc}") from exc

    try:
        return BudgetConfig.model_validate(raw_config)
    except ValidationError as exc:
        raise BudgetConfigError(f"Invalid budget config {config_path}:\n{exc}") from exc
