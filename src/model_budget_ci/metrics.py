"""Latency and output-drift metrics for model benchmarks."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def compute_latency_stats(samples_ms: Iterable[float] | np.ndarray) -> dict[str, float]:
    """Return median, 95th percentile, and interquartile latency in milliseconds."""
    raw_samples = samples_ms if isinstance(samples_ms, np.ndarray) else list(samples_ms)
    samples = np.asarray(raw_samples, dtype=np.float64)
    if samples.size == 0:
        raise ValueError("Latency samples must not be empty")

    q25_ms, p50_ms, q75_ms, p95_ms = np.percentile(samples, [25, 50, 75, 95])
    return {
        "p50_ms": float(p50_ms),
        "p95_ms": float(p95_ms),
        "iqr_ms": float(q75_ms - q25_ms),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute a stable softmax along the last axis and clip probability zeros."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / np.sum(exponentials, axis=-1, keepdims=True)
    return np.clip(probabilities, np.finfo(np.float64).eps, 1.0)


def compute_drift(
    baseline_output: np.ndarray,
    candidate_output: np.ndarray,
) -> dict[str, float]:
    """Measure cosine, L2, and mean KL drift between equally shaped arrays."""
    baseline = np.asarray(baseline_output, dtype=np.float64)
    candidate = np.asarray(candidate_output, dtype=np.float64)
    if baseline.shape != candidate.shape:
        raise ValueError(
            "Output shapes must match for drift metrics: "
            f"baseline {baseline.shape}, candidate {candidate.shape}"
        )
    if baseline.size == 0:
        raise ValueError("Output arrays must not be empty")
    if not np.all(np.isfinite(baseline)) or not np.all(np.isfinite(candidate)):
        raise ValueError("Output arrays must contain only finite values")

    baseline = np.atleast_1d(baseline)
    candidate = np.atleast_1d(candidate)
    baseline_flat = baseline.ravel()
    candidate_flat = candidate.ravel()

    baseline_norm = float(np.linalg.norm(baseline_flat))
    candidate_norm = float(np.linalg.norm(candidate_flat))
    baseline_is_zero = math.isclose(baseline_norm, 0.0, abs_tol=1e-12)
    candidate_is_zero = math.isclose(candidate_norm, 0.0, abs_tol=1e-12)
    if baseline_is_zero and candidate_is_zero:
        cosine_similarity = 1.0
    elif baseline_is_zero or candidate_is_zero:
        cosine_similarity = 0.0
    else:
        cosine_similarity = float(
            np.dot(baseline_flat, candidate_flat) / (baseline_norm * candidate_norm)
        )
        cosine_similarity = float(np.clip(cosine_similarity, -1.0, 1.0))

    l2_distance = float(np.linalg.norm(baseline_flat - candidate_flat))

    baseline_probabilities = _softmax(baseline)
    candidate_probabilities = _softmax(candidate)
    kl_per_distribution = np.sum(
        baseline_probabilities
        * (np.log(baseline_probabilities) - np.log(candidate_probabilities)),
        axis=-1,
    )
    kl_divergence = float(np.mean(kl_per_distribution))

    return {
        "cosine_similarity": cosine_similarity,
        "l2_distance": l2_distance,
        "kl_divergence": kl_divergence,
    }
