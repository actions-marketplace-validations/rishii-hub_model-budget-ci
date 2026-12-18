"""Tests for latency statistics and output-drift metrics."""

from __future__ import annotations

import numpy as np
import pytest

from model_budget_ci.metrics import compute_drift, compute_latency_stats


def test_compute_latency_stats() -> None:
    stats = compute_latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])

    assert stats["p50_ms"] == pytest.approx(3.0)
    assert stats["p95_ms"] == pytest.approx(4.8)
    assert stats["iqr_ms"] == pytest.approx(2.0)


def test_compute_latency_stats_rejects_empty_samples() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        compute_latency_stats([])


def test_identical_arrays_have_no_drift() -> None:
    baseline = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    drift = compute_drift(baseline, baseline.copy())

    assert drift["cosine_similarity"] == pytest.approx(1.0)
    assert drift["l2_distance"] == pytest.approx(0.0)
    assert drift["kl_divergence"] == pytest.approx(0.0)


def test_perturbed_arrays_measure_fp32_to_int8_like_drift() -> None:
    baseline = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]], dtype=np.float32)
    perturbation = np.array([[0.01, -0.02, 0.03], [-0.01, 0.02, 0.01]])
    candidate = baseline + perturbation

    drift = compute_drift(baseline, candidate)

    expected_cosine = np.sum(baseline * candidate) / (
        np.linalg.norm(baseline) * np.linalg.norm(candidate)
    )
    expected_l2 = np.linalg.norm(perturbation)
    assert drift["cosine_similarity"] == pytest.approx(expected_cosine)
    assert drift["cosine_similarity"] < 1.0
    assert drift["l2_distance"] == pytest.approx(expected_l2)
    assert drift["l2_distance"] > 0.0
    assert drift["kl_divergence"] > 0.0
    assert np.isfinite(drift["kl_divergence"])


def test_negative_logits_produce_finite_kl_divergence() -> None:
    baseline = np.array([[-1000.0, -1001.0, -1002.0], [-2.0, -3.0, -4.0]])

    drift = compute_drift(baseline, baseline.copy())

    assert drift["kl_divergence"] == pytest.approx(0.0)
    assert np.isfinite(drift["kl_divergence"])


def test_two_zero_vectors_have_safe_cosine_and_no_drift() -> None:
    zeros = np.zeros(4, dtype=np.float32)

    drift = compute_drift(zeros, zeros.copy())

    assert drift["cosine_similarity"] == pytest.approx(1.0)
    assert drift["l2_distance"] == pytest.approx(0.0)
    assert drift["kl_divergence"] == pytest.approx(0.0)


def test_one_zero_vector_has_zero_cosine_similarity() -> None:
    drift = compute_drift(np.zeros(2), np.array([1.0, 0.0]))

    assert drift["cosine_similarity"] == pytest.approx(0.0)
    assert drift["l2_distance"] == pytest.approx(1.0)
    assert np.isfinite(drift["kl_divergence"])


def test_shape_mismatch_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="shapes must match"):
        compute_drift(np.zeros((2, 3)), np.zeros((2, 4)))
