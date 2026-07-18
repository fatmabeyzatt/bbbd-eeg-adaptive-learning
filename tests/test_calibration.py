"""Synthetic tests for leakage-safe probability calibration primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.calibration import (
    apply_calibrator,
    choose_method,
    expected_calibration_error,
    fit_calibrator,
    participant_macro_probability_metrics,
    probability_metrics,
    sigmoid_input,
)
from bbbd_eeg.config import load_config
from bbbd_eeg.modeling import compute_participant_condition_weights


def _settings() -> dict:
    return load_config()["calibration_pilot"]


def _metadata(participants: int = 4, repeats: int = 2) -> pd.DataFrame:
    rows = []
    for participant in range(participants):
        for condition in ("attentive", "distracted_dual_task"):
            for _ in range(repeats + participant):
                rows.append({
                    "participant_key": f"p{participant}",
                    "condition": condition,
                })
    return pd.DataFrame(rows)


def test_identity_is_valid_for_probability_models_but_rejected_for_svm() -> None:
    metadata = _metadata()
    y = (metadata["condition"] == "distracted_dual_task").to_numpy(np.int8)
    scores = np.where(y == 1, 0.8, 0.2)
    calibrator = fit_calibrator(
        "logistic_regression", "IDENTITY", scores, y, metadata, _settings()
    )
    assert np.array_equal(apply_calibrator(calibrator, scores, _settings()), scores)
    with pytest.raises(ValueError, match="geçersiz"):
        fit_calibrator("linear_svm", "IDENTITY", scores, y, metadata, _settings())


def test_svm_decision_score_is_not_accepted_as_identity_probability() -> None:
    metadata = _metadata()
    y = (metadata["condition"] == "distracted_dual_task").to_numpy(np.int8)
    with pytest.raises(ValueError):
        fit_calibrator(
            "linear_svm", "IDENTITY", np.where(y == 1, 2.0, -2.0),
            y, metadata, _settings(),
        )


def test_sigmoid_input_uses_probability_logit_and_raw_svm_score() -> None:
    probability = np.array([0.0, 0.25, 1.0])
    transformed = sigmoid_input("logistic_regression", probability, epsilon=1.0e-6)
    assert np.isfinite(transformed).all()
    assert transformed[1] == pytest.approx(np.log(0.25 / 0.75))
    decision = np.array([-3.0, 0.0, 2.0])
    assert np.array_equal(
        sigmoid_input("linear_svm", decision, epsilon=1.0e-6), decision
    )


def test_isotonic_clips_out_of_bounds_scores() -> None:
    metadata = _metadata(participants=5)
    y = (metadata["condition"] == "distracted_dual_task").to_numpy(np.int8)
    scores = np.linspace(-2, 2, len(y)) + y
    calibrator = fit_calibrator(
        "linear_svm", "ISOTONIC", scores, y, metadata, _settings()
    )
    result = apply_calibrator(calibrator, np.array([-100.0, 100.0]), _settings())
    assert np.isfinite(result).all()
    assert np.all((result >= 0) & (result <= 1))


def test_participant_condition_weights_are_equal_positive_and_mean_one() -> None:
    metadata = _metadata(participants=5, repeats=1)
    weights = compute_participant_condition_weights(metadata)
    totals = pd.DataFrame({
        "participant_key": metadata["participant_key"],
        "condition": metadata["condition"],
        "weight": weights,
    }).groupby(["participant_key", "condition"])["weight"].sum()
    assert np.allclose(totals, totals.iloc[0])
    assert weights.mean() == pytest.approx(1.0)
    assert np.all(weights > 0)


def test_participant_macro_brier_does_not_equal_window_pooled_when_sizes_differ() -> None:
    metadata = pd.DataFrame({
        "participant_key": ["small", "small"] + ["large"] * 20,
    })
    y = np.array([0, 1] + [0, 1] * 10, dtype=np.int8)
    probability = np.array([0.9, 0.1] + [0.1, 0.9] * 10)
    metrics = participant_macro_probability_metrics(
        metadata, y, probability, epsilon=1.0e-6, ece_bins=10
    )
    assert metrics["participant_macro_brier"] != pytest.approx(metrics["pooled_brier"])
    assert metrics["participant_count"] == 2


def test_method_tie_break_prefers_log_loss_then_std_then_simplicity() -> None:
    base = {
        "participant_macro_brier": 0.1,
        "participant_macro_log_loss": 0.4,
        "participant_brier_std": 0.02,
    }
    summaries = [
        {**base, "method_id": "ISOTONIC", "complexity_rank": 2},
        {**base, "method_id": "SIGMOID", "complexity_rank": 1},
        {**base, "method_id": "IDENTITY", "complexity_rank": 0},
    ]
    assert choose_method(summaries, tolerance=1.0e-6)["method_id"] == "IDENTITY"
    summaries[2]["participant_macro_log_loss"] = 0.5
    assert choose_method(summaries, tolerance=1.0e-6)["method_id"] == "SIGMOID"


def test_pooled_brier_cannot_override_participant_macro_selection() -> None:
    summaries = [
        {
            "method_id": "IDENTITY", "complexity_rank": 0,
            "participant_macro_brier": 0.10, "participant_macro_log_loss": 0.5,
            "participant_brier_std": 0.03, "pooled_brier": 0.30,
        },
        {
            "method_id": "SIGMOID", "complexity_rank": 1,
            "participant_macro_brier": 0.20, "participant_macro_log_loss": 0.4,
            "participant_brier_std": 0.02, "pooled_brier": 0.05,
        },
    ]
    assert choose_method(summaries, tolerance=1.0e-6)["method_id"] == "IDENTITY"


def test_ece_boundary_behavior_is_deterministic() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    probability = np.array([0.0, 0.1, 0.9, 1.0])
    first = expected_calibration_error(y, probability, bins=10)
    second = expected_calibration_error(y, probability, bins=10)
    assert first == second
    assert first == pytest.approx(0.05)


def test_probability_metrics_reject_nan_inf_and_out_of_range() -> None:
    y = np.array([0, 1], dtype=np.int8)
    with pytest.raises(ValueError, match="sonlu"):
        probability_metrics(y, np.array([np.nan, 0.5]), epsilon=1.0e-6, ece_bins=10)
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        probability_metrics(y, np.array([-0.1, 1.1]), epsilon=1.0e-6, ece_bins=10)


def test_sigmoid_fit_and_predictions_are_deterministic() -> None:
    metadata = _metadata(participants=6)
    y = (metadata["condition"] == "distracted_dual_task").to_numpy(np.int8)
    scores = np.linspace(0.05, 0.95, len(y))
    first = fit_calibrator(
        "random_forest", "SIGMOID", scores, y, metadata, _settings()
    )
    second = fit_calibrator(
        "random_forest", "SIGMOID", scores, y, metadata, _settings()
    )
    assert np.array_equal(
        apply_calibrator(first, scores, _settings()),
        apply_calibrator(second, scores, _settings()),
    )
