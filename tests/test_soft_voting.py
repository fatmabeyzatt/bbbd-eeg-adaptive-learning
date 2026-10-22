from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.soft_voting import (
    align_model_predictions,
    choose_weight,
    ensemble_probability,
    generate_weight_candidates,
)


def test_weight_grid_has_66_simplex_plus_exact_uniform() -> None:
    rows = generate_weight_candidates()
    assert len(rows) == 67
    assert sum(row["is_exact_uniform"] for row in rows) == 1
    assert len({row["weight_id"] for row in rows}) == 67
    vectors = {(row["w_lr"], row["w_svm"], row["w_rf"]) for row in rows}
    assert len(vectors) == 67
    assert {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)} <= vectors
    assert (1 / 3, 1 / 3, 1 / 3) in vectors
    assert all(np.isfinite(vector).all() and min(vector) >= 0 for vector in vectors)
    assert all(np.isclose(sum(vector), 1.0) for vector in vectors)


def test_weight_grid_and_ids_are_deterministic() -> None:
    assert generate_weight_candidates() == generate_weight_candidates()
    assert [row["weight_id"] for row in generate_weight_candidates()] == [
        f"SVW{i:03d}" for i in range(67)
    ]


def _long_predictions() -> pd.DataFrame:
    rows = []
    for key, label, participant, condition in (
        ("w0", 0, "p0", "attentive"),
        ("w1", 1, "p1", "distracted_dual_task"),
    ):
        for model, value in (
            ("logistic_regression", 0.2 + 0.5 * label),
            ("linear_svm", 0.3 + 0.4 * label),
            ("random_forest", 0.4 + 0.2 * label),
        ):
            rows.append({
                "window_id": key, "participant_key": participant,
                "recording_key": f"r-{key}", "condition": condition,
                "inner_fold": label, "y_true": label,
                "model_name": model, "probability": value,
            })
    return pd.DataFrame(rows)


def test_canonical_alignment_and_ensemble_probability() -> None:
    aligned = align_model_predictions(
        _long_predictions(), value_column="probability", key_columns=["window_id"],
        metadata_columns=[
            "participant_key", "recording_key", "condition", "inner_fold", "y_true"
        ],
    )
    probability = ensemble_probability(
        aligned, {"w_lr": 0.2, "w_svm": 0.3, "w_rf": 0.5}
    )
    expected = aligned[["p_lr", "p_svm", "p_rf"]].to_numpy() @ np.array([0.2, 0.3, 0.5])
    np.testing.assert_allclose(probability, expected)


@pytest.mark.parametrize("mutation,match", [
    ("duplicate", "Duplicate"),
    ("missing", "Eksik"),
    ("label", "metadata"),
    ("participant", "metadata"),
    ("condition", "metadata"),
])
def test_alignment_rejects_duplicate_missing_or_metadata_mismatch(
    mutation: str, match: str
) -> None:
    frame = _long_predictions()
    if mutation == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif mutation == "missing":
        frame = frame.drop(index=0)
    else:
        row = frame.index[(frame["window_id"] == "w0") & (frame["model_name"] == "linear_svm")][0]
        column = "y_true" if mutation == "label" else mutation + "_key" if mutation == "participant" else mutation
        frame.loc[row, column] = 1 if mutation == "label" else "changed"
    with pytest.raises(ValueError, match=match):
        align_model_predictions(
            frame, value_column="probability", key_columns=["window_id"],
            metadata_columns=[
                "participant_key", "recording_key", "condition", "inner_fold", "y_true"
            ],
        )


def test_probability_range_and_nan_are_rejected() -> None:
    aligned = align_model_predictions(
        _long_predictions(), value_column="probability", key_columns=["window_id"],
        metadata_columns=["participant_key", "recording_key", "condition", "inner_fold", "y_true"],
    )
    aligned.loc[0, "p_lr"] = np.nan
    with pytest.raises(ValueError, match="NaN|sonlu"):
        ensemble_probability(aligned, {"w_lr": 1.0, "w_svm": 0.0, "w_rf": 0.0})


def _candidate(weight_id: str, brier: float, **overrides: float) -> dict:
    row = {
        "weight_id": weight_id, "participant_macro_brier": brier,
        "participant_macro_log_loss": 0.7, "participant_brier_std": 0.1,
        "participant_macro_ece": 0.05, "uniform_distance": 0.2,
        "pooled_brier": 0.2,
    }
    row.update(overrides)
    return row


def test_selection_uses_participant_macro_brier_not_pooled_brier() -> None:
    preferred = _candidate("A", 0.20, pooled_brier=0.40)
    pooled_preferred = _candidate("B", 0.21, pooled_brier=0.10)
    assert choose_weight([preferred, pooled_preferred], tolerance=1.0e-6)["weight_id"] == "A"


def test_tie_break_order_is_deterministic() -> None:
    base = _candidate("Z", 0.2)
    log_loss = _candidate("A", 0.2, participant_macro_log_loss=0.69)
    assert choose_weight([base, log_loss], tolerance=1.0e-6)["weight_id"] == "A"
    std = _candidate("B", 0.2, participant_brier_std=0.09)
    assert choose_weight([base, std], tolerance=1.0e-6)["weight_id"] == "B"
    ece = _candidate("C", 0.2, participant_macro_ece=0.04)
    assert choose_weight([base, ece], tolerance=1.0e-6)["weight_id"] == "C"
    distance = _candidate("D", 0.2, uniform_distance=0.1)
    assert choose_weight([base, distance], tolerance=1.0e-6)["weight_id"] == "D"
    lexical = _candidate("A", 0.2)
    assert choose_weight([base, lexical], tolerance=1.0e-6)["weight_id"] == "A"
