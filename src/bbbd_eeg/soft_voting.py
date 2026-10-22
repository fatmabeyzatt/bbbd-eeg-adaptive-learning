"""Deterministic soft-voting primitives for aligned calibrated probabilities."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from bbbd_eeg.calibration import (
    participant_macro_probability_metrics,
    probability_metrics,
)
from bbbd_eeg.calibration_pilot import _recording_metrics
from bbbd_eeg.full_nested_evaluation import MODEL_ORDER


MODEL_PROBABILITY_COLUMNS = {
    "logistic_regression": "p_lr",
    "linear_svm": "p_svm",
    "random_forest": "p_rf",
}
WEIGHT_SELECTION_COLUMNS = (
    "outer_fold", "weight_id", "w_lr", "w_svm", "w_rf",
    "participant_count", "participant_macro_brier",
    "participant_macro_log_loss", "participant_macro_ece",
    "participant_brier_std", "pooled_brier", "pooled_log_loss",
    "pooled_ece", "roc_auc", "balanced_accuracy", "macro_f1", "mcc",
    "uniform_distance",
)


def generate_weight_candidates(denominator: int = 10) -> list[dict[str, Any]]:
    """Return the integer simplex grid plus the exact 1/3 uniform candidate."""
    if denominator <= 0:
        raise ValueError("Weight grid denominator pozitif olmalıdır.")
    triples = [
        (lr, svm, denominator - lr - svm)
        for lr in range(denominator + 1)
        for svm in range(denominator - lr + 1)
    ]
    candidates = [
        {
            "weight_id": f"SVW{index:03d}",
            "w_lr": lr / denominator,
            "w_svm": svm / denominator,
            "w_rf": rf / denominator,
            "is_exact_uniform": False,
        }
        for index, (lr, svm, rf) in enumerate(triples)
    ]
    candidates.append({
        "weight_id": f"SVW{len(candidates):03d}",
        "w_lr": 1.0 / 3.0,
        "w_svm": 1.0 / 3.0,
        "w_rf": 1.0 / 3.0,
        "is_exact_uniform": True,
    })
    validate_weight_candidates(candidates)
    return candidates


def validate_weight_candidates(candidates: Iterable[dict[str, Any]]) -> None:
    rows = list(candidates)
    if not rows:
        raise ValueError("En az bir soft-voting ağırlık adayı gerekir.")
    ids = [str(row["weight_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Soft-voting weight_id değerleri benzersiz olmalıdır.")
    vectors: list[tuple[float, float, float]] = []
    for row in rows:
        vector = tuple(float(row[name]) for name in ("w_lr", "w_svm", "w_rf"))
        if not np.isfinite(vector).all() or min(vector) < 0:
            raise ValueError("Soft-voting ağırlıkları sonlu ve non-negative olmalıdır.")
        if not np.isclose(sum(vector), 1.0, rtol=0.0, atol=1.0e-15):
            raise ValueError("Soft-voting ağırlıklarının toplamı 1 olmalıdır.")
        vectors.append(vector)
    if len(set(vectors)) != len(vectors):
        raise ValueError("Soft-voting ağırlık adayları benzersiz olmalıdır.")


def align_model_predictions(
    frame: pd.DataFrame,
    *,
    value_column: str,
    key_columns: list[str],
    metadata_columns: list[str],
) -> pd.DataFrame:
    """Align exactly one row per model and canonical key, rejecting disagreements."""
    required = set(key_columns + metadata_columns + ["model_name", value_column])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Model prediction sütunları eksik: " + ", ".join(missing))
    data = frame.loc[:, list(required)].copy()
    if data.duplicated(key_columns + ["model_name"]).any():
        raise ValueError("Duplicate model/window prediction anahtarı bulundu.")
    if set(data["model_name"].astype(str)) != set(MODEL_ORDER):
        raise ValueError("Model prediction kapsamı LR/SVM/RF ile uyuşmuyor.")
    grouped = data.groupby(key_columns, sort=False, dropna=False)
    counts = grouped["model_name"].nunique()
    if not (counts == len(MODEL_ORDER)).all():
        raise ValueError("Eksik model/window prediction anahtarı bulundu.")
    for column in metadata_columns:
        if (grouped[column].nunique(dropna=False) != 1).any():
            raise ValueError(f"Model prediction metadata uyuşmazlığı: {column}")
    numeric = pd.to_numeric(data[value_column], errors="coerce").to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Model olasılık/skor değerlerinde NaN/Inf bulundu.")
    ordered = data.sort_values(key_columns + ["model_name"], kind="mergesort")
    metadata = ordered.drop_duplicates(key_columns, keep="first")[
        key_columns + metadata_columns
    ]
    wide = ordered.pivot(index=key_columns, columns="model_name", values=value_column)
    wide = wide.reset_index().rename(columns=MODEL_PROBABILITY_COLUMNS)
    result = metadata.merge(wide, on=key_columns, how="left", validate="one_to_one")
    expected = list(MODEL_PROBABILITY_COLUMNS.values())
    if result[expected].isna().any().any():
        raise ValueError("Model/window hizalamasında eksik olasılık bulundu.")
    return result.sort_values(key_columns, kind="mergesort").reset_index(drop=True)


def ensemble_probability(
    aligned: pd.DataFrame, weights: dict[str, Any]
) -> np.ndarray:
    values = aligned[["p_lr", "p_svm", "p_rf"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Bileşen olasılıkları sonlu ve [0,1] aralığında olmalıdır.")
    vector = np.asarray(
        [weights["w_lr"], weights["w_svm"], weights["w_rf"]], dtype=np.float64
    )
    if not np.isfinite(vector).all() or np.any(vector < 0):
        raise ValueError("Ensemble ağırlıkları sonlu ve non-negative olmalıdır.")
    if not np.isclose(vector.sum(), 1.0, rtol=0.0, atol=1.0e-15):
        raise ValueError("Ensemble ağırlık toplamı 1 olmalıdır.")
    result = values @ vector
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise RuntimeError("Ensemble olasılığı sonlu [0,1] aralığında değil.")
    return result


def evaluate_weight_candidates(
    aligned: pd.DataFrame,
    candidates: list[dict[str, Any]],
    *,
    outer_fold: int,
    epsilon: float,
    ece_bins: int,
) -> list[dict[str, Any]]:
    validate_weight_candidates(candidates)
    labels = aligned["y_true"].to_numpy(np.int8)
    rows: list[dict[str, Any]] = []
    uniform = np.full(3, 1.0 / 3.0)
    for candidate in candidates:
        probability = ensemble_probability(aligned, candidate)
        participant = participant_macro_probability_metrics(
            aligned, labels, probability, epsilon=epsilon, ece_bins=ece_bins
        )
        pooled = probability_metrics(
            labels, probability, epsilon=epsilon, ece_bins=ece_bins
        )
        vector = np.asarray(
            [candidate["w_lr"], candidate["w_svm"], candidate["w_rf"]], dtype=float
        )
        rows.append({
            "outer_fold": int(outer_fold),
            "weight_id": str(candidate["weight_id"]),
            "w_lr": float(vector[0]), "w_svm": float(vector[1]),
            "w_rf": float(vector[2]),
            **participant,
            "balanced_accuracy": pooled["balanced_accuracy"],
            "macro_f1": pooled["macro_f1"], "mcc": pooled["mcc"],
            "uniform_distance": float(np.linalg.norm(vector - uniform)),
        })
    return rows


def choose_weight(
    rows: list[dict[str, Any]], *, tolerance: float
) -> dict[str, Any]:
    """Use participant-macro Brier first and the preregistered tie-break only."""
    if not rows or tolerance < 0:
        raise ValueError("Weight seçimi aday ve non-negative tolerans gerektirir.")
    best = rows[0]
    for candidate in rows[1:]:
        delta = float(candidate["participant_macro_brier"]) - float(
            best["participant_macro_brier"]
        )
        if delta < -tolerance:
            best = candidate
        elif abs(delta) <= tolerance:
            candidate_key = (
                float(candidate["participant_macro_log_loss"]),
                float(candidate["participant_brier_std"]),
                float(candidate["participant_macro_ece"]),
                float(candidate["uniform_distance"]),
                str(candidate["weight_id"]),
            )
            best_key = (
                float(best["participant_macro_log_loss"]),
                float(best["participant_brier_std"]),
                float(best["participant_macro_ece"]),
                float(best["uniform_distance"]),
                str(best["weight_id"]),
            )
            if candidate_key < best_key:
                best = candidate
    return dict(best)


def probability_metric_row(
    rows: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    epsilon: float,
    ece_bins: int,
) -> dict[str, float]:
    labels = rows["y_true"].to_numpy(np.int8)
    window = probability_metrics(
        labels, probabilities, epsilon=epsilon, ece_bins=ece_bins
    )
    recording = _recording_metrics(
        rows, probabilities, score_type="probability",
        epsilon=epsilon, ece_bins=ece_bins,
    )
    return {
        "brier": window["brier"], "log_loss": window["log_loss"],
        "ece": window["ece"], "roc_auc": window["roc_auc"],
        "balanced_accuracy": window["balanced_accuracy"],
        "macro_f1": window["macro_f1"], "mcc": window["mcc"],
        "recording_brier": float(recording["brier"]),
        "recording_log_loss": float(recording["log_loss"]),
        "recording_ece": float(recording["ece"]),
        "recording_balanced_accuracy": float(recording["balanced_accuracy"]),
        "recording_roc_auc": float(recording["roc_auc"]),
    }
