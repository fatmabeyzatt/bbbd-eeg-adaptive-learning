"""Group-disjoint probability calibration primitives for stored OOF scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from bbbd_eeg.modeling import compute_participant_condition_weights


METHOD_ORDER = ("IDENTITY", "SIGMOID", "ISOTONIC")
MODEL_METHODS = {
    "logistic_regression": ("IDENTITY", "SIGMOID", "ISOTONIC"),
    "linear_svm": ("SIGMOID", "ISOTONIC"),
    "random_forest": ("IDENTITY", "SIGMOID", "ISOTONIC"),
}
SCORE_TYPES = {
    "logistic_regression": "probability",
    "linear_svm": "decision_function",
    "random_forest": "probability",
}


@dataclass
class FittedCalibrator:
    """In-memory pilot calibrator; never serialized as a product model."""

    model_name: str
    method_id: str
    estimator: LogisticRegression | IsotonicRegression | None
    parameters: dict[str, Any]
    convergence_warning_count: int = 0


def _validated_vectors(
    scores: np.ndarray, y_true: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Calibration skorları tek boyutlu ve sonlu olmalıdır.")
    labels = None
    if y_true is not None:
        labels = np.asarray(y_true, dtype=np.int8)
        if labels.shape != values.shape or not set(np.unique(labels)).issubset({0, 1}):
            raise ValueError("Calibration etiketleri skorlarla hizalı ve ikili olmalıdır.")
    return values, labels


def sigmoid_input(
    model_name: str, scores: np.ndarray, *, epsilon: float
) -> np.ndarray:
    """Use probability logit for LR/RF and raw decision score for Linear SVM."""
    values, _ = _validated_vectors(scores)
    if not 0 < epsilon < 0.5:
        raise ValueError("Metric clipping epsilon (0, 0.5) aralığında olmalıdır.")
    if model_name == "linear_svm":
        return values.copy()
    if model_name not in ("logistic_regression", "random_forest"):
        raise ValueError(f"Bilinmeyen model: {model_name}")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("LR/RF ham skorları [0,1] olasılık aralığında olmalıdır.")
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, *, bins: int = 10
) -> float:
    """Equal-width ECE; zero enters bin 0 and one enters the last bin."""
    probabilities, labels = _validated_vectors(probabilities, y_true)
    assert labels is not None
    if bins <= 0 or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("ECE sonlu [0,1] olasılıkları ve pozitif bin sayısı gerektirir.")
    indices = np.minimum((probabilities * bins).astype(np.int64), bins - 1)
    result = 0.0
    for index in range(bins):
        mask = indices == index
        if mask.any():
            result += float(mask.mean()) * abs(
                float(probabilities[mask].mean()) - float(labels[mask].mean())
            )
    return float(result)


def probability_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    epsilon: float,
    ece_bins: int,
) -> dict[str, float]:
    probabilities, labels = _validated_vectors(probabilities, y_true)
    assert labels is not None
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Probability metrikleri iki sınıf gerektirir.")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Kalibre olasılıklar [0,1] aralığında olmalıdır.")
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    predicted = (probabilities >= 0.5).astype(np.int8)
    return {
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "ece": expected_calibration_error(labels, probabilities, bins=ece_bins),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
    }


def participant_macro_probability_metrics(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    epsilon: float,
    ece_bins: int,
) -> dict[str, float]:
    """Average participant-specific proper scores so window count cannot dominate."""
    probabilities, labels = _validated_vectors(probabilities, y_true)
    assert labels is not None
    if len(metadata) != len(labels) or "participant_key" not in metadata:
        raise ValueError("Participant-macro metrik için hizalı participant_key gerekir.")
    rows: list[dict[str, float]] = []
    participants = metadata["participant_key"].astype(str).to_numpy()
    for participant in sorted(set(participants)):
        mask = participants == participant
        rows.append(probability_metrics(
            labels[mask], probabilities[mask], epsilon=epsilon, ece_bins=ece_bins
        ))
    frame = pd.DataFrame(rows)
    pooled = probability_metrics(
        labels, probabilities, epsilon=epsilon, ece_bins=ece_bins
    )
    return {
        "participant_macro_brier": float(frame["brier"].mean()),
        "participant_macro_log_loss": float(frame["log_loss"].mean()),
        "participant_macro_ece": float(frame["ece"].mean()),
        "participant_brier_std": float(frame["brier"].std(ddof=0)),
        "pooled_brier": pooled["brier"],
        "pooled_log_loss": pooled["log_loss"],
        "pooled_ece": pooled["ece"],
        "roc_auc": pooled["roc_auc"],
        "participant_count": int(len(frame)),
    }


def fit_calibrator(
    model_name: str,
    method_id: str,
    scores: np.ndarray,
    y_true: np.ndarray,
    metadata: pd.DataFrame,
    settings: dict[str, Any],
) -> FittedCalibrator:
    values, labels = _validated_vectors(scores, y_true)
    assert labels is not None
    allowed = MODEL_METHODS.get(model_name)
    if allowed is None or method_id not in allowed:
        raise ValueError(f"{model_name} için geçersiz calibration yöntemi: {method_id}")
    if len(metadata) != len(values):
        raise ValueError("Calibration metadata/skor uzunluğu uyuşmuyor.")
    epsilon = float(settings["metric_clipping_epsilon"])
    if method_id == "IDENTITY":
        if SCORE_TYPES[model_name] != "probability" or np.any((values < 0) | (values > 1)):
            raise ValueError("IDENTITY yalnız [0,1] LR/RF olasılıklarında geçerlidir.")
        return FittedCalibrator(
            model_name, method_id, None,
            {"identity": True, "training_row_count": 0, "training_participant_count": 0},
        )

    weights = compute_participant_condition_weights(metadata)
    x = sigmoid_input(model_name, values, epsilon=epsilon)
    if method_id == "SIGMOID":
        sigmoid = settings["sigmoid"]
        estimator = LogisticRegression(
            C=float(sigmoid["C"]), solver=str(sigmoid["solver"]),
            max_iter=int(sigmoid["max_iter"]), class_weight=sigmoid["class_weight"],
            random_state=int(sigmoid["random_state"]),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(x.reshape(-1, 1), labels, sample_weight=weights)
        convergence = [
            item for item in caught if issubclass(item.category, ConvergenceWarning)
        ]
        return FittedCalibrator(
            model_name, method_id, estimator,
            {
                "coefficient": float(estimator.coef_[0, 0]),
                "intercept": float(estimator.intercept_[0]),
                "converged_without_warning": not convergence,
                "training_row_count": int(len(values)),
                "training_participant_count": int(metadata["participant_key"].nunique()),
            },
            len(convergence),
        )

    order = np.argsort(x, kind="mergesort")
    estimator = IsotonicRegression(out_of_bounds="clip")
    estimator.fit(x[order], labels[order], sample_weight=weights[order])
    thresholds = np.asarray(estimator.X_thresholds_, dtype=float)
    outputs = np.asarray(estimator.y_thresholds_, dtype=float)
    return FittedCalibrator(
        model_name, method_id, estimator,
        {
            "threshold_count": int(len(thresholds)),
            "input_min": float(x.min()),
            "input_max": float(x.max()),
            "output_min": float(outputs.min()),
            "output_max": float(outputs.max()),
            "degenerate_input": bool(np.unique(x).size == 1),
            "training_row_count": int(len(values)),
            "training_participant_count": int(metadata["participant_key"].nunique()),
        },
    )


def apply_calibrator(
    calibrator: FittedCalibrator,
    scores: np.ndarray,
    settings: dict[str, Any],
) -> np.ndarray:
    values, _ = _validated_vectors(scores)
    if calibrator.method_id == "IDENTITY":
        probabilities = values.copy()
    else:
        x = sigmoid_input(
            calibrator.model_name, values,
            epsilon=float(settings["metric_clipping_epsilon"]),
        )
        if calibrator.method_id == "SIGMOID":
            assert isinstance(calibrator.estimator, LogisticRegression)
            probabilities = calibrator.estimator.predict_proba(x.reshape(-1, 1))[:, 1]
        else:
            assert isinstance(calibrator.estimator, IsotonicRegression)
            probabilities = calibrator.estimator.predict(x)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != values.shape or not np.isfinite(probabilities).all():
        raise RuntimeError("Kalibratör sonlu ve hizalı olasılık üretmedi.")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise RuntimeError("Kalibratör [0,1] dışında değer üretti.")
    return probabilities


def choose_method(
    summaries: list[dict[str, Any]], *, tolerance: float
) -> dict[str, Any]:
    """Apply the preregistered proper-score and simplicity tie-break."""
    if not summaries:
        raise ValueError("Calibration yöntemi seçimi için aday özeti gerekir.")
    best = summaries[0]
    for candidate in summaries[1:]:
        delta = float(candidate["participant_macro_brier"]) - float(
            best["participant_macro_brier"]
        )
        if delta < -tolerance:
            best = candidate
        elif abs(delta) <= tolerance:
            candidate_key = (
                float(candidate["participant_macro_log_loss"]),
                float(candidate["participant_brier_std"]),
                int(candidate["complexity_rank"]),
                str(candidate["method_id"]),
            )
            best_key = (
                float(best["participant_macro_log_loss"]),
                float(best["participant_brier_std"]),
                int(best["complexity_rank"]),
                str(best["method_id"]),
            )
            if candidate_key < best_key:
                best = candidate
    return dict(best)

