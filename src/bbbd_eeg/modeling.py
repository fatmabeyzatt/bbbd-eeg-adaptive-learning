"""Sızıntı güvenli temel model pipeline ve pilot metrik yardımcıları."""

from __future__ import annotations

from collections import Counter
import json
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


LABEL_MAPPING = {"attentive": 0, "distracted_dual_task": 1}
MODEL_ORDER = ("logistic_regression", "linear_svm", "random_forest")
SCORE_TYPES = {
    "logistic_regression": "probability",
    "linear_svm": "decision_function",
    "random_forest": "probability",
}


def validate_model_frame(frame: pd.DataFrame) -> None:
    """Metadata'nın X'e sızmasını önlemek için kaynak şemasını tam doğrular."""
    features = feature_names()
    expected = list(BENCHMARK_METADATA_COLUMNS) + features
    if list(frame.columns) != expected:
        missing = sorted(set(expected) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected))
        raise ValueError(f"Model kaynak şeması geçersiz: missing={missing}, extra={extra}")
    if len(features) != 65 or len(set(features)) != 65:
        raise ValueError("Model girdisi tam 65 benzersiz özellik içermelidir.")
    if frame["window_id"].astype(str).duplicated().any():
        raise ValueError("Model kaynağı duplicate window_id içeriyor.")
    if set(frame["condition"].astype(str)) != set(LABEL_MAPPING):
        raise ValueError("Model kaynağında beklenen iki koşul bulunmalıdır.")
    values = frame[features].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Model özellikleri NaN veya Inf içeremez; imputasyon uygulanmadı.")


def extract_features_and_labels(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    validate_model_frame(frame)
    features = feature_names()
    x = frame[features].to_numpy(dtype=np.float64, copy=True)
    y = frame["condition"].map(LABEL_MAPPING)
    if y.isna().any():
        raise ValueError("Bilinmeyen condition etiketi var.")
    if x.shape[1] != 65:
        raise ValueError("Model matrisi tam 65 özellik içermelidir.")
    return x, y.to_numpy(dtype=np.int8, copy=True)


def validate_participant_split(
    train_metadata: pd.DataFrame, test_metadata: pd.DataFrame
) -> dict[str, Any]:
    train_participants = set(train_metadata["participant_key"].astype(str))
    test_participants = set(test_metadata["participant_key"].astype(str))
    participant_overlap = sorted(train_participants & test_participants)
    train_windows = set(train_metadata["window_id"].astype(str))
    test_windows = set(test_metadata["window_id"].astype(str))
    window_overlap = train_windows & test_windows
    if participant_overlap:
        raise ValueError("Outer train/test participant sızıntısı: " + ", ".join(participant_overlap))
    if window_overlap:
        raise ValueError(f"Outer train/test window_id sızıntısı: {len(window_overlap)}")
    return {
        "participant_overlap_count": 0,
        "window_overlap_count": 0,
        "train_participant_count": len(train_participants),
        "test_participant_count": len(test_participants),
    }


def compute_participant_condition_weights(train_metadata: pd.DataFrame) -> np.ndarray:
    """Her training participant×condition grubuna eşit toplam katkı verir."""
    required = {"participant_key", "condition"}
    if not required <= set(train_metadata.columns):
        raise ValueError("Sample weight için participant_key ve condition gerekir.")
    if train_metadata.empty:
        raise ValueError("Sample weight için training verisi boş olamaz.")
    counts = train_metadata.groupby(["participant_key", "condition"], sort=True).size()
    participant_conditions = train_metadata.groupby("participant_key")["condition"].nunique()
    if not (participant_conditions == 2).all():
        missing = sorted(participant_conditions[participant_conditions != 2].index.astype(str))
        raise ValueError("Training katılımcısında iki koşul da yok: " + ", ".join(missing))
    raw = np.array(
        [1.0 / float(counts.loc[(participant, condition)])
         for participant, condition in zip(
             train_metadata["participant_key"], train_metadata["condition"], strict=True
         )],
        dtype=np.float64,
    )
    weights = raw / raw.mean()
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Sample weight değerleri pozitif ve sonlu olmalıdır.")
    totals = pd.DataFrame({
        "participant_key": train_metadata["participant_key"].to_numpy(),
        "condition": train_metadata["condition"].to_numpy(),
        "weight": weights,
    }).groupby(["participant_key", "condition"])["weight"].sum()
    if not np.allclose(totals.to_numpy(), totals.iloc[0], rtol=1e-12, atol=1e-12):
        raise RuntimeError("Participant-condition toplam sample weight değerleri eşit değil.")
    if not np.isclose(weights.mean(), 1.0, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Training sample weight ortalaması 1 değil.")
    return weights


def build_model_pipeline(
    model_name: str, settings: dict[str, Any], random_seed: int
) -> Pipeline:
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(settings["C"]), solver=str(settings["solver"]),
            max_iter=int(settings["max_iter"]), random_state=random_seed,
            class_weight=settings["class_weight"],
        )
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    if model_name == "linear_svm":
        estimator = LinearSVC(
            C=float(settings["C"]), dual=settings["dual"],
            max_iter=int(settings["max_iter"]), random_state=random_seed,
            class_weight=settings["class_weight"],
        )
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(settings["n_estimators"]),
            max_features=settings["max_features"],
            min_samples_leaf=int(settings["min_samples_leaf"]),
            class_weight=settings["class_weight"], random_state=random_seed,
            n_jobs=int(settings["n_jobs"]),
        )
        return Pipeline([("model", estimator)])
    raise ValueError(f"Bilinmeyen temel model: {model_name}")


def fit_pipeline(
    pipeline: Pipeline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
) -> list[str]:
    """Ağırlığı scaler'a değil yalnızca son estimator'ın fit metoduna iletir."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(x_train, y_train, model__sample_weight=sample_weight)
    return [str(item.message) for item in caught]


def convergence_status(warning_messages: list[str]) -> dict[str, Any]:
    convergence_messages = [
        message for message in warning_messages
        if "converge" in message.casefold() or "iteration" in message.casefold()
    ]
    return {
        "converged_without_warning": len(convergence_messages) == 0,
        "warning_count": len(warning_messages),
        "warnings": warning_messages or ["none"],
        "convergence_warnings": convergence_messages or ["none"],
    }


def validate_scaler_fit(
    model_name: str,
    pipeline: Pipeline,
    x_train: np.ndarray,
    full_feature_mean: np.ndarray,
) -> dict[str, Any]:
    if model_name == "random_forest":
        if "scaler" in pipeline.named_steps:
            raise RuntimeError("Random Forest pipeline scaler içermemelidir.")
        return {
            "scaler_applied": False,
            "matches_training_mean": True,
            "differs_from_full_data_mean": True,
        }
    scaler = pipeline.named_steps.get("scaler")
    if not isinstance(scaler, StandardScaler):
        raise RuntimeError("Lineer model pipeline StandardScaler içermelidir.")
    training_mean = np.mean(x_train, axis=0)
    matches = bool(np.allclose(scaler.mean_, training_mean, rtol=1e-12, atol=1e-15))
    differs = bool(not np.allclose(scaler.mean_, full_feature_mean, rtol=1e-14, atol=1e-18))
    if not matches:
        raise RuntimeError("StandardScaler training feature ortalamasıyla uyuşmuyor.")
    return {
        "scaler_applied": True,
        "matches_training_mean": matches,
        "differs_from_full_data_mean": differs,
    }


def predict_scores(
    model_name: str, pipeline: Pipeline, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str, float]:
    score_type = SCORE_TYPES[model_name]
    threshold = 0.0 if score_type == "decision_function" else 0.5
    if score_type == "decision_function":
        scores = np.asarray(pipeline.decision_function(x_test), dtype=float)
    else:
        scores = np.asarray(pipeline.predict_proba(x_test)[:, 1], dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Model skorları tek boyutlu ve sonlu olmalıdır.")
    predictions = (scores >= threshold).astype(np.int8)
    return predictions, scores, score_type, threshold


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    labels = sorted(set(np.asarray(y_true, dtype=int)))
    if labels != [0, 1]:
        raise ValueError("Pilot metrikleri için test verisinde iki sınıf gerekir.")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": json.dumps(matrix.tolist(), separators=(",", ":")),
    }


def recording_level_metrics(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    score_type: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if len(metadata) != len(y_true) or len(y_true) != len(scores):
        raise ValueError("Recording toplulaştırma uzunlukları uyuşmuyor.")
    frame = pd.DataFrame({
        "recording_key": metadata["recording_key"].astype(str).to_numpy(),
        "y_true": np.asarray(y_true, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })
    label_counts = frame.groupby("recording_key")["y_true"].nunique()
    if not (label_counts == 1).all():
        raise ValueError("Bir recording_key birden fazla gerçek etiket içeriyor.")
    grouped = frame.groupby("recording_key", sort=True).agg(
        y_true=("y_true", "first"), score=("score", "mean")
    ).reset_index()
    threshold = 0.0 if score_type == "decision_function" else 0.5
    grouped["y_pred"] = (grouped["score"] >= threshold).astype(np.int8)
    if set(grouped["y_true"]) != {0, 1}:
        raise ValueError("Recording-level ROC-AUC için iki sınıf gerekir.")
    metrics = {
        "recording_balanced_accuracy": float(
            balanced_accuracy_score(grouped["y_true"], grouped["y_pred"])
        ),
        "recording_roc_auc": float(roc_auc_score(grouped["y_true"], grouped["score"])),
        "recording_count": len(grouped),
        "recording_threshold": threshold,
    }
    return metrics, grouped
