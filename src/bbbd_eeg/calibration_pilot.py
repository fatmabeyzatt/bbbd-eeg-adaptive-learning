"""Atomic two-fold calibration pilot built only from stored group-disjoint scores."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

from bbbd_eeg.calibration import (
    MODEL_METHODS,
    SCORE_TYPES,
    apply_calibrator,
    choose_method,
    fit_calibrator,
    participant_macro_probability_metrics,
    probability_metrics,
)
from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_csv,
    atomic_json,
    csv_row_count,
    file_sha256,
    verify_checkpoint,
)
from bbbd_eeg.full_nested_evaluation import (
    MODEL_ORDER,
    build_run_signature,
    validate_fold_checkpoint_against_sources,
    verify_full_loso_complete,
)


CALIBRATION_FOLD_FILES = (
    "calibration_selection_results.csv",
    "selected_calibrators.json",
    "calibrated_outer_predictions.csv",
    "calibration_metrics.json",
)
SELECTION_COLUMNS = (
    "outer_fold", "model_name", "method_id", "calibration_validation_fold",
    "calibration_train_participant_count", "calibration_validation_participant_count",
    "calibration_train_row_count", "calibration_validation_row_count",
    "participant_overlap_count", "participant_count", "participant_macro_brier",
    "participant_macro_log_loss", "participant_macro_ece", "participant_brier_std",
    "pooled_brier", "pooled_log_loss", "pooled_ece", "roc_auc",
    "convergence_warning_count",
)
PREDICTION_COLUMNS = (
    "outer_fold", "participant_key", "experiment", "recording_key", "window_id",
    "y_true", "model_name", "selected_candidate_id", "raw_score", "raw_score_type",
    "calibration_method", "calibrated_probability", "calibrated_y_pred",
)
SELECTED_COLUMNS = (
    "outer_fold", "test_participant_key", "model_name", "method_id",
    "participant_macro_brier", "participant_macro_log_loss", "participant_macro_ece",
    "participant_brier_std", "pooled_brier", "pooled_log_loss", "pooled_ece",
    "roc_auc", "complexity_rank", "parameters_json",
)
METRIC_COLUMNS = (
    "outer_fold", "test_participant_key", "model_name", "selected_method",
    "raw_score_type", "raw_brier", "raw_log_loss", "raw_ece", "raw_roc_auc",
    "raw_window_balanced_accuracy", "raw_recording_balanced_accuracy",
    "calibrated_brier", "calibrated_log_loss", "calibrated_ece",
    "calibrated_roc_auc", "calibrated_window_balanced_accuracy",
    "calibrated_macro_f1", "calibrated_mcc", "calibrated_recording_brier",
    "calibrated_recording_log_loss", "calibrated_recording_ece",
    "calibrated_recording_balanced_accuracy", "calibrated_recording_roc_auc",
    "delta_brier", "delta_log_loss", "delta_ece", "delta_roc_auc",
    "delta_window_balanced_accuracy", "convergence_warning_count",
)


def calibration_config_sha256(settings: dict[str, Any]) -> str:
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def calibration_run_signature(settings: dict[str, Any]) -> str:
    payload = {
        "protocol_version": settings["protocol_version"],
        "full_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_config_sha256": calibration_config_sha256(settings),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def calibration_source_hashes(settings: dict[str, Any], fold: int) -> dict[str, str]:
    paths = {
        "features": settings["source_features"],
        "inner_manifest": settings["inner_manifest"],
        "full_loso_predictions": settings["full_loso_predictions"],
        "full_loso_complete": settings["full_loso_complete"],
        "source_fold_complete": (
            Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "complete.json"
        ),
    }
    actual = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        "features": settings["source_features_sha256"],
        "inner_manifest": settings["inner_manifest_sha256"],
        "full_loso_predictions": settings["full_loso_predictions_sha256"],
        "full_loso_complete": settings["full_loso_complete_sha256"],
    }
    mismatched = [name for name, digest in expected.items() if actual[name] != digest]
    if mismatched:
        raise ValueError("Calibration kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))
    return actual


def _fold_output_root(settings: dict[str, Any], fold: int) -> Path:
    return Path(settings["checkpoint_root"]) / f"fold_{fold:03d}"


def _load_verified_fold(
    config: dict[str, Any], fold: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, dict[str, str], str]:
    settings = config["calibration_pilot"]
    full_settings = config["full_loso"]
    nested_settings = config["nested_benchmark"]
    expected_signature = build_run_signature(full_settings, nested_settings)
    if expected_signature != settings["full_loso_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: calibration/full LOSO imzası")
    verify_full_loso_complete(full_settings, nested_settings)
    outer_manifest = pd.read_csv(full_settings["outer_manifest"])
    row = outer_manifest.loc[outer_manifest["outer_fold"] == fold]
    if len(row) != 1:
        raise ValueError(f"Outer fold bulunamadı: {fold}")
    test_participant = str(row.iloc[0]["test_participant_key"])
    source_folder = Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}"
    source_hashes = calibration_source_hashes(settings, fold)
    source_marker = json.loads((source_folder / "complete.json").read_text(encoding="utf-8"))
    verify_checkpoint(
        source_folder,
        expected_run_signature=expected_signature,
        expected_source_hashes=source_marker["source_hashes"],
    )
    validate_fold_checkpoint_against_sources(
        source_folder, fold=fold, test_participant_key=test_participant,
        source_features=settings["source_features"],
        inner_manifest=settings["inner_manifest"],
    )
    metadata = pd.read_csv(
        settings["source_features"],
        usecols=["window_id", "recording_key", "participant_key", "experiment", "condition"],
    )
    with np.load(source_folder / "selected_inner_oof_scores.npz", allow_pickle=False) as npz:
        oof = {name: npz[name].copy() for name in npz.files}
    indices = oof["source_row_index"].astype(np.int64)
    development = metadata.iloc[indices].reset_index(drop=True)
    if test_participant in set(development["participant_key"].astype(str)):
        raise RuntimeError("Outer test participant calibration OOF metadata'sına sızdı.")
    outer = pd.read_csv(source_folder / "outer_predictions.csv")
    full_outer = pd.read_csv(settings["full_loso_predictions"])
    full_outer = full_outer.loc[full_outer["outer_fold"] == fold].reset_index(drop=True)
    exact_columns = [column for column in outer.columns if column != "score"]
    pd.testing.assert_frame_equal(
        outer[exact_columns].reset_index(drop=True),
        full_outer[exact_columns],
        check_dtype=False,
        check_exact=True,
    )
    if not np.allclose(
        outer["score"].to_numpy(float), full_outer["score"].to_numpy(float),
        rtol=1.0e-15, atol=1.0e-15,
    ):
        raise RuntimeError("Fold ve birleşik LOSO outer skorları uyuşmuyor.")
    return development, oof, outer, source_hashes, test_participant


def validate_calibration_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    folds = list(settings["pilot_outer_folds"])
    plans = []
    for fold in folds:
        development, oof, outer, hashes, test_participant = _load_verified_fold(config, fold)
        plans.append({
            "outer_fold": fold,
            "test_participant_key": test_participant,
            "oof_row_count": len(development),
            "outer_prediction_row_count": len(outer),
            "inner_fold_count": int(np.unique(oof["inner_fold"]).size),
            "source_hashes": hashes,
        })
    return {
        "status": "PLAN_VALID",
        "pilot_outer_folds": folds,
        "fold_plans": plans,
        "selection_result_row_count": 80,
        "selected_method_count": 6,
        "expected_outer_prediction_count": 7_332,
        "base_model_fit_count": 0,
        "calibrator_fit_count": 0,
        "full_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
    }


def _cross_fitted_method_selection(
    model_name: str,
    scores: np.ndarray,
    y_true: np.ndarray,
    metadata: pd.DataFrame,
    inner_fold: np.ndarray,
    settings: dict[str, Any],
    outer_fold: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any, int, int]:
    result_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    total_fit_count = 0
    total_warnings = 0
    for method_id in MODEL_METHODS[model_name]:
        cross_fitted = np.empty(len(scores), dtype=np.float64)
        for validation_fold in range(int(settings["inner_folds"])):
            validation = inner_fold == validation_fold
            training = ~validation
            train_participants = set(metadata.loc[training, "participant_key"].astype(str))
            validation_participants = set(metadata.loc[validation, "participant_key"].astype(str))
            overlap = train_participants & validation_participants
            if overlap:
                raise RuntimeError("Calibration train/validation participant sızıntısı.")
            calibrator = fit_calibrator(
                model_name, method_id, scores[training], y_true[training],
                metadata.loc[training].reset_index(drop=True), settings,
            )
            if method_id != "IDENTITY":
                total_fit_count += 1
            total_warnings += calibrator.convergence_warning_count
            probability = apply_calibrator(calibrator, scores[validation], settings)
            cross_fitted[validation] = probability
            metrics = participant_macro_probability_metrics(
                metadata.loc[validation].reset_index(drop=True),
                y_true[validation], probability,
                epsilon=float(settings["metric_clipping_epsilon"]),
                ece_bins=int(settings["ece_bins"]),
            )
            result_rows.append({
                "outer_fold": outer_fold, "model_name": model_name,
                "method_id": method_id,
                "calibration_validation_fold": validation_fold,
                "calibration_train_participant_count": len(train_participants),
                "calibration_validation_participant_count": len(validation_participants),
                "calibration_train_row_count": int(training.sum()),
                "calibration_validation_row_count": int(validation.sum()),
                "participant_overlap_count": 0,
                **metrics,
                "convergence_warning_count": calibrator.convergence_warning_count,
            })
        aggregate = participant_macro_probability_metrics(
            metadata, y_true, cross_fitted,
            epsilon=float(settings["metric_clipping_epsilon"]),
            ece_bins=int(settings["ece_bins"]),
        )
        summaries.append({
            "method_id": method_id,
            "complexity_rank": int(settings["method_complexity"][method_id]),
            **aggregate,
        })
    selected = choose_method(
        summaries, tolerance=float(settings["selection_tolerance"])
    )
    final_calibrator = fit_calibrator(
        model_name, selected["method_id"], scores, y_true, metadata, settings
    )
    if selected["method_id"] != "IDENTITY":
        total_fit_count += 1
    total_warnings += final_calibrator.convergence_warning_count
    return result_rows, selected, final_calibrator, total_fit_count, total_warnings


def _classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    predicted = (scores >= threshold).astype(np.int8)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
    }


def _recording_metrics(
    rows: pd.DataFrame,
    scores: np.ndarray,
    *,
    score_type: str,
    epsilon: float,
    ece_bins: int,
) -> dict[str, float | None]:
    frame = rows[["recording_key", "y_true"]].copy()
    frame["score"] = scores
    grouped = frame.groupby("recording_key", sort=True).agg(
        y_true=("y_true", "first"), score=("score", "mean")
    )
    y_true = grouped["y_true"].to_numpy(np.int8)
    score = grouped["score"].to_numpy(float)
    classification = _classification_metrics(
        y_true, score, 0.0 if score_type == "decision_function" else 0.5
    )
    proper = None
    if score_type == "probability":
        proper = probability_metrics(
            y_true, score, epsilon=epsilon, ece_bins=ece_bins
        )
    return {
        "brier": None if proper is None else proper["brier"],
        "log_loss": None if proper is None else proper["log_loss"],
        "ece": None if proper is None else proper["ece"],
        "balanced_accuracy": classification["balanced_accuracy"],
        "roc_auc": classification["roc_auc"],
    }


def _fold_marker_payload(
    *,
    fold: int,
    test_participant: str,
    settings: dict[str, Any],
    source_hashes: dict[str, str],
    root: Path,
    counts: dict[str, int],
) -> dict[str, Any]:
    return {
        "completion_status": "COMPLETE",
        "protocol_version": settings["protocol_version"],
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "full_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "source_hashes": source_hashes,
        "file_sha256": {name: file_sha256(root / name) for name in CALIBRATION_FOLD_FILES},
        "counts": counts,
        "base_model_fit_count": 0,
    }


def verify_calibration_checkpoint(
    config: dict[str, Any], fold: int
) -> dict[str, Any] | None:
    settings = config["calibration_pilot"]
    root = _fold_output_root(settings, fold)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: marker olmayan calibration fold dizini: {fold}"
            )
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    expected_sources = calibration_source_hashes(settings, fold)
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration marker COMPLETE değil")
    if marker.get("calibration_run_signature") != calibration_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: calibration marker")
    if marker.get("source_hashes") != expected_sources:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration kaynak hash'i")
    for name in CALIBRATION_FOLD_FILES:
        path = root / name
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: calibration dosyası {name}")
    expected = {
        "selection_result_rows": 40,
        "selected_calibrator_count": 3,
        "calibrated_outer_prediction_rows": 3_672 if fold == 0 else 3_660,
        "metric_rows": 3,
    }
    actual = {
        "selection_result_rows": csv_row_count(root / CALIBRATION_FOLD_FILES[0]),
        "selected_calibrator_count": len(json.loads(
            (root / CALIBRATION_FOLD_FILES[1]).read_text(encoding="utf-8")
        )["selected_calibrators"]),
        "calibrated_outer_prediction_rows": csv_row_count(root / CALIBRATION_FOLD_FILES[2]),
        "metric_rows": len(json.loads(
            (root / CALIBRATION_FOLD_FILES[3]).read_text(encoding="utf-8")
        )["models"]),
    }
    if actual != expected or marker.get("counts") != actual:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration sayımları")
    return marker


def compute_calibration_fold(config: dict[str, Any], fold: int) -> dict[str, Any]:
    """Compute one fold without writing it, for pilot and full-run reuse."""
    settings = config["calibration_pilot"]
    development, oof, outer, source_hashes, test_participant = _load_verified_fold(
        config, fold
    )
    labels = np.asarray(oof["y_true"], dtype=np.int8)
    inner_fold = np.asarray(oof["inner_fold"], dtype=np.int8)
    selection_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    fit_count = 0
    warning_count = 0
    epsilon = float(settings["metric_clipping_epsilon"])
    bins = int(settings["ece_bins"])
    for model_name in MODEL_ORDER:
        raw_oof = np.asarray(oof[f"{model_name}_score"], dtype=np.float64)
        rows, selected, calibrator, model_fits, model_warnings = (
            _cross_fitted_method_selection(
                model_name, raw_oof, labels, development, inner_fold, settings, fold
            )
        )
        selection_rows.extend(rows)
        fit_count += model_fits
        warning_count += model_warnings
        selected_rows.append({
            "outer_fold": fold, "test_participant_key": test_participant,
            "model_name": model_name, **selected,
            "parameters": calibrator.parameters,
            "convergence_warning_count": calibrator.convergence_warning_count,
        })
        model_outer = outer.loc[outer["model_name"] == model_name].copy().reset_index(drop=True)
        raw_scores = model_outer["score"].to_numpy(float)
        y_test = model_outer["y_true"].to_numpy(np.int8)
        calibrated = apply_calibrator(calibrator, raw_scores, settings)
        calibrated_predicted = (calibrated >= 0.5).astype(np.int8)
        for source, probability, predicted in zip(
            model_outer.to_dict("records"), calibrated, calibrated_predicted, strict=True
        ):
            prediction_rows.append({
                "outer_fold": fold,
                "participant_key": source["participant_key"],
                "experiment": int(source["experiment"]),
                "recording_key": source["recording_key"],
                "window_id": source["window_id"],
                "y_true": int(source["y_true"]),
                "model_name": model_name,
                "selected_candidate_id": source["selected_candidate_id"],
                "raw_score": float(source["score"]),
                "raw_score_type": source["score_type"],
                "calibration_method": selected["method_id"],
                "calibrated_probability": float(probability),
                "calibrated_y_pred": int(predicted),
            })
        raw_class = _classification_metrics(
            y_test, raw_scores, 0.0 if SCORE_TYPES[model_name] == "decision_function" else 0.5
        )
        raw_proper = None
        if SCORE_TYPES[model_name] == "probability":
            raw_proper = probability_metrics(
                y_test, raw_scores, epsilon=epsilon, ece_bins=bins
            )
        calibrated_metrics = probability_metrics(
            y_test, calibrated, epsilon=epsilon, ece_bins=bins
        )
        raw_recording = _recording_metrics(
            model_outer, raw_scores, score_type=SCORE_TYPES[model_name],
            epsilon=epsilon, ece_bins=bins,
        )
        calibrated_recording = _recording_metrics(
            model_outer, calibrated, score_type="probability",
            epsilon=epsilon, ece_bins=bins,
        )
        metric_rows.append({
            "outer_fold": fold, "test_participant_key": test_participant,
            "model_name": model_name, "selected_method": selected["method_id"],
            "raw_score_type": SCORE_TYPES[model_name],
            "raw_brier": None if raw_proper is None else raw_proper["brier"],
            "raw_log_loss": None if raw_proper is None else raw_proper["log_loss"],
            "raw_ece": None if raw_proper is None else raw_proper["ece"],
            "raw_roc_auc": raw_class["roc_auc"],
            "raw_window_balanced_accuracy": raw_class["balanced_accuracy"],
            "raw_recording_balanced_accuracy": raw_recording["balanced_accuracy"],
            "calibrated_brier": calibrated_metrics["brier"],
            "calibrated_log_loss": calibrated_metrics["log_loss"],
            "calibrated_ece": calibrated_metrics["ece"],
            "calibrated_roc_auc": calibrated_metrics["roc_auc"],
            "calibrated_window_balanced_accuracy": calibrated_metrics["balanced_accuracy"],
            "calibrated_macro_f1": calibrated_metrics["macro_f1"],
            "calibrated_mcc": calibrated_metrics["mcc"],
            "calibrated_recording_brier": calibrated_recording["brier"],
            "calibrated_recording_log_loss": calibrated_recording["log_loss"],
            "calibrated_recording_ece": calibrated_recording["ece"],
            "calibrated_recording_balanced_accuracy": calibrated_recording["balanced_accuracy"],
            "calibrated_recording_roc_auc": calibrated_recording["roc_auc"],
            "delta_brier": None if raw_proper is None else (
                calibrated_metrics["brier"] - raw_proper["brier"]
            ),
            "delta_log_loss": None if raw_proper is None else (
                calibrated_metrics["log_loss"] - raw_proper["log_loss"]
            ),
            "delta_ece": None if raw_proper is None else (
                calibrated_metrics["ece"] - raw_proper["ece"]
            ),
            "delta_roc_auc": calibrated_metrics["roc_auc"] - raw_class["roc_auc"],
            "delta_window_balanced_accuracy": (
                calibrated_metrics["balanced_accuracy"] - raw_class["balanced_accuracy"]
            ),
            "convergence_warning_count": model_warnings,
        })
    if len(selection_rows) != 40 or len(selected_rows) != 3:
        raise RuntimeError("Calibration fold seçim sayımları beklenen kapsamda değil.")
    if len(prediction_rows) != len(outer):
        raise RuntimeError("Kalibre outer prediction sayısı kaynakla uyuşmuyor.")
    return {
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "source_hashes": source_hashes,
        "selection_rows": selection_rows,
        "selected_rows": selected_rows,
        "prediction_rows": prediction_rows,
        "metric_rows": metric_rows,
        "base_model_fit_count": 0,
        "calibrator_fit_count": fit_count,
        "convergence_warning_count": warning_count,
    }


def run_calibration_fold(config: dict[str, Any], fold: int) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    existing = verify_calibration_checkpoint(config, fold)
    if existing is not None:
        return {
            "status": "VERIFIED_EXISTS", "outer_fold": fold,
            "test_participant_key": existing["test_participant_key"],
            "base_model_fit_count": 0, "calibrator_fit_count": 0,
            "convergence_warning_count": 0, "marker": existing,
        }
    payload = compute_calibration_fold(config, fold)
    selection_rows = payload["selection_rows"]
    selected_rows = payload["selected_rows"]
    prediction_rows = payload["prediction_rows"]
    metric_rows = payload["metric_rows"]
    source_hashes = payload["source_hashes"]
    test_participant = payload["test_participant_key"]
    root = _fold_output_root(settings, fold)
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(root / CALIBRATION_FOLD_FILES[0], selection_rows, list(SELECTION_COLUMNS))
    atomic_json(root / CALIBRATION_FOLD_FILES[1], {
        "outer_fold": fold, "test_participant_key": test_participant,
        "selected_calibrators": selected_rows,
    })
    atomic_csv(root / CALIBRATION_FOLD_FILES[2], prediction_rows, list(PREDICTION_COLUMNS))
    atomic_json(root / CALIBRATION_FOLD_FILES[3], {
        "outer_fold": fold, "test_participant_key": test_participant,
        "models": metric_rows,
    })
    counts = {
        "selection_result_rows": len(selection_rows),
        "selected_calibrator_count": len(selected_rows),
        "calibrated_outer_prediction_rows": len(prediction_rows),
        "metric_rows": len(metric_rows),
    }
    marker = _fold_marker_payload(
        fold=fold, test_participant=test_participant, settings=settings,
        source_hashes=source_hashes, root=root, counts=counts,
    )
    atomic_json(root / "complete.json", marker)
    if calibration_source_hashes(settings, fold) != source_hashes:
        raise RuntimeError("Calibration pilotu kaynak dosya hash'ini değiştirdi.")
    return {
        "status": "COMPLETED", "outer_fold": fold,
        "test_participant_key": test_participant,
        "base_model_fit_count": 0,
        "calibrator_fit_count": payload["calibrator_fit_count"],
        "convergence_warning_count": payload["convergence_warning_count"],
        "marker": marker,
    }


def _combined_paths() -> dict[str, Path]:
    return {
        "selection": Path("outputs/metrics/calibration_pilot_selection_results.csv"),
        "selected": Path("outputs/metrics/calibration_pilot_selected_methods.csv"),
        "metrics": Path("outputs/metrics/calibration_pilot_metrics.csv"),
        "predictions": Path("outputs/predictions/calibration_pilot_predictions.csv"),
        "figure": Path("outputs/figures/calibration_pilot_reliability.png"),
        "summary": Path("outputs/metrics/calibration_pilot_summary.json"),
    }


def save_reliability_figure(
    predictions: pd.DataFrame,
    output: Path,
    bins: int,
    *,
    title: str = "Two-fold group-disjoint calibration engineering pilot",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for axis, model_name in zip(axes, MODEL_ORDER, strict=True):
        group = predictions.loc[predictions["model_name"] == model_name]
        probability = group["calibrated_probability"].to_numpy(float)
        labels = group["y_true"].to_numpy(float)
        indices = np.minimum((probability * bins).astype(int), bins - 1)
        x_values, y_values = [], []
        for index in range(bins):
            mask = indices == index
            if mask.any():
                x_values.append(float(probability[mask].mean()))
                y_values.append(float(labels[mask].mean()))
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.plot(x_values, y_values, marker="o")
        axis.set_title(model_name)
        axis.set_xlabel("Calibrated probability")
    axes[0].set_ylabel("Observed positive fraction")
    figure.suptitle(title)
    temporary = Path(str(output) + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        temporary, format="png", dpi=160, bbox_inches="tight",
        metadata={"Software": "BBBD EEG"},
    )
    plt.close(figure)
    with temporary.open("rb+") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, output)


def finalize_calibration_pilot(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    paths = _combined_paths()
    rebuild_combined = False
    if paths["summary"].is_file():
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        if summary.get("calibration_run_signature") != calibration_run_signature(settings):
            raise SignatureMismatchError("SIGNATURE_MISMATCH: calibration pilot özeti")
        if summary.get("combined_schema_version") == 1:
            for name, path in paths.items():
                if name == "summary":
                    continue
                if (
                    not path.is_file()
                    or summary["combined_file_sha256"].get(name) != file_sha256(path)
                ):
                    raise CorruptCheckpointError(
                        f"CORRUPT_CHECKPOINT: combined calibration {name}"
                    )
            return {"status": "VERIFIED_COMPLETE", "summary": summary}
        rebuild_combined = True
    if (
        not rebuild_combined
        and any(path.exists() for name, path in paths.items() if name != "summary")
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: marker olmayan birleşik calibration çıktısı")
    roots = [_fold_output_root(settings, fold) for fold in settings["pilot_outer_folds"]]
    selection = pd.concat(
        [pd.read_csv(root / CALIBRATION_FOLD_FILES[0]) for root in roots],
        ignore_index=True,
    )
    predictions = pd.concat(
        [pd.read_csv(root / CALIBRATION_FOLD_FILES[2]) for root in roots],
        ignore_index=True,
    )
    selected_rows, metric_rows = [], []
    for root in roots:
        selected_payload = json.loads((root / CALIBRATION_FOLD_FILES[1]).read_text(encoding="utf-8"))
        for row in selected_payload["selected_calibrators"]:
            selected_rows.append({
                **{column: row[column] for column in SELECTED_COLUMNS if column != "parameters_json"},
                "parameters_json": json.dumps(
                    row["parameters"], sort_keys=True, separators=(",", ":"), allow_nan=False
                ),
            })
        metric_rows.extend(json.loads(
            (root / CALIBRATION_FOLD_FILES[3]).read_text(encoding="utf-8")
        )["models"])
    selected = pd.DataFrame(selected_rows, columns=SELECTED_COLUMNS)
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    if len(selection) != 80 or len(selected) != 6 or len(metrics) != 6 or len(predictions) != 7_332:
        raise RuntimeError("Birleşik calibration pilot sayımları uyuşmuyor.")
    atomic_csv(paths["selection"], selection.to_dict("records"), list(SELECTION_COLUMNS))
    atomic_csv(paths["selected"], selected.to_dict("records"), list(SELECTED_COLUMNS))
    atomic_csv(paths["metrics"], metric_rows, list(METRIC_COLUMNS))
    atomic_csv(paths["predictions"], predictions.to_dict("records"), list(PREDICTION_COLUMNS))
    save_reliability_figure(predictions, paths["figure"], int(settings["ece_bins"]))
    summary = {
        "completion_status": "COMPLETE",
        "combined_schema_version": 1,
        "interpretation": "two_fold_engineering_pilot_not_final_calibration_performance",
        "pilot_outer_folds": list(settings["pilot_outer_folds"]),
        "test_participants": sorted(predictions["participant_key"].astype(str).unique()),
        "selection_result_row_count": len(selection),
        "selected_method_count": len(selected),
        "prediction_row_count": len(predictions),
        "base_model_fit_count": 0,
        "convergence_warning_count": int(metrics["convergence_warning_count"].sum()),
        "metric_clipping_epsilon": float(settings["metric_clipping_epsilon"]),
        "ece_bins": int(settings["ece_bins"]),
        "full_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "fold_marker_sha256": {
            f"fold_{fold:03d}": file_sha256(
                _fold_output_root(settings, fold) / "complete.json"
            ) for fold in settings["pilot_outer_folds"]
        },
        "combined_file_sha256": {
            name: file_sha256(path) for name, path in paths.items() if name != "summary"
        },
    }
    atomic_json(paths["summary"], summary)
    return {"status": "COMPLETED", "summary": summary}


def run_calibration_pilot(
    config: dict[str, Any], folds: list[int], *, confirmed: bool
) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    if not confirmed:
        raise ValueError("Calibration pilotu için --confirm-pilot gereklidir.")
    if folds != list(settings["pilot_outer_folds"]):
        raise ValueError("Calibration pilotu yalnız sıralı outer fold 0 ve 30 kullanır.")
    before = {fold: calibration_source_hashes(settings, fold) for fold in folds}
    fold_results = [run_calibration_fold(config, fold) for fold in folds]
    finalization = finalize_calibration_pilot(config)
    after = {fold: calibration_source_hashes(settings, fold) for fold in folds}
    if before != after:
        raise RuntimeError("Calibration pilotu kaynak hash'lerini değiştirdi.")
    return {
        "status": "CALIBRATION_PILOT_COMPLETE",
        "fold_results": fold_results,
        "finalization": finalization,
        "base_model_fit_count": 0,
        "calibrator_fit_count": sum(row["calibrator_fit_count"] for row in fold_results),
        "convergence_warning_count": sum(
            row["convergence_warning_count"] for row in fold_results
        ),
        "source_hashes_unchanged": True,
    }
