"""İki deterministik LOSO fold'unda temel model mühendislik pilotu."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import psutil

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.modeling import (
    MODEL_ORDER,
    build_model_pipeline,
    classification_metrics,
    compute_participant_condition_weights,
    convergence_status,
    extract_features_and_labels,
    fit_pipeline,
    predict_scores,
    recording_level_metrics,
    validate_participant_split,
    validate_scaler_fit,
)


PREDICTION_COLUMNS = (
    "protocol_version", "pilot_outer_fold", "participant_key", "experiment",
    "recording_key", "window_id", "y_true", "y_pred", "score", "score_type",
    "model_name",
)
METRIC_COLUMNS = (
    "analysis_label", "protocol_version", "pilot_outer_fold", "test_participant_key",
    "test_experiment", "model_name", "score_type", "decision_threshold",
    "train_window_count", "test_window_count", "train_participant_count",
    "test_participant_count", "participant_overlap_count", "window_overlap_count",
    "sample_weight_mean", "sample_weight_group_total_min",
    "sample_weight_group_total_max", "sample_weight_balanced",
    "scaler_applied", "scaler_matches_training_mean", "scaler_differs_from_full_mean",
    "window_balanced_accuracy", "window_roc_auc", "window_macro_f1", "window_mcc",
    "window_confusion_matrix", "participant_balanced_accuracy",
    "recording_balanced_accuracy", "recording_roc_auc", "recording_count",
    "recording_threshold", "fit_seconds", "prediction_seconds",
    "approx_peak_rss_bytes", "converged_without_warning", "warning_count",
    "warnings",
)
DYNAMIC_METRIC_COLUMNS = ("fit_seconds", "prediction_seconds", "approx_peak_rss_bytes")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def select_pilot_outer_folds(
    outer_manifest: pd.DataFrame, experiments: list[int]
) -> pd.DataFrame:
    required = {"outer_fold", "test_participant_key", "test_experiment"}
    if not required <= set(outer_manifest.columns):
        raise ValueError("Outer manifest pilot seçim sütunlarını içermiyor.")
    if outer_manifest["outer_fold"].duplicated().any():
        raise ValueError("Outer manifest duplicate outer_fold içeriyor.")
    rows = []
    for experiment in sorted(experiments):
        candidates = outer_manifest.loc[
            outer_manifest["test_experiment"] == experiment
        ].sort_values(["outer_fold", "test_participant_key"], kind="mergesort")
        if candidates.empty:
            raise ValueError(f"Pilot için Experiment {experiment} outer fold'u bulunamadı.")
        rows.append(candidates.iloc[0])
    result = pd.DataFrame(rows).reset_index(drop=True)
    if len(result) != len(experiments):
        raise RuntimeError("Her pilot deney için tam bir outer fold seçilemedi.")
    return result


def _atomic_csv(frame: pd.DataFrame, path: str | Path, columns: tuple[str, ...]) -> None:
    if list(frame.columns) != list(columns):
        raise ValueError("Pilot CSV sütun sırası geçersiz.")
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.17g")
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _atomic_json(payload: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def normalized_metrics_sha256(path: str | Path) -> str:
    frame = pd.read_csv(path)
    missing = [column for column in DYNAMIC_METRIC_COLUMNS if column not in frame]
    if missing:
        raise ValueError("Normalize metrik hash'i için değişken sütun eksik.")
    stable = frame.drop(columns=list(DYNAMIC_METRIC_COLUMNS))
    stream = io.StringIO(newline="")
    stable.to_csv(stream, index=False, lineterminator="\n", float_format="%.17g")
    return hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()


def prediction_sha256(path: str | Path) -> str:
    return file_sha256(path)


def _peak_rss(process: psutil.Process) -> int:
    info = process.memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def _sample_weight_diagnostics(metadata: pd.DataFrame, weights: np.ndarray) -> dict[str, Any]:
    totals = pd.DataFrame({
        "participant_key": metadata["participant_key"].to_numpy(),
        "condition": metadata["condition"].to_numpy(),
        "weight": weights,
    }).groupby(["participant_key", "condition"])["weight"].sum()
    minimum, maximum = float(totals.min()), float(totals.max())
    return {
        "mean": float(np.mean(weights)),
        "group_total_minimum": minimum,
        "group_total_maximum": maximum,
        "balanced": bool(np.isclose(minimum, maximum, rtol=1e-12, atol=1e-12)),
        "all_positive_finite": bool(np.isfinite(weights).all() and np.all(weights > 0)),
    }


def load_pilot_frame(path: str | Path) -> pd.DataFrame:
    features = feature_names()
    expected = list(BENCHMARK_METADATA_COLUMNS) + features
    frame = pd.read_csv(
        path,
        usecols=expected,
        dtype={name: np.float64 for name in features},
    )
    # read_csv usecols kaynak sütun sırasını korur; modelleme katmanı bunu tekrar doğrular.
    if list(frame.columns) != expected:
        raise ValueError("Pilot feature CSV sütun sırası değişti.")
    return frame


def run_engineering_pilot(
    settings: dict[str, Any],
    *,
    predictions_output: str | Path,
    metrics_output: str | Path,
    summary_output: str | Path,
) -> dict[str, Any]:
    source_paths = {
        "features": Path(settings["source_features"]),
        "outer": Path(settings["outer_manifest"]),
        "inner": Path(settings["inner_manifest"]),
    }
    expected_hashes = {
        "features": settings["source_features_sha256"],
        "outer": settings["outer_manifest_sha256"],
        "inner": settings["inner_manifest_sha256"],
    }
    hashes_before = {name: file_sha256(path) for name, path in source_paths.items()}
    mismatched = [name for name in source_paths if hashes_before[name] != expected_hashes[name]]
    if mismatched:
        raise ValueError("Pilot kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))

    outer = pd.read_csv(source_paths["outer"])
    selected = select_pilot_outer_folds(outer, [int(value) for value in settings["pilot_experiments"]])
    frame = load_pilot_frame(source_paths["features"])
    x_all, y_all = extract_features_and_labels(frame)
    metadata = frame[[
        "window_id", "recording_key", "participant_key", "experiment", "condition"
    ]].copy()
    del frame
    full_feature_mean = np.mean(x_all, axis=0)
    process = psutil.Process()
    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    fold_validations: list[dict[str, Any]] = []

    for fold in selected.itertuples(index=False):
        test_mask = metadata["participant_key"].astype(str).to_numpy() == str(fold.test_participant_key)
        train_mask = ~test_mask
        train_metadata = metadata.loc[train_mask].reset_index(drop=True)
        test_metadata = metadata.loc[test_mask].reset_index(drop=True)
        split_validation = validate_participant_split(train_metadata, test_metadata)
        if split_validation["train_participant_count"] != 57 or split_validation["test_participant_count"] != 1:
            raise ValueError("Pilot outer fold 57 train ve 1 test participant içermelidir.")
        x_train, x_test = x_all[train_mask], x_all[test_mask]
        y_train, y_test = y_all[train_mask], y_all[test_mask]
        sample_weight = compute_participant_condition_weights(train_metadata)
        weight_validation = _sample_weight_diagnostics(train_metadata, sample_weight)
        if not weight_validation["balanced"] or not weight_validation["all_positive_finite"]:
            raise RuntimeError("Pilot training sample weight dengesi başarısız.")
        fold_validations.append({
            "outer_fold": int(fold.outer_fold),
            "test_participant_key": str(fold.test_participant_key),
            "test_experiment": int(fold.test_experiment),
            "train_window_count": len(train_metadata),
            "test_window_count": len(test_metadata),
            "split_validation": split_validation,
            "sample_weight_validation": weight_validation,
        })

        for model_name in MODEL_ORDER:
            pipeline = build_model_pipeline(
                model_name, settings[model_name], int(settings["random_seed"])
            )
            started = perf_counter()
            warning_messages = fit_pipeline(pipeline, x_train, y_train, sample_weight)
            fit_seconds = perf_counter() - started
            scaler_validation = validate_scaler_fit(
                model_name, pipeline, x_train, full_feature_mean
            )
            prediction_started = perf_counter()
            y_pred, scores, score_type, threshold = predict_scores(model_name, pipeline, x_test)
            prediction_seconds = perf_counter() - prediction_started
            window_metrics = classification_metrics(y_test, y_pred, scores)
            recording_metrics, _ = recording_level_metrics(
                test_metadata, y_test, scores, score_type
            )
            convergence = convergence_status(warning_messages)
            for index, row in test_metadata.iterrows():
                prediction_rows.append({
                    "protocol_version": settings["protocol_version"],
                    "pilot_outer_fold": int(fold.outer_fold),
                    "participant_key": row["participant_key"],
                    "experiment": int(row["experiment"]),
                    "recording_key": row["recording_key"],
                    "window_id": row["window_id"],
                    "y_true": int(y_test[index]),
                    "y_pred": int(y_pred[index]),
                    "score": float(scores[index]),
                    "score_type": score_type,
                    "model_name": model_name,
                })
            metric_rows.append({
                "analysis_label": "engineering_pilot_not_final_performance",
                "protocol_version": settings["protocol_version"],
                "pilot_outer_fold": int(fold.outer_fold),
                "test_participant_key": fold.test_participant_key,
                "test_experiment": int(fold.test_experiment),
                "model_name": model_name,
                "score_type": score_type,
                "decision_threshold": threshold,
                "train_window_count": len(train_metadata),
                "test_window_count": len(test_metadata),
                "train_participant_count": split_validation["train_participant_count"],
                "test_participant_count": split_validation["test_participant_count"],
                "participant_overlap_count": split_validation["participant_overlap_count"],
                "window_overlap_count": split_validation["window_overlap_count"],
                "sample_weight_mean": weight_validation["mean"],
                "sample_weight_group_total_min": weight_validation["group_total_minimum"],
                "sample_weight_group_total_max": weight_validation["group_total_maximum"],
                "sample_weight_balanced": weight_validation["balanced"],
                "scaler_applied": scaler_validation["scaler_applied"],
                "scaler_matches_training_mean": scaler_validation["matches_training_mean"],
                "scaler_differs_from_full_mean": scaler_validation["differs_from_full_data_mean"],
                "window_balanced_accuracy": window_metrics["balanced_accuracy"],
                "window_roc_auc": window_metrics["roc_auc"],
                "window_macro_f1": window_metrics["macro_f1"],
                "window_mcc": window_metrics["mcc"],
                "window_confusion_matrix": window_metrics["confusion_matrix"],
                "participant_balanced_accuracy": window_metrics["balanced_accuracy"],
                **recording_metrics,
                "fit_seconds": fit_seconds,
                "prediction_seconds": prediction_seconds,
                "approx_peak_rss_bytes": _peak_rss(process),
                "converged_without_warning": convergence["converged_without_warning"],
                "warning_count": convergence["warning_count"],
                "warnings": " | ".join(convergence["warnings"]),
            })
            del pipeline, y_pred, scores
            gc.collect()
        del x_train, x_test, y_train, y_test, sample_weight
        gc.collect()

    predictions = pd.DataFrame(prediction_rows, columns=PREDICTION_COLUMNS).sort_values(
        ["pilot_outer_fold", "model_name", "window_id"], kind="mergesort"
    ).reset_index(drop=True)
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS).sort_values(
        ["pilot_outer_fold", "model_name"], kind="mergesort"
    ).reset_index(drop=True)
    _atomic_csv(predictions, predictions_output, PREDICTION_COLUMNS)
    _atomic_csv(metrics, metrics_output, METRIC_COLUMNS)
    deterministic_hashes = {
        "predictions_sha256": prediction_sha256(predictions_output),
        "normalized_metrics_sha256": normalized_metrics_sha256(metrics_output),
    }
    hashes_after = {name: file_sha256(path) for name, path in source_paths.items()}
    if hashes_after != hashes_before:
        raise RuntimeError("Model pilotu kaynak features/fold manifestini değiştirdi.")
    summary = {
        "analysis_label": "engineering_pilot_not_final_model_comparison",
        "protocol_version": settings["protocol_version"],
        "pilot_selection_policy": settings["pilot_fold_selection"],
        "selected_outer_folds": fold_validations,
        "model_parameters": {name: settings[name] for name in MODEL_ORDER},
        "label_mapping": settings["label_mapping"],
        "feature_count": len(feature_names()),
        "metadata_columns_used_as_features": [],
        "sample_weight_policy": settings["sample_weight_policy"],
        "inner_cv_or_hyperparameter_search_performed": False,
        "calibration_performed": False,
        "ensemble_performed": False,
        "cross_experiment_test_performed": False,
        "model_artifacts_written": False,
        "source_hashes_before": hashes_before,
        "source_hashes_after": hashes_after,
        "source_files_unchanged": True,
        "deterministic_output_hashes": deterministic_hashes,
        "metric_rows": metrics.to_dict(orient="records"),
        "limitations": [
            "Only two preselected outer LOSO folds were run.",
            "Scores are an engineering pilot and not final LOSO performance.",
            "No hyperparameter selection, calibration, ensemble, or feature selection was performed.",
            "Small score differences between folds or models must not be interpreted as superiority.",
        ],
    }
    _atomic_json(summary, summary_output)
    return summary
