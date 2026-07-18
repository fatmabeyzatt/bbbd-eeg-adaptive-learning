"""58-fold nested LOSO için plan, tek-fold çalışma ve güvenli devam ettirme altyapısı."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.metrics import average_precision_score

from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    atomic_csv,
    atomic_json,
    atomic_npz,
    csv_row_count,
    file_sha256,
    verify_checkpoint,
    write_complete_marker,
)
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.hyperparameter_search import (
    MODEL_ORDER,
    Candidate,
    build_candidate_grid,
    build_candidate_pipeline,
    candidate_plan_payload,
    participant_macro_balanced_accuracy,
    select_candidate,
)
from bbbd_eeg.model_pilot import load_pilot_frame
from bbbd_eeg.modeling import (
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
from bbbd_eeg.nested_benchmark import nested_split_masks


SCORE_TYPES = {
    "logistic_regression": "probability",
    "linear_svm": "decision_function",
    "random_forest": "probability",
}


def source_hashes(settings: dict[str, Any]) -> dict[str, str]:
    paths = {
        "features": settings["source_features"],
        "outer": settings["outer_manifest"],
        "inner": settings["inner_manifest"],
    }
    actual = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        "features": settings["source_features_sha256"],
        "outer": settings["outer_manifest_sha256"],
        "inner": settings["inner_manifest_sha256"],
    }
    mismatched = [name for name in actual if actual[name] != expected[name]]
    if mismatched:
        raise ValueError("Tam LOSO kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))
    return actual


def run_signature_payload(
    full_settings: dict[str, Any], nested_settings: dict[str, Any]
) -> dict[str, Any]:
    """Yol ve runtime alanlarını dışarıda bırakan bilimsel/prosedürel imza girdisi."""
    candidates = build_candidate_grid(nested_settings)
    return {
        "protocol_version": full_settings["protocol_version"],
        "source_hashes": {
            "features": full_settings["source_features_sha256"],
            "outer": full_settings["outer_manifest_sha256"],
            "inner": full_settings["inner_manifest_sha256"],
        },
        "feature_names": feature_names(),
        "label_mapping": full_settings["label_mapping"],
        "candidate_grid": candidate_plan_payload(
            candidates, list(range(int(full_settings["outer_fold_count"]))),
            int(full_settings["inner_fold_count"]),
        )["candidates"],
        "random_seed": full_settings["random_seed"],
        "sample_weight_policy": full_settings["sample_weight_policy"],
        "scaler_policy": full_settings["scaler_policy"],
        "selection_policy": full_settings["selection_policy"],
        "thresholds": {
            "probability": full_settings["probability_threshold"],
            "decision_function": full_settings["decision_threshold"],
        },
        "versions": {
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        },
    }


def build_run_signature(full_settings: dict[str, Any], nested_settings: dict[str, Any]) -> str:
    canonical = json.dumps(
        run_signature_payload(full_settings, nested_settings),
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_execution_plan(
    full_settings: dict[str, Any], nested_settings: dict[str, Any]
) -> dict[str, Any]:
    hashes = source_hashes(full_settings)
    outer = pd.read_csv(full_settings["outer_manifest"])
    inner = pd.read_csv(full_settings["inner_manifest"])
    if len(outer) != 58 or outer["outer_fold"].tolist() != list(range(58)):
        raise ValueError("Outer LOSO planı sıralı 58 fold içermelidir.")
    if len(inner) != 3306:
        raise ValueError("Inner group manifest 3.306 satır içermelidir.")
    for fold in range(58):
        group = inner.loc[inner["outer_fold"] == fold]
        if len(group) != 57 or group["participant_key"].nunique() != 57:
            raise ValueError(f"Outer {fold}: 57 benzersiz inner participant yok.")
        if set(group["inner_fold"]) != set(range(5)):
            raise ValueError(f"Outer {fold}: inner fold 0–4 kapsamı eksik.")
        test_key = outer.loc[outer["outer_fold"] == fold, "test_participant_key"].iloc[0]
        if test_key in set(group["participant_key"]):
            raise ValueError(f"Outer {fold}: test participant inner manifestte bulundu.")
    candidates = build_candidate_grid(nested_settings)
    if len(candidates) != 12:
        raise ValueError("Tam LOSO candidate grid 12 aday içermelidir.")
    signature = build_run_signature(full_settings, nested_settings)

    total_test_rows = int(outer["test_window_count"].sum())
    total_train_rows = int(outer["train_window_count"].sum())
    outer_predictions_bytes = total_test_rows * 3 * 260
    inner_results_bytes = 58 * 60 * 900
    selected_oof_bytes = total_train_rows * (8 + 1 + 1 + 8 * 3)
    checkpoint_json_bytes = 58 * 250_000
    final_combined_bytes = outer_predictions_bytes + inner_results_bytes + 20_000_000
    estimated = (
        outer_predictions_bytes + inner_results_bytes + selected_oof_bytes
        + checkpoint_json_bytes + final_combined_bytes
    )
    required = int(np.ceil(estimated * float(full_settings["disk_safety_factor"])))
    checkpoint_root = Path(full_settings["checkpoint_root"])
    checkpoint_root.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(checkpoint_root.parent).free
    return {
        "status": "PLAN_VALID",
        "outer_fold_count": 58,
        "inner_rows": len(inner),
        "candidate_count": len(candidates),
        "run_signature": signature,
        "source_hashes": hashes,
        "estimated_output_bytes": estimated,
        "required_bytes_with_safety_factor": required,
        "disk_safety_factor": float(full_settings["disk_safety_factor"]),
        "free_disk_bytes": free,
        "sufficient_disk_for_all": free >= required,
        "model_fit_count": 0,
    }


def _candidate_by_id(candidates: list[Candidate], candidate_id: str) -> Candidate:
    result = [candidate for candidate in candidates if candidate.candidate_id == candidate_id]
    if len(result) != 1:
        raise ValueError(f"Candidate bulunamadı: {candidate_id}")
    return result[0]


def _row_mapping_sha256(indices: np.ndarray, window_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    for index, window_id in zip(indices, window_ids, strict=True):
        digest.update(f"{int(index)}|{window_id}\n".encode("utf-8"))
    return digest.hexdigest()


def _checkpoint_expected_counts(train_rows: int, test_rows: int) -> dict[str, int]:
    return {
        "inner_result_rows": 60,
        "selected_candidate_count": 3,
        "oof_rows": train_rows,
        "oof_array_count": 12,
        "outer_prediction_rows": test_rows * 3,
        "fold_metric_model_count": 3,
    }


def _checkpoint_convergence_warning_count(folder: str | Path) -> int:
    root = Path(folder)
    inner = pd.read_csv(root / "inner_results.csv", usecols=["convergence_warning_count"])
    metrics = json.loads((root / "fold_metrics.json").read_text(encoding="utf-8"))
    return int(inner["convergence_warning_count"].sum()) + sum(
        int(model["convergence_warning_count"]) for model in metrics["models"]
    )


def validate_fold_checkpoint_against_sources(
    folder: str | Path,
    *,
    fold: int,
    test_participant_key: str,
    source_features: str | Path,
    inner_manifest: str | Path,
) -> dict[str, Any]:
    """Resume sırasında OOF/prediction satırlarını kaynak metadata ile tekrar eşler."""
    metadata = pd.read_csv(
        source_features,
        usecols=["window_id", "participant_key", "condition"],
    )
    labels = metadata["condition"].map({"attentive": 0, "distracted_dual_task": 1})
    if labels.isna().any():
        raise RuntimeError("CORRUPT_CHECKPOINT: kaynak condition etiketi geçersiz")
    development_mask = metadata["participant_key"].astype(str) != test_participant_key
    development_indices = np.flatnonzero(development_mask.to_numpy())
    test_window_ids = set(metadata.loc[~development_mask, "window_id"].astype(str))
    assignments = pd.read_csv(inner_manifest)
    assignments = assignments.loc[assignments["outer_fold"] == fold]
    fold_map = assignments.set_index("participant_key")["inner_fold"].to_dict()
    expected_inner_fold = metadata.loc[development_mask, "participant_key"].map(fold_map)
    if expected_inner_fold.isna().any():
        raise RuntimeError("CORRUPT_CHECKPOINT: kaynak participant inner manifestte yok")
    root = Path(folder)
    with np.load(root / "selected_inner_oof_scores.npz", allow_pickle=False) as npz:
        indices = npz["source_row_index"]
        if not np.array_equal(indices, development_indices):
            raise RuntimeError("CORRUPT_CHECKPOINT: OOF source_row_index kaynakla uyuşmuyor")
        if not np.array_equal(npz["y_true"], labels.iloc[indices].to_numpy(np.int8)):
            raise RuntimeError("CORRUPT_CHECKPOINT: OOF y_true kaynakla uyuşmuyor")
        if not np.array_equal(npz["inner_fold"], expected_inner_fold.to_numpy(np.int8)):
            raise RuntimeError("CORRUPT_CHECKPOINT: OOF inner_fold manifestle uyuşmuyor")
        mapping_hash = _row_mapping_sha256(
            indices, metadata.iloc[indices]["window_id"].astype(str).to_numpy()
        )
        if str(npz["row_mapping_sha256"].item()) != mapping_hash:
            raise RuntimeError("CORRUPT_CHECKPOINT: OOF row mapping hash uyuşmuyor")
    predictions = pd.read_csv(root / "outer_predictions.csv")
    if set(predictions["participant_key"].astype(str)) != {test_participant_key}:
        raise RuntimeError("CORRUPT_CHECKPOINT: outer prediction participant kapsamı geçersiz")
    if set(predictions["window_id"].astype(str)) != test_window_ids:
        raise RuntimeError("CORRUPT_CHECKPOINT: outer prediction window kapsamı geçersiz")
    for model_name in MODEL_ORDER:
        model_rows = predictions.loc[predictions["model_name"] == model_name]
        if len(model_rows) != len(test_window_ids) or model_rows["window_id"].nunique() != len(test_window_ids):
            raise RuntimeError(f"CORRUPT_CHECKPOINT: outer model window kapsamı: {model_name}")
        expected_type = SCORE_TYPES[model_name]
        if set(model_rows["score_type"]) != {expected_type}:
            raise RuntimeError(f"CORRUPT_CHECKPOINT: score type: {model_name}")
        if not np.isfinite(model_rows["score"].to_numpy(float)).all():
            raise RuntimeError(f"CORRUPT_CHECKPOINT: outer score NaN/Inf: {model_name}")
    return {
        "oof_rows": len(development_indices),
        "outer_prediction_rows": len(predictions),
        "participant_overlap_count": 0,
        "window_overlap_count": 0,
    }


def run_outer_fold(
    fold: int,
    full_settings: dict[str, Any],
    nested_settings: dict[str, Any],
) -> dict[str, Any]:
    hashes = source_hashes(full_settings)
    signature = build_run_signature(full_settings, nested_settings)
    outer = pd.read_csv(full_settings["outer_manifest"])
    row = outer.loc[outer["outer_fold"] == fold]
    if len(row) != 1:
        raise ValueError(f"Outer fold bulunamadı: {fold}")
    outer_row = row.iloc[0]
    expected_counts = _checkpoint_expected_counts(
        int(outer_row["train_window_count"]), int(outer_row["test_window_count"])
    )
    folder = Path(full_settings["checkpoint_root"]) / f"fold_{fold:03d}"
    verified = verify_checkpoint(
        folder,
        expected_run_signature=signature,
        expected_source_hashes=hashes,
        expected_counts=expected_counts,
    )
    if verified is not None:
        scientific = validate_fold_checkpoint_against_sources(
            folder,
            fold=fold,
            test_participant_key=str(verified["test_participant_key"]),
            source_features=full_settings["source_features"],
            inner_manifest=full_settings["inner_manifest"],
        )
        return {
            "status": "VERIFIED_EXISTS", "outer_fold": fold,
            "test_participant_key": verified["test_participant_key"],
            "run_signature": signature, "model_fit_count": 0,
            "checkpoint": verified, "scientific_validation": scientific,
            "convergence_warning_count": _checkpoint_convergence_warning_count(folder),
        }

    frame = load_pilot_frame(full_settings["source_features"])
    x_all, y_all = extract_features_and_labels(frame)
    metadata = frame[[
        "window_id", "recording_key", "participant_key", "experiment", "condition",
        "start_sample",
    ]].copy()
    source_indices = np.arange(len(frame), dtype=np.int64)
    del frame
    participant_values = metadata["participant_key"].astype(str)
    test_participant = str(outer_row["test_participant_key"])
    test_mask = participant_values.to_numpy() == test_participant
    development_mask = ~test_mask
    development_indices = source_indices[development_mask]
    test_indices = source_indices[test_mask]
    development_metadata = metadata.loc[development_mask].reset_index(drop=True)
    test_metadata = metadata.loc[test_mask].reset_index(drop=True)
    split = validate_participant_split(development_metadata, test_metadata)
    assignments = pd.read_csv(full_settings["inner_manifest"])
    assignments = assignments.loc[assignments["outer_fold"] == fold].reset_index(drop=True)
    if set(assignments["participant_key"].astype(str)) != set(development_metadata["participant_key"].astype(str)):
        raise ValueError("Fold inner manifest outer-training participant kümesiyle uyuşmuyor.")
    fold_by_participant = assignments.set_index("participant_key")["inner_fold"].to_dict()
    oof_inner_fold = development_metadata["participant_key"].map(fold_by_participant).to_numpy(np.int8)
    candidates = build_candidate_grid(nested_settings)
    inner_rows: list[dict[str, Any]] = []
    selected_candidates: list[dict[str, Any]] = []
    selected_oof: dict[str, np.ndarray] = {}
    outer_predictions: list[dict[str, Any]] = []
    model_metrics: list[dict[str, Any]] = []
    process = psutil.Process()
    model_fit_count = 0
    full_mean = np.mean(x_all, axis=0)
    development_mean = np.mean(x_all[development_mask], axis=0)

    for model_name in MODEL_ORDER:
        aggregates = []
        candidate_oof: dict[str, np.ndarray] = {}
        for candidate in [item for item in candidates if item.model_name == model_name]:
            oof = np.full(len(x_all), np.nan, dtype=np.float64)
            participant_scores: list[float] = []
            pooled: list[float] = []
            for inner_fold in range(5):
                train_mask, validation_mask = nested_split_masks(
                    metadata, assignments, test_participant, inner_fold
                )
                train_metadata = metadata.loc[train_mask].reset_index(drop=True)
                validation_metadata = metadata.loc[validation_mask].reset_index(drop=True)
                inner_split = validate_participant_split(train_metadata, validation_metadata)
                weights = compute_participant_condition_weights(train_metadata)
                pipeline = build_candidate_pipeline(candidate, int(full_settings["random_seed"]))
                started = perf_counter()
                warning_messages = fit_pipeline(
                    pipeline, x_all[train_mask], y_all[train_mask], weights
                )
                fit_seconds = perf_counter() - started
                validate_scaler_fit(
                    model_name, pipeline, x_all[train_mask], development_mean
                )
                prediction_started = perf_counter()
                y_pred, scores, _, _ = predict_scores(
                    model_name, pipeline, x_all[validation_mask]
                )
                prediction_seconds = perf_counter() - prediction_started
                oof[validation_mask] = scores
                metrics = classification_metrics(y_all[validation_mask], y_pred, scores)
                macro, _, per_participant = participant_macro_balanced_accuracy(
                    validation_metadata, y_all[validation_mask], y_pred
                )
                participant_scores.extend(per_participant.values())
                pooled.append(metrics["balanced_accuracy"])
                convergence = convergence_status(warning_messages)
                convergence_count = (
                    0 if convergence["convergence_warnings"] == ["none"]
                    else len(convergence["convergence_warnings"])
                )
                inner_rows.append({
                    "outer_fold": fold, "model_name": model_name,
                    "candidate_id": candidate.candidate_id, "inner_fold": inner_fold,
                    "train_participant_count": inner_split["train_participant_count"],
                    "validation_participant_count": inner_split["test_participant_count"],
                    "train_window_count": int(train_mask.sum()),
                    "validation_window_count": int(validation_mask.sum()),
                    "participant_overlap_count": inner_split["participant_overlap_count"],
                    "participant_macro_balanced_accuracy": macro,
                    "pooled_window_balanced_accuracy": metrics["balanced_accuracy"],
                    "roc_auc": metrics["roc_auc"], "macro_f1": metrics["macro_f1"],
                    "mcc": metrics["mcc"], "convergence_warning_count": convergence_count,
                    "fit_seconds": fit_seconds, "prediction_seconds": prediction_seconds,
                })
                model_fit_count += 1
                del pipeline, y_pred, scores, weights
                gc.collect()
            values = np.asarray(participant_scores)
            aggregate = {
                "outer_fold": fold, "model_name": model_name,
                "candidate_id": candidate.candidate_id,
                "complexity_rank": candidate.complexity_rank,
                "mean_participant_macro_balanced_accuracy": float(values.mean()),
                "participant_level_std": float(values.std(ddof=0)),
                "mean_pooled_window_balanced_accuracy": float(np.mean(pooled)),
            }
            aggregates.append(aggregate)
            candidate_oof[candidate.candidate_id] = oof
        selected = select_candidate(aggregates, float(nested_settings["selection_tolerance"]))
        candidate = _candidate_by_id(candidates, str(selected["candidate_id"]))
        scores_oof = candidate_oof[candidate.candidate_id][development_indices]
        if not np.isfinite(scores_oof).all():
            raise RuntimeError("Seçilen candidate OOF skorları eksik veya sonlu değil.")
        selected_oof[model_name] = scores_oof
        selected_candidates.append({**selected, "parameters": candidate.parameters})

        weights = compute_participant_condition_weights(development_metadata)
        pipeline = build_candidate_pipeline(candidate, int(full_settings["random_seed"]))
        started = perf_counter()
        warning_messages = fit_pipeline(
            pipeline, x_all[development_mask], y_all[development_mask], weights
        )
        fit_seconds = perf_counter() - started
        validate_scaler_fit(model_name, pipeline, x_all[development_mask], full_mean)
        prediction_started = perf_counter()
        y_pred, scores, score_type, threshold = predict_scores(
            model_name, pipeline, x_all[test_mask]
        )
        prediction_seconds = perf_counter() - prediction_started
        window_metrics = classification_metrics(y_all[test_mask], y_pred, scores)
        recording_metrics, _ = recording_level_metrics(
            test_metadata, y_all[test_mask], scores, score_type
        )
        convergence = convergence_status(warning_messages)
        convergence_count = (
            0 if convergence["convergence_warnings"] == ["none"]
            else len(convergence["convergence_warnings"])
        )
        for index, test_row in test_metadata.iterrows():
            outer_predictions.append({
                "outer_fold": fold, "participant_key": test_row["participant_key"],
                "experiment": int(test_row["experiment"]),
                "recording_key": test_row["recording_key"], "window_id": test_row["window_id"],
                "y_true": int(y_all[test_mask][index]), "model_name": model_name,
                "selected_candidate_id": candidate.candidate_id,
                "y_pred": int(y_pred[index]), "score": float(scores[index]),
                "score_type": score_type,
            })
        model_metrics.append({
            "engineering_label": "full_evaluation_fold_not_final_aggregate",
            "outer_fold": fold, "test_participant_key": test_participant,
            "model_name": model_name, "selected_candidate_id": candidate.candidate_id,
            "inner_mean_participant_macro_balanced_accuracy": selected[
                "mean_participant_macro_balanced_accuracy"
            ],
            "inner_participant_level_std": selected["participant_level_std"],
            "window_balanced_accuracy": window_metrics["balanced_accuracy"],
            "window_roc_auc": window_metrics["roc_auc"],
            "window_macro_f1": window_metrics["macro_f1"], "window_mcc": window_metrics["mcc"],
            "window_confusion_matrix": window_metrics["confusion_matrix"],
            **recording_metrics,
            "train_participant_count": split["train_participant_count"],
            "test_participant_count": split["test_participant_count"],
            "train_window_count": int(development_mask.sum()),
            "test_window_count": int(test_mask.sum()),
            "participant_overlap_count": split["participant_overlap_count"],
            "window_overlap_count": split["window_overlap_count"],
            "convergence_warning_count": convergence_count,
            "fit_seconds": fit_seconds, "prediction_seconds": prediction_seconds,
            "peak_rss_bytes": int(getattr(process.memory_info(), "peak_wset", process.memory_info().rss)),
            "decision_threshold": threshold,
        })
        model_fit_count += 1
        del pipeline, y_pred, scores, weights
        gc.collect()

    if len(inner_rows) != 60 or len(outer_predictions) != int(test_mask.sum()) * 3:
        raise RuntimeError("Fold çıktı satır sayıları beklenen kapsamla uyuşmuyor.")
    if len(set(development_indices)) != len(development_indices) or set(development_indices) & set(test_indices):
        raise RuntimeError("OOF source_row_index benzersizlik/test ayrımı başarısız.")
    if not np.array_equal(y_all[development_indices], y_all[development_mask]):
        raise RuntimeError("OOF y_true kaynak etiketleriyle uyuşmuyor.")
    for model_name in ("logistic_regression", "random_forest"):
        if np.any((selected_oof[model_name] < 0) | (selected_oof[model_name] > 1)):
            raise RuntimeError(f"{model_name} OOF olasılıkları [0,1] dışında.")
    row_mapping_hash = _row_mapping_sha256(
        development_indices, development_metadata["window_id"].astype(str).to_numpy()
    )
    folder.mkdir(parents=True, exist_ok=True)
    atomic_csv(folder / "inner_results.csv", inner_rows, list(inner_rows[0]))
    atomic_json(folder / "selected_candidates.json", {
        "outer_fold": fold, "run_signature": signature,
        "selected_candidates": selected_candidates,
    })
    arrays = {
        "source_row_index": development_indices,
        "y_true": y_all[development_indices].astype(np.int8),
        "inner_fold": oof_inner_fold,
        "logistic_regression_score": selected_oof["logistic_regression"],
        "linear_svm_score": selected_oof["linear_svm"],
        "random_forest_score": selected_oof["random_forest"],
        "model_names": np.asarray(MODEL_ORDER),
        "score_types": np.asarray([SCORE_TYPES[name] for name in MODEL_ORDER]),
        "selected_candidate_ids": np.asarray([
            next(row["candidate_id"] for row in selected_candidates if row["model_name"] == name)
            for name in MODEL_ORDER
        ]),
        "run_signature": np.asarray(signature),
        "source_features_sha256": np.asarray(hashes["features"]),
        "row_mapping_sha256": np.asarray(row_mapping_hash),
    }
    atomic_npz(folder / "selected_inner_oof_scores.npz", arrays)
    atomic_csv(folder / "outer_predictions.csv", outer_predictions, list(outer_predictions[0]))
    atomic_json(folder / "fold_metrics.json", {
        "outer_fold": fold, "test_participant_key": test_participant,
        "engineering_label": "single_fold_not_final_loso_performance",
        "models": model_metrics,
    })
    selected_ids = {row["model_name"]: row["candidate_id"] for row in selected_candidates}
    marker = write_complete_marker(
        folder,
        protocol_version=full_settings["protocol_version"],
        outer_fold=fold,
        test_participant_key=test_participant,
        run_signature=signature,
        source_hashes=hashes,
        model_names=list(MODEL_ORDER),
        selected_candidate_ids=selected_ids,
    )
    hashes_after = source_hashes(full_settings)
    if hashes_after != hashes:
        raise RuntimeError("Fold çalışması kaynak dosyaları değiştirdi.")
    scientific = validate_fold_checkpoint_against_sources(
        folder,
        fold=fold,
        test_participant_key=test_participant,
        source_features=full_settings["source_features"],
        inner_manifest=full_settings["inner_manifest"],
    )
    return {
        "status": "COMPLETED", "outer_fold": fold,
        "test_participant_key": test_participant, "run_signature": signature,
        "model_fit_count": model_fit_count, "checkpoint": marker,
        "scientific_validation": scientific,
        "convergence_warning_count": sum(
            int(row["convergence_warning_count"]) for row in inner_rows + model_metrics
        ),
    }


def require_all_checkpoints(
    full_settings: dict[str, Any], nested_settings: dict[str, Any]
) -> list[dict[str, Any]]:
    signature = build_run_signature(full_settings, nested_settings)
    hashes = source_hashes(full_settings)
    outer = pd.read_csv(full_settings["outer_manifest"])
    markers = []
    for fold in range(58):
        row = outer.loc[outer["outer_fold"] == fold].iloc[0]
        marker = verify_checkpoint(
            Path(full_settings["checkpoint_root"]) / f"fold_{fold:03d}",
            expected_run_signature=signature,
            expected_source_hashes=hashes,
            expected_counts=_checkpoint_expected_counts(
                int(row["train_window_count"]), int(row["test_window_count"])
            ),
        )
        if marker is None:
            raise RuntimeError(f"FULL_LOSO_INCOMPLETE: geçerli checkpoint eksik: fold {fold}")
        markers.append(marker)
    return markers


def _finalizing_csv(frame: pd.DataFrame, output: str | Path) -> None:
    path = Path(output)
    temporary = Path(str(path) + ".finalizing")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.17g")
    # Windows requires a writable descriptor for fsync; the file contents stay unchanged.
    with temporary.open("rb+") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _final_output_paths() -> dict[str, Path]:
    return {
        "inner": Path("outputs/metrics/full_loso_inner_results.csv"),
        "selected": Path("outputs/metrics/full_loso_selected_candidates.csv"),
        "participant": Path("outputs/metrics/full_loso_participant_metrics.csv"),
        "recording": Path("outputs/metrics/full_loso_recording_metrics.csv"),
        "summary": Path("outputs/metrics/full_loso_summary.json"),
        "predictions": Path("outputs/predictions/full_loso_predictions.csv"),
        "comparison_figure": Path("outputs/figures/full_loso_model_comparison.png"),
        "variability_figure": Path("outputs/figures/full_loso_participant_variability.png"),
    }


def _metric_bundle(frame: pd.DataFrame) -> dict[str, Any]:
    metrics = classification_metrics(
        frame["y_true"].to_numpy(int),
        frame["y_pred"].to_numpy(int),
        frame["score"].to_numpy(float),
    )
    metrics["pr_auc"] = float(average_precision_score(frame["y_true"], frame["score"]))
    return metrics


def _participant_and_recording_frames(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant_rows: list[dict[str, Any]] = []
    participant_keys = [
        "outer_fold", "participant_key", "experiment", "model_name",
        "selected_candidate_id", "score_type",
    ]
    for key, group in predictions.groupby(participant_keys, sort=True, dropna=False):
        metrics = _metric_bundle(group)
        participant_rows.append({
            **dict(zip(participant_keys, key, strict=True)),
            "window_count": len(group),
            "balanced_accuracy": metrics["balanced_accuracy"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "macro_f1": metrics["macro_f1"],
            "mcc": metrics["mcc"],
            "confusion_matrix": metrics["confusion_matrix"],
        })
    participants = pd.DataFrame(participant_rows).sort_values(
        ["outer_fold", "model_name"], kind="mergesort"
    ).reset_index(drop=True)

    recording_keys = participant_keys + ["recording_key"]
    grouped = predictions.groupby(recording_keys, sort=True, dropna=False)
    label_counts = grouped["y_true"].nunique()
    if not (label_counts == 1).all():
        raise RuntimeError("Final recording grubunda birden fazla gerçek etiket bulundu.")
    recordings = grouped.agg(
        y_true=("y_true", "first"), score=("score", "mean"),
        window_count=("window_id", "size"),
    ).reset_index()
    recordings["decision_threshold"] = recordings["score_type"].map({
        "probability": 0.5, "decision_function": 0.0,
    })
    if recordings["decision_threshold"].isna().any():
        raise RuntimeError("Final recording score_type değeri geçersiz.")
    recordings["y_pred"] = (
        recordings["score"] >= recordings["decision_threshold"]
    ).astype(np.int8)
    recordings = recordings.sort_values(
        ["outer_fold", "model_name", "recording_key"], kind="mergesort"
    ).reset_index(drop=True)
    return participants, recordings


def _bootstrap_mean_ci(
    values: np.ndarray, *, iterations: int, seed: int, confidence_level: float
) -> tuple[float, float]:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (58,) or not np.isfinite(vector).all():
        raise RuntimeError("Participant bootstrap tam 58 sonlu değer gerektirir.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(vector), size=(iterations, len(vector)))
    means = vector[indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _distribution(values: pd.Series) -> dict[str, float]:
    array = values.to_numpy(float)
    return {
        "minimum": float(array.min()), "median": float(np.median(array)),
        "maximum": float(array.max()), "mean": float(array.mean()),
        "standard_deviation": float(array.std(ddof=0)),
    }


def _validate_combined_frames(
    inner: pd.DataFrame,
    selected: pd.DataFrame,
    participants: pd.DataFrame,
    recordings: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    expected = {
        "inner": 3_480, "selected": 174, "participants": 174,
        "recordings": 1_764, "predictions": 243_456,
    }
    actual = {
        "inner": len(inner), "selected": len(selected), "participants": len(participants),
        "recordings": len(recordings), "predictions": len(predictions),
    }
    if actual != expected:
        raise RuntimeError(f"Final LOSO satır sayımları uyuşmuyor: {actual}")
    required_prediction_columns = {
        "outer_fold", "participant_key", "experiment", "recording_key", "window_id",
        "y_true", "model_name", "selected_candidate_id", "y_pred", "score", "score_type",
    }
    if set(predictions.columns) != required_prediction_columns:
        raise RuntimeError("Final prediction sütun şeması geçersiz.")
    if predictions["participant_key"].nunique() != 58:
        raise RuntimeError("Final prediction 58 participant içermiyor.")
    if predictions.duplicated(["model_name", "window_id"]).any():
        raise RuntimeError("Final prediction model/window anahtarı duplicate.")
    model_counts = predictions.groupby("model_name")["window_id"].agg(["size", "nunique"])
    if set(model_counts.index) != set(MODEL_ORDER) or not (model_counts == 81_152).all().all():
        raise RuntimeError("Her model tam 81.152 benzersiz outer-test penceresi içermelidir.")
    if not np.isfinite(predictions["score"].to_numpy(float)).all():
        raise RuntimeError("Final prediction skorlarında NaN/Inf bulundu.")
    for model in ("logistic_regression", "random_forest"):
        scores = predictions.loc[predictions["model_name"] == model, "score"].to_numpy(float)
        if np.any((scores < 0) | (scores > 1)):
            raise RuntimeError(f"{model} final olasılık skoru [0,1] dışında.")
    expected_types = pd.Series(SCORE_TYPES, name="score_type")
    actual_types = predictions.groupby("model_name")["score_type"].unique()
    if any(actual_types[model].tolist() != [expected_types[model]] for model in MODEL_ORDER):
        raise RuntimeError("Final prediction score_type kapsamı geçersiz.")
    text_columns = predictions.select_dtypes(include=["object", "string"])
    if text_columns.apply(lambda column: column.astype(str).str.contains(
        r"(?:[A-Za-z]:[\\/]|/Users/|/home/)", regex=True
    ).any()).any():
        raise RuntimeError("Final prediction mutlak kullanıcı yolu içeriyor.")


def _full_summary(
    *,
    inner: pd.DataFrame,
    selected: pd.DataFrame,
    participants: pd.DataFrame,
    recordings: pd.DataFrame,
    predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    full_settings: dict[str, Any],
    nested_settings: dict[str, Any],
    evaluation_settings: dict[str, Any],
    fold_marker_hashes: dict[str, str],
) -> dict[str, Any]:
    model_summaries: dict[str, Any] = {}
    for model_index, model in enumerate(MODEL_ORDER):
        participant = participants.loc[participants["model_name"] == model].copy()
        prediction = predictions.loc[predictions["model_name"] == model]
        recording = recordings.loc[recordings["model_name"] == model]
        ci_low, ci_high = _bootstrap_mean_ci(
            participant["balanced_accuracy"].to_numpy(float),
            iterations=int(evaluation_settings["bootstrap_iterations"]),
            seed=int(evaluation_settings["bootstrap_seed"]) + model_index,
            confidence_level=float(evaluation_settings["confidence_level"]),
        )
        experiment_rows = {}
        for experiment, group in participant.groupby("experiment", sort=True):
            experiment_rows[str(int(experiment))] = {
                "participant_count": len(group),
                "participant_macro_balanced_accuracy": float(group["balanced_accuracy"].mean()),
            }
        experiment_rows["difference_experiment3_minus_experiment2"] = float(
            experiment_rows["3"]["participant_macro_balanced_accuracy"]
            - experiment_rows["2"]["participant_macro_balanced_accuracy"]
        )
        frequencies = selected.loc[selected["model_name"] == model, "candidate_id"].value_counts()
        inner_selected = selected.loc[selected["model_name"] == model,
                                      "mean_participant_macro_balanced_accuracy"]
        low = participant.nsmallest(5, "balanced_accuracy")
        high = participant.nlargest(5, "balanced_accuracy")
        model_summaries[model] = {
            "participant_primary": {
                "participant_count": len(participant),
                "mean_balanced_accuracy": float(participant["balanced_accuracy"].mean()),
                "standard_deviation": float(participant["balanced_accuracy"].std(ddof=0)),
                "median_balanced_accuracy": float(participant["balanced_accuracy"].median()),
                "bootstrap_iterations": int(evaluation_settings["bootstrap_iterations"]),
                "bootstrap_confidence_level": float(evaluation_settings["confidence_level"]),
                "bootstrap_ci_low": ci_low, "bootstrap_ci_high": ci_high,
            },
            "participant_macro_secondary": {
                metric: float(participant[metric].mean())
                for metric in ("roc_auc", "pr_auc", "macro_f1", "mcc")
            },
            "pooled_window": _metric_bundle(prediction),
            "recording_level": _metric_bundle(recording),
            "experiment_sensitivity": experiment_rows,
            "candidate_frequencies": {
                str(candidate): int(count) for candidate, count in frequencies.sort_index().items()
            },
            "candidate_stability_fraction": float(frequencies.max() / 58),
            "inner_selected_score_distribution": _distribution(inner_selected),
            "outer_participant_score_distribution": _distribution(
                participant["balanced_accuracy"]
            ),
            "inner_minus_outer_mean_balanced_accuracy": float(
                inner_selected.mean() - participant["balanced_accuracy"].mean()
            ),
            "lowest_participant_performance": [
                {"participant_key": row.participant_key,
                 "balanced_accuracy": float(row.balanced_accuracy)}
                for row in low.itertuples()
            ],
            "highest_participant_performance": [
                {"participant_key": row.participant_key,
                 "balanced_accuracy": float(row.balanced_accuracy)}
                for row in high.itertuples()
            ],
        }
    inner_warning_count = int(inner["convergence_warning_count"].sum())
    outer_warning_count = int(fold_metrics["convergence_warning_count"].sum())
    return {
        "completion_status": "COMPLETE",
        "interpretation_label": "leakage_safe_uncalibrated_baseline_models",
        "outer_fold_count": 58,
        "run_signature": build_run_signature(full_settings, nested_settings),
        "source_hashes": source_hashes(full_settings),
        "row_counts": {
            "inner": len(inner), "selected": len(selected),
            "participant_metrics": len(participants),
            "recording_metrics": len(recordings), "predictions": len(predictions),
        },
        "model_fit_counts": {
            "inner": len(inner), "outer_refit": len(selected),
            "total_protocol": len(inner) + len(selected),
        },
        "convergence_warning_counts": {
            "inner": inner_warning_count, "outer": outer_warning_count,
            "total": inner_warning_count + outer_warning_count,
        },
        "timing_seconds": {
            "fit_total": float(inner["fit_seconds"].sum() + fold_metrics["fit_seconds"].sum()),
            "prediction_total": float(
                inner["prediction_seconds"].sum() + fold_metrics["prediction_seconds"].sum()
            ),
        },
        "peak_rss_bytes": int(fold_metrics["peak_rss_bytes"].max()),
        "total_oof_rows_across_checkpoints": 4_625_664,
        "fold_marker_hashes": fold_marker_hashes,
        "models": model_summaries,
    }


def verify_full_loso_complete(
    full_settings: dict[str, Any], nested_settings: dict[str, Any]
) -> dict[str, Any] | None:
    marker_path = Path("outputs/checkpoints/full_loso_complete.json")
    if not marker_path.is_file():
        return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT full_loso_complete.json: {error}") from error
    if marker.get("completion_status") != "COMPLETE" or marker.get("validated_fold_count") != 58:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full LOSO completion marker geçersiz")
    if marker.get("run_signature") != build_run_signature(full_settings, nested_settings):
        raise CorruptCheckpointError("SIGNATURE_MISMATCH: full LOSO marker imzası uyuşmuyor")
    if marker.get("source_hashes") != source_hashes(full_settings):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full LOSO kaynak hash'i uyuşmuyor")
    outputs = _final_output_paths()
    for name, path in outputs.items():
        if not path.is_file() or marker.get("combined_file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full LOSO final dosyası: {name}")
    expected_rows = {
        "inner": 3_480, "selected": 174, "participant": 174,
        "recording": 1_764, "predictions": 243_456,
    }
    for name, count in expected_rows.items():
        if csv_row_count(outputs[name]) != count:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full LOSO satır sayısı: {name}")
    return marker


def finalize_full_loso(
    full_settings: dict[str, Any], nested_settings: dict[str, Any],
    evaluation_settings: dict[str, Any],
) -> dict[str, Any]:
    """Yalnızca 58 doğrulanmış checkpoint sonrası birleşik çıktıları atomik üretir."""
    markers = require_all_checkpoints(full_settings, nested_settings)
    verified = verify_full_loso_complete(full_settings, nested_settings)
    if verified is not None:
        return {"status": "VERIFIED_COMPLETE", "completion_marker": verified}
    root = Path(full_settings["checkpoint_root"])
    inner_frames = []
    prediction_frames = []
    selected_rows = []
    metric_rows = []
    for fold in range(58):
        folder = root / f"fold_{fold:03d}"
        inner_frames.append(pd.read_csv(folder / "inner_results.csv"))
        prediction_frames.append(pd.read_csv(folder / "outer_predictions.csv"))
        selected = json.loads((folder / "selected_candidates.json").read_text(encoding="utf-8"))
        selected_rows.extend(selected["selected_candidates"])
        metrics = json.loads((folder / "fold_metrics.json").read_text(encoding="utf-8"))
        metric_rows.extend(metrics["models"])
    inner = pd.concat(inner_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    selected_frame = pd.DataFrame(selected_rows)
    metrics_frame = pd.DataFrame(metric_rows)
    participants, recordings = _participant_and_recording_frames(predictions)
    _validate_combined_frames(inner, selected_frame, participants, recordings, predictions)
    outputs = _final_output_paths()
    _finalizing_csv(inner, outputs["inner"])
    _finalizing_csv(selected_frame, outputs["selected"])
    _finalizing_csv(participants, outputs["participant"])
    _finalizing_csv(recordings, outputs["recording"])
    _finalizing_csv(predictions, outputs["predictions"])
    fold_marker_hashes = {
        f"fold_{fold:03d}": file_sha256(root / f"fold_{fold:03d}" / "complete.json")
        for fold in range(58)
    }
    summary = _full_summary(
        inner=inner, selected=selected_frame, participants=participants,
        recordings=recordings, predictions=predictions, fold_metrics=metrics_frame,
        full_settings=full_settings, nested_settings=nested_settings,
        evaluation_settings=evaluation_settings, fold_marker_hashes=fold_marker_hashes,
    )
    atomic_json(outputs["summary"], summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for output, title in (
        (outputs["comparison_figure"], "Full LOSO model comparison"),
        (outputs["variability_figure"], "Participant performance variability"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        participants.boxplot(column="balanced_accuracy", by="model_name", ax=axis)
        axis.set_title(title)
        figure.suptitle("")
        temporary = Path(str(output) + ".finalizing")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(temporary, format="png", dpi=160, bbox_inches="tight")
        plt.close(figure)
        os.replace(temporary, output)
    complete = {
        **summary,
        "combined_file_sha256": {name: file_sha256(path) for name, path in outputs.items()},
        "validated_fold_count": len(markers),
    }
    atomic_json("outputs/checkpoints/full_loso_complete.json", complete)
    return {"status": "COMPLETED", "completion_marker": complete}
