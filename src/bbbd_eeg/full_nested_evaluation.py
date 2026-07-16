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

from bbbd_eeg.evaluation_checkpoint import (
    atomic_csv,
    atomic_json,
    atomic_npz,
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
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def finalize_full_loso(
    full_settings: dict[str, Any], nested_settings: dict[str, Any]
) -> dict[str, Any]:
    """Yalnızca 58 doğrulanmış checkpoint sonrası birleşik çıktıları atomik üretir."""
    markers = require_all_checkpoints(full_settings, nested_settings)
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
    participant_columns = [
        column for column in metrics_frame.columns
        if column not in {"recording_balanced_accuracy", "recording_roc_auc", "recording_count"}
    ]
    recording_columns = [
        "outer_fold", "test_participant_key", "model_name", "selected_candidate_id",
        "recording_balanced_accuracy", "recording_roc_auc", "recording_count",
    ]
    outputs = {
        "inner": Path("outputs/metrics/full_loso_inner_results.csv"),
        "selected": Path("outputs/metrics/full_loso_selected_candidates.csv"),
        "participant": Path("outputs/metrics/full_loso_participant_metrics.csv"),
        "recording": Path("outputs/metrics/full_loso_recording_metrics.csv"),
        "predictions": Path("outputs/predictions/full_loso_predictions.csv"),
    }
    _finalizing_csv(inner, outputs["inner"])
    _finalizing_csv(selected_frame, outputs["selected"])
    _finalizing_csv(metrics_frame[participant_columns], outputs["participant"])
    _finalizing_csv(metrics_frame[recording_columns], outputs["recording"])
    _finalizing_csv(predictions, outputs["predictions"])
    summary = {
        "completion_status": "COMPLETE", "outer_fold_count": 58,
        "run_signature": build_run_signature(full_settings, nested_settings),
        "source_hashes": source_hashes(full_settings),
        "row_counts": {
            "inner": len(inner), "selected": len(selected_frame),
            "participant_metrics": len(metrics_frame),
            "recording_metrics": len(metrics_frame), "predictions": len(predictions),
        },
        "fold_marker_hashes": {
            f"fold_{fold:03d}": file_sha256(root / f"fold_{fold:03d}" / "complete.json")
            for fold in range(58)
        },
    }
    atomic_json("outputs/metrics/full_loso_summary.json", summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for output, column, title in (
        ("outputs/figures/full_loso_model_comparison.png", "window_balanced_accuracy", "Full LOSO model comparison"),
        ("outputs/figures/full_loso_participant_variability.png", "window_balanced_accuracy", "Participant variability"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        metrics_frame.boxplot(column=column, by="model_name", ax=axis)
        axis.set_title(title)
        figure.suptitle("")
        temporary = Path(output + ".finalizing")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(temporary, format="png", dpi=160, bbox_inches="tight")
        plt.close(figure)
        os.replace(temporary, output)
    complete = {
        **summary,
        "combined_file_sha256": {
            str(path): file_sha256(path) for path in outputs.values()
        } | {"outputs/metrics/full_loso_summary.json": file_sha256(
            "outputs/metrics/full_loso_summary.json"
        )},
        "validated_fold_count": len(markers),
    }
    atomic_json("outputs/checkpoints/full_loso_complete.json", complete)
    return complete
