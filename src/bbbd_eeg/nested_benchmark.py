"""İki outer fold üzerinde sızıntı güvenli nested group-CV mühendislik benchmark'ı."""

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

from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.hyperparameter_search import (
    MODEL_ORDER,
    Candidate,
    build_candidate_grid,
    build_candidate_pipeline,
    candidate_plan_payload,
    candidate_plan_sha256,
    participant_macro_balanced_accuracy,
    select_candidate,
)
from bbbd_eeg.model_pilot import file_sha256, load_pilot_frame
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
from bbbd_eeg.rbf_benchmark import run_rbf_scaling_benchmark


INNER_DYNAMIC = ("fit_seconds", "prediction_seconds", "approx_peak_rss_bytes")
OUTER_DYNAMIC = ("fit_seconds", "prediction_seconds", "approx_peak_rss_bytes")
RBF_DYNAMIC = ("fit_seconds", "prediction_seconds", "approx_peak_rss_bytes")


def nested_split_masks(
    metadata: pd.DataFrame,
    assignments: pd.DataFrame,
    outer_test_participant: str,
    inner_fold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Outer testi dışarıda tutup inner train/validation participant maskelerini kurar."""
    validation_participants = set(
        assignments.loc[assignments["inner_fold"] == inner_fold, "participant_key"].astype(str)
    )
    development_participants = set(assignments["participant_key"].astype(str))
    training_participants = development_participants - validation_participants
    if outer_test_participant in development_participants:
        raise ValueError("Outer test participant inner manifestte bulunamaz.")
    if not training_participants or not validation_participants or training_participants & validation_participants:
        raise ValueError("Inner train/validation participant ayrımı geçersiz.")
    participant_values = metadata["participant_key"].astype(str)
    train_mask = participant_values.isin(training_participants).to_numpy()
    validation_mask = participant_values.isin(validation_participants).to_numpy()
    if np.any(train_mask & validation_mask):
        raise RuntimeError("Inner train/validation satır maskeleri kesişiyor.")
    return train_mask, validation_mask


def _atomic_csv(frame: pd.DataFrame, path: str | Path) -> None:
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


def normalized_csv_sha256(path: str | Path, dynamic_columns: tuple[str, ...]) -> str:
    frame = pd.read_csv(path)
    stable = frame.drop(columns=[column for column in dynamic_columns if column in frame])
    stream = io.StringIO(newline="")
    stable.to_csv(stream, index=False, lineterminator="\n", float_format="%.17g")
    return hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()


def normalized_prediction_frame_sha256(frame: pd.DataFrame) -> str:
    stable = frame.copy()
    stable["score"] = stable["score"].astype(float).round(12)
    stable = stable.sort_values(["outer_fold", "model_name", "window_id"], kind="mergesort")
    stream = io.StringIO(newline="")
    stable.to_csv(stream, index=False, lineterminator="\n", float_format="%.12g")
    return hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()


def _candidate_for_id(candidates: list[Candidate], candidate_id: str) -> Candidate:
    matches = [candidate for candidate in candidates if candidate.candidate_id == candidate_id]
    if len(matches) != 1:
        raise ValueError(f"Candidate kimliği benzersiz bulunamadı: {candidate_id}")
    return matches[0]


def _peak_rss(process: psutil.Process) -> int:
    info = process.memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def _time_estimates(inner: pd.DataFrame, outer: pd.DataFrame) -> dict[str, Any]:
    estimates: dict[str, Any] = {}
    for model_name in MODEL_ORDER:
        by_outer = []
        for outer_fold in sorted(outer["outer_fold"].unique()):
            inner_time = inner.loc[
                (inner["model_name"] == model_name) & (inner["outer_fold"] == outer_fold),
                ["fit_seconds", "prediction_seconds"],
            ].to_numpy().sum()
            outer_time = outer.loc[
                (outer["model_name"] == model_name) & (outer["outer_fold"] == outer_fold),
                ["fit_seconds", "prediction_seconds"],
            ].to_numpy().sum()
            by_outer.append(float(inner_time + outer_time))
        estimates[model_name] = {
            "observed_outer_fold_seconds": by_outer,
            "mean_seconds_per_outer_fold": float(np.mean(by_outer)),
            "maximum_seconds_per_outer_fold": float(np.max(by_outer)),
            "estimated_58_fold_seconds_mean": float(np.mean(by_outer) * 58),
            "estimated_58_fold_seconds_conservative": float(np.max(by_outer) * 58),
        }
    estimates["all_three_models_sequential"] = {
        "estimated_58_fold_seconds_mean": sum(
            estimates[name]["estimated_58_fold_seconds_mean"] for name in MODEL_ORDER
        ),
        "estimated_58_fold_seconds_conservative": sum(
            estimates[name]["estimated_58_fold_seconds_conservative"] for name in MODEL_ORDER
        ),
        "excluded_components": ["calibration", "ensemble", "cross_experiment"],
    }
    return estimates


def run_nested_engineering_benchmark(
    settings: dict[str, Any],
    *,
    inner_output: str | Path,
    outer_output: str | Path,
    rbf_output: str | Path,
    predictions_output: str | Path,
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
        raise ValueError("Nested benchmark kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))
    outer_manifest = pd.read_csv(source_paths["outer"])
    inner_manifest = pd.read_csv(source_paths["inner"])
    selected_outer = outer_manifest.loc[
        outer_manifest["outer_fold"].isin(settings["outer_folds"])
    ].sort_values("outer_fold", kind="mergesort")
    if selected_outer["outer_fold"].tolist() != settings["outer_folds"]:
        raise ValueError("Nested benchmark outer fold 0 ve 30'u bulamadı.")
    candidates = build_candidate_grid(settings)
    plan_first = candidate_plan_payload(candidates, settings["outer_folds"], settings["inner_folds"])
    plan_second = candidate_plan_payload(build_candidate_grid(settings), settings["outer_folds"], settings["inner_folds"])
    plan_hash = candidate_plan_sha256(plan_first)
    if plan_hash != candidate_plan_sha256(plan_second):
        raise RuntimeError("Candidate/fold planı deterministik değil.")

    frame = load_pilot_frame(source_paths["features"])
    x_all, y_all = extract_features_and_labels(frame)
    metadata = frame[[
        "window_id", "recording_key", "participant_key", "experiment", "condition",
        "start_sample",
    ]].copy()
    del frame
    full_mean = np.mean(x_all, axis=0)
    process = psutil.Process()
    benchmark_started = perf_counter()
    inner_rows: list[dict[str, Any]] = []
    outer_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    selected_candidates: list[dict[str, Any]] = []
    selected_candidate_ids: dict[tuple[int, str], str] = {}
    total_leakage = 0

    participant_values = metadata["participant_key"].astype(str)
    for outer_row in selected_outer.itertuples(index=False):
        test_participant = str(outer_row.test_participant_key)
        test_mask = participant_values.to_numpy() == test_participant
        development_mask = ~test_mask
        development_participants = set(participant_values[development_mask])
        assignments = inner_manifest.loc[inner_manifest["outer_fold"] == outer_row.outer_fold]
        if set(assignments["participant_key"].astype(str)) != development_participants:
            raise ValueError("Inner manifest outer-training participant kümesiyle uyuşmuyor.")
        test_metadata = metadata.loc[test_mask].reset_index(drop=True)
        x_test, y_test = x_all[test_mask], y_all[test_mask]
        development_feature_mean = np.mean(x_all[development_mask], axis=0)

        for model_name in MODEL_ORDER:
            model_candidates = [candidate for candidate in candidates if candidate.model_name == model_name]
            aggregate_rows = []
            for candidate in model_candidates:
                participant_scores: list[float] = []
                pooled_scores: list[float] = []
                for inner_fold in range(int(settings["inner_folds"])):
                    train_mask, validation_mask = nested_split_masks(
                        metadata, assignments, test_participant, inner_fold
                    )
                    train_metadata = metadata.loc[train_mask].reset_index(drop=True)
                    validation_metadata = metadata.loc[validation_mask].reset_index(drop=True)
                    split = validate_participant_split(train_metadata, validation_metadata)
                    if test_participant in set(train_metadata["participant_key"]) | set(validation_metadata["participant_key"]):
                        raise RuntimeError("Outer test participant inner değerlendirmeye sızdı.")
                    total_leakage += split["participant_overlap_count"] + split["window_overlap_count"]
                    x_train, y_train = x_all[train_mask], y_all[train_mask]
                    x_validation, y_validation = x_all[validation_mask], y_all[validation_mask]
                    weights = compute_participant_condition_weights(train_metadata)
                    pipeline = build_candidate_pipeline(candidate, int(settings["random_seed"]))
                    started = perf_counter()
                    warning_messages = fit_pipeline(pipeline, x_train, y_train, weights)
                    convergence = convergence_status(warning_messages)
                    convergence_warning_count = (
                        0 if convergence["convergence_warnings"] == ["none"]
                        else len(convergence["convergence_warnings"])
                    )
                    fit_seconds = perf_counter() - started
                    scaler = validate_scaler_fit(
                        model_name, pipeline, x_train, development_feature_mean
                    )
                    prediction_started = perf_counter()
                    y_pred, scores, score_type, _ = predict_scores(
                        model_name, pipeline, x_validation
                    )
                    prediction_seconds = perf_counter() - prediction_started
                    metrics = classification_metrics(y_validation, y_pred, scores)
                    macro_mean, _, per_participant = participant_macro_balanced_accuracy(
                        validation_metadata, y_validation, y_pred
                    )
                    participant_scores.extend(per_participant.values())
                    pooled_scores.append(metrics["balanced_accuracy"])
                    inner_rows.append({
                        "outer_fold": int(outer_row.outer_fold), "model_name": model_name,
                        "candidate_id": candidate.candidate_id, "complexity_rank": candidate.complexity_rank,
                        "candidate_parameters": json.dumps(candidate.parameters, sort_keys=True, separators=(",", ":")),
                        "inner_fold": inner_fold,
                        "train_participant_count": split["train_participant_count"],
                        "validation_participant_count": split["test_participant_count"],
                        "train_window_count": len(train_metadata),
                        "validation_window_count": len(validation_metadata),
                        "participant_overlap_count": split["participant_overlap_count"],
                        "window_overlap_count": split["window_overlap_count"],
                        "sample_weight_mean": float(np.mean(weights)),
                        "participant_macro_balanced_accuracy": macro_mean,
                        "pooled_window_balanced_accuracy": metrics["balanced_accuracy"],
                        "roc_auc": metrics["roc_auc"], "macro_f1": metrics["macro_f1"],
                        "mcc": metrics["mcc"], "fit_seconds": fit_seconds,
                        "prediction_seconds": prediction_seconds,
                        "approx_peak_rss_bytes": _peak_rss(process),
                        "convergence_warning_count": convergence_warning_count,
                        "scaler_matches_inner_training_mean": scaler["matches_training_mean"],
                        "validation_participant_scores": json.dumps(per_participant, sort_keys=True, separators=(",", ":")),
                    })
                    del pipeline, x_train, x_validation, y_train, y_validation, weights, y_pred, scores
                    gc.collect()
                participant_array = np.asarray(participant_scores, dtype=float)
                aggregate = {
                    "outer_fold": int(outer_row.outer_fold), "model_name": model_name,
                    "candidate_id": candidate.candidate_id,
                    "complexity_rank": candidate.complexity_rank,
                    "mean_participant_macro_balanced_accuracy": float(participant_array.mean()),
                    "participant_level_std": float(participant_array.std(ddof=0)),
                    "mean_pooled_window_balanced_accuracy": float(np.mean(pooled_scores)),
                    "participant_score_count": len(participant_array),
                }
                aggregate_rows.append(aggregate)
                candidate_summaries.append(aggregate)
            selected = select_candidate(aggregate_rows, float(settings["selection_tolerance"]))
            if selected != select_candidate(list(reversed(aggregate_rows)), float(settings["selection_tolerance"])):
                raise RuntimeError("Gerçek candidate sıralaması sıra bağımsız deterministik değil.")
            candidate = _candidate_for_id(candidates, str(selected["candidate_id"]))
            selected_candidates.append(dict(selected))
            selected_candidate_ids[(int(outer_row.outer_fold), model_name)] = candidate.candidate_id

            development_metadata = metadata.loc[development_mask].reset_index(drop=True)
            split = validate_participant_split(development_metadata, test_metadata)
            total_leakage += split["participant_overlap_count"] + split["window_overlap_count"]
            x_development, y_development = x_all[development_mask], y_all[development_mask]
            weights = compute_participant_condition_weights(development_metadata)
            pipeline = build_candidate_pipeline(candidate, int(settings["random_seed"]))
            started = perf_counter()
            warning_messages = fit_pipeline(pipeline, x_development, y_development, weights)
            fit_seconds = perf_counter() - started
            scaler = validate_scaler_fit(model_name, pipeline, x_development, full_mean)
            prediction_started = perf_counter()
            y_pred, scores, score_type, threshold = predict_scores(model_name, pipeline, x_test)
            prediction_seconds = perf_counter() - prediction_started
            window_metrics = classification_metrics(y_test, y_pred, scores)
            recording_metrics, _ = recording_level_metrics(test_metadata, y_test, scores, score_type)
            convergence = convergence_status(warning_messages)
            convergence_warning_count = (
                0 if convergence["convergence_warnings"] == ["none"]
                else len(convergence["convergence_warnings"])
            )
            for index, row in test_metadata.iterrows():
                prediction_rows.append({
                    "protocol_version": settings["protocol_version"],
                    "outer_fold": int(outer_row.outer_fold), "participant_key": row["participant_key"],
                    "experiment": int(row["experiment"]), "recording_key": row["recording_key"],
                    "window_id": row["window_id"], "y_true": int(y_test[index]),
                    "y_pred": int(y_pred[index]), "score": float(scores[index]),
                    "score_type": score_type, "model_name": model_name,
                    "selected_candidate_id": candidate.candidate_id,
                })
            outer_rows.append({
                "analysis_label": "two_participant_nested_engineering_benchmark",
                "outer_fold": int(outer_row.outer_fold), "test_participant_key": test_participant,
                "test_experiment": int(outer_row.test_experiment), "model_name": model_name,
                "selected_candidate_id": candidate.candidate_id,
                "selected_candidate_parameters": json.dumps(candidate.parameters, sort_keys=True, separators=(",", ":")),
                "inner_mean_participant_macro_balanced_accuracy": selected[
                    "mean_participant_macro_balanced_accuracy"
                ],
                "inner_participant_level_std": selected["participant_level_std"],
                "participant_overlap_count": split["participant_overlap_count"],
                "window_overlap_count": split["window_overlap_count"],
                "train_window_count": len(development_metadata), "test_window_count": len(test_metadata),
                "score_type": score_type, "decision_threshold": threshold,
                "window_balanced_accuracy": window_metrics["balanced_accuracy"],
                "window_roc_auc": window_metrics["roc_auc"], "window_macro_f1": window_metrics["macro_f1"],
                "window_mcc": window_metrics["mcc"], **recording_metrics,
                "fit_seconds": fit_seconds, "prediction_seconds": prediction_seconds,
                "approx_peak_rss_bytes": _peak_rss(process),
                "convergence_warning_count": convergence_warning_count,
                "scaler_matches_outer_training_mean": scaler["matches_training_mean"],
            })
            del pipeline, x_development, y_development, weights, y_pred, scores
            gc.collect()

    inner_frame = pd.DataFrame(inner_rows).sort_values(
        ["outer_fold", "model_name", "candidate_id", "inner_fold"], kind="mergesort"
    ).reset_index(drop=True)
    outer_frame = pd.DataFrame(outer_rows).sort_values(
        ["outer_fold", "model_name"], kind="mergesort"
    ).reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["outer_fold", "model_name", "window_id"], kind="mergesort"
    ).reset_index(drop=True)
    first_prediction_hash = normalized_prediction_frame_sha256(predictions)
    repeated_prediction_rows: list[dict[str, Any]] = []
    for outer_row in selected_outer.itertuples(index=False):
        test_participant = str(outer_row.test_participant_key)
        test_mask = participant_values.to_numpy() == test_participant
        development_mask = ~test_mask
        development_metadata = metadata.loc[development_mask].reset_index(drop=True)
        test_metadata = metadata.loc[test_mask].reset_index(drop=True)
        weights = compute_participant_condition_weights(development_metadata)
        for model_name in MODEL_ORDER:
            candidate = _candidate_for_id(
                candidates, selected_candidate_ids[(int(outer_row.outer_fold), model_name)]
            )
            pipeline = build_candidate_pipeline(candidate, int(settings["random_seed"]))
            fit_pipeline(pipeline, x_all[development_mask], y_all[development_mask], weights)
            y_pred, scores, score_type, _ = predict_scores(model_name, pipeline, x_all[test_mask])
            y_test = y_all[test_mask]
            for index, row in test_metadata.iterrows():
                repeated_prediction_rows.append({
                    "protocol_version": settings["protocol_version"],
                    "outer_fold": int(outer_row.outer_fold), "participant_key": row["participant_key"],
                    "experiment": int(row["experiment"]), "recording_key": row["recording_key"],
                    "window_id": row["window_id"], "y_true": int(y_test[index]),
                    "y_pred": int(y_pred[index]), "score": float(scores[index]),
                    "score_type": score_type, "model_name": model_name,
                    "selected_candidate_id": candidate.candidate_id,
                })
            del pipeline, y_pred, scores
            gc.collect()
    repeated_predictions = pd.DataFrame(repeated_prediction_rows, columns=predictions.columns)
    repeated_prediction_hash = normalized_prediction_frame_sha256(repeated_predictions)
    if repeated_prediction_hash != first_prediction_hash:
        raise RuntimeError("Seçilen outer modeller normalize tahmin determinizmini sağlayamadı.")
    rbf_frame = run_rbf_scaling_benchmark(
        x_all, y_all, metadata, inner_manifest, settings["rbf_scaling"], int(settings["random_seed"])
    )
    _atomic_csv(inner_frame, inner_output)
    _atomic_csv(outer_frame, outer_output)
    _atomic_csv(rbf_frame, rbf_output)
    _atomic_csv(predictions, predictions_output)
    hashes_after = {name: file_sha256(path) for name, path in source_paths.items()}
    if hashes_after != hashes_before:
        raise RuntimeError("Nested benchmark kaynak features/fold manifestini değiştirdi.")
    output_hashes = {
        "candidate_plan_sha256": plan_hash,
        "normalized_inner_results_sha256": normalized_csv_sha256(inner_output, INNER_DYNAMIC),
        "normalized_outer_results_sha256": normalized_csv_sha256(outer_output, OUTER_DYNAMIC),
        "normalized_rbf_results_sha256": normalized_csv_sha256(rbf_output, RBF_DYNAMIC),
        "normalized_outer_predictions_sha256": first_prediction_hash,
    }
    elapsed = perf_counter() - benchmark_started
    candidate_closeness = []
    for (outer_fold, model_name), group in pd.DataFrame(candidate_summaries).groupby(
        ["outer_fold", "model_name"], sort=True
    ):
        best = group["mean_participant_macro_balanced_accuracy"].max()
        candidate_closeness.append({
            "outer_fold": int(outer_fold), "model_name": model_name,
            "best_minus_worst": float(best - group["mean_participant_macro_balanced_accuracy"].min()),
            "within_0_01_of_best": sorted(group.loc[
                best - group["mean_participant_macro_balanced_accuracy"] <= 0.01, "candidate_id"
            ].tolist()),
        })
    summary = {
        "analysis_label": "nested_engineering_benchmark_not_final_comparison",
        "protocol_version": settings["protocol_version"],
        "outer_folds": settings["outer_folds"], "inner_folds": settings["inner_folds"],
        "feature_count": len(feature_names()), "metadata_columns_used_as_features": [],
        "candidate_plan_deterministic": True, "candidate_selection_deterministic": True,
        "selected_outer_prediction_deterministic": True,
        "candidate_summaries": candidate_summaries, "selected_candidates": selected_candidates,
        "candidate_closeness": candidate_closeness,
        "inner_fit_counts_by_model": {
            name: int((inner_frame["model_name"] == name).sum()) for name in MODEL_ORDER
        },
        "outer_results": outer_frame.to_dict(orient="records"),
        "participant_and_window_leakage_count": total_leakage,
        "runtime_seconds": elapsed, "peak_rss_bytes": _peak_rss(process),
        "time_estimates": _time_estimates(inner_frame, outer_frame),
        "rbf_scaling_results": rbf_frame.to_dict(orient="records"),
        "rbf_in_primary_candidate_grid": False,
        "calibration_or_ensemble_performed": False,
        "cross_experiment_performed": False,
        "global_feature_selection_performed": False,
        "model_artifacts_written": False,
        "source_hashes_before": hashes_before, "source_hashes_after": hashes_after,
        "source_files_unchanged": True, "deterministic_output_hashes": output_hashes,
        "limitations": [
            "Only two outer participants were evaluated; results are not final LOSO performance.",
            "RBF-SVM results are a scalability check and not a scientific model comparison.",
            "Time estimates exclude calibration, ensemble, and cross-experiment analyses.",
        ],
    }
    _atomic_json(summary, summary_output)
    return summary
