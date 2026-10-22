"""Atomic two-fold soft-voting pilot from stored group-disjoint scores only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bbbd_eeg.calibration import apply_calibrator, fit_calibrator
from bbbd_eeg.calibration_pilot import CALIBRATION_FOLD_FILES
from bbbd_eeg.evaluation_checkpoint import (
    FOLD_FILES,
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_csv,
    atomic_json,
    csv_row_count,
    file_sha256,
    validate_oof_npz,
)
from bbbd_eeg.full_nested_evaluation import MODEL_ORDER, _row_mapping_sha256
from bbbd_eeg.soft_voting import (
    WEIGHT_SELECTION_COLUMNS,
    align_model_predictions,
    choose_weight,
    ensemble_probability,
    evaluate_weight_candidates,
    generate_weight_candidates,
    probability_metric_row,
)


SOFT_VOTING_FOLD_FILES = (
    "weight_selection_results.csv",
    "selected_weights.json",
    "ensemble_outer_predictions.csv",
    "ensemble_metrics.json",
)
OUTER_PREDICTION_COLUMNS = (
    "outer_fold", "participant_key", "experiment", "recording_key", "window_id",
    "y_true", "p_lr", "p_svm", "p_rf", "w_lr", "w_svm", "w_rf",
    "ensemble_probability", "ensemble_prediction",
)
SELECTED_WEIGHT_COLUMNS = (
    "outer_fold", "test_participant_key", "weight_id", "w_lr", "w_svm", "w_rf",
    "participant_count", "participant_macro_brier", "participant_macro_log_loss",
    "participant_macro_ece", "participant_brier_std", "pooled_brier",
    "pooled_log_loss", "pooled_ece", "roc_auc", "balanced_accuracy",
    "macro_f1", "mcc", "uniform_distance", "is_single_model",
)
METRIC_COLUMNS = (
    "outer_fold", "test_participant_key", "comparison_id", "weight_id",
    "brier", "log_loss", "ece", "roc_auc", "balanced_accuracy", "macro_f1",
    "mcc", "recording_brier", "recording_log_loss", "recording_ece",
    "recording_balanced_accuracy", "recording_roc_auc",
)


def soft_voting_config_sha256(settings: dict[str, Any]) -> str:
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def soft_voting_run_signature(settings: dict[str, Any]) -> str:
    payload = {
        "protocol_version": settings["protocol_version"],
        "base_loso_run_signature": settings["base_loso_run_signature"],
        "calibration_run_signature": settings["calibration_run_signature"],
        "calibration_config_sha256": settings["calibration_config_sha256"],
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "weight_columns": list(WEIGHT_SELECTION_COLUMNS),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _global_source_paths(settings: dict[str, Any]) -> dict[str, str]:
    return {
        "inner_manifest": settings["inner_manifest"],
        "full_loso_predictions": settings["full_loso_predictions"],
        "full_loso_complete": settings["full_loso_complete"],
        "full_calibration_selected_methods": settings["full_calibration_selected_methods"],
        "full_calibration_predictions": settings["full_calibration_predictions"],
        "full_calibration_summary": settings["full_calibration_summary"],
        "full_calibration_complete": settings["full_calibration_complete"],
    }


def soft_voting_source_hashes(settings: dict[str, Any], fold: int) -> dict[str, str]:
    paths: dict[str, str | Path] = _global_source_paths(settings)
    paths.update({
        "source_loso_fold_complete": (
            Path(settings["full_loso_checkpoint_root"])
            / f"fold_{fold:03d}" / "complete.json"
        ),
        "source_calibration_fold_complete": (
            Path(settings["full_calibration_checkpoint_root"])
            / f"fold_{fold:03d}" / "complete.json"
        ),
    })
    actual = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        name: settings[f"{name}_sha256"]
        for name in _global_source_paths(settings)
    }
    mismatched = [name for name, digest in expected.items() if actual[name] != digest]
    if mismatched:
        raise ValueError("Soft-voting kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))
    return actual


def _verify_marker_files(root: Path, marker: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        path = root / name
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: kaynak dosya {path}")


def _verify_source_checkpoints(
    settings: dict[str, Any], fold: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    loso_complete = json.loads(Path(settings["full_loso_complete"]).read_text(encoding="utf-8"))
    calibration_complete = json.loads(
        Path(settings["full_calibration_complete"]).read_text(encoding="utf-8")
    )
    name = f"fold_{fold:03d}"
    loso_root = Path(settings["full_loso_checkpoint_root"]) / name
    calibration_root = Path(settings["full_calibration_checkpoint_root"]) / name
    loso_marker = json.loads((loso_root / "complete.json").read_text(encoding="utf-8"))
    calibration_marker = json.loads(
        (calibration_root / "complete.json").read_text(encoding="utf-8")
    )
    if loso_marker.get("run_signature") != settings["base_loso_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: source LOSO fold")
    if calibration_marker.get("base_loso_run_signature") != settings["base_loso_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: source calibration LOSO")
    if calibration_marker.get("calibration_run_signature") != settings["calibration_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: source calibration")
    if calibration_marker.get("calibration_config_sha256") != settings["calibration_config_sha256"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: source calibration config")
    if calibration_marker.get("full_calibration_run_signature") != settings[
        "full_calibration_run_signature"
    ]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: source full calibration")
    if loso_complete.get("fold_marker_hashes", {}).get(name) != file_sha256(
        loso_root / "complete.json"
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: LOSO fold marker hash")
    if calibration_complete.get("fold_marker_sha256", {}).get(name) != file_sha256(
        calibration_root / "complete.json"
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration fold marker hash")
    _verify_marker_files(loso_root, loso_marker, FOLD_FILES)
    validate_oof_npz(loso_root / "selected_inner_oof_scores.npz")
    _verify_marker_files(calibration_root, calibration_marker, CALIBRATION_FOLD_FILES)
    return loso_marker, calibration_marker


def _full_loso_metadata(settings: dict[str, Any]) -> pd.DataFrame:
    columns = [
        "outer_fold", "participant_key", "experiment", "recording_key",
        "window_id", "y_true", "model_name",
    ]
    frame = pd.read_csv(settings["full_loso_predictions"], usecols=columns)
    frame = frame.loc[frame["model_name"] == "logistic_regression"].reset_index(drop=True)
    if len(frame) != 81_152 or frame["window_id"].duplicated().any():
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: LOSO canonical window metadata")
    frame["source_row_index"] = np.arange(len(frame), dtype=np.int64)
    frame["condition"] = frame["y_true"].map(
        {0: "attentive", 1: "distracted_dual_task"}
    )
    if frame["condition"].isna().any():
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: LOSO condition etiketi")
    return frame.drop(columns="model_name")


def _load_inner_oof(
    settings: dict[str, Any], fold: int, test_participant: str
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, str]]:
    root = Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}"
    with np.load(root / "selected_inner_oof_scores.npz", allow_pickle=False) as npz:
        oof = {name: npz[name].copy() for name in npz.files}
    metadata = _full_loso_metadata(settings)
    indices = oof["source_row_index"].astype(np.int64)
    if len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= len(metadata)):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF source_row_index")
    development = metadata.iloc[indices].reset_index(drop=True)
    if set(development["participant_key"].astype(str)) & {test_participant}:
        raise RuntimeError("Outer-test participant inner OOF verisine sızdı.")
    mapping = _row_mapping_sha256(
        indices, development["window_id"].astype(str).to_numpy()
    )
    if str(oof["row_mapping_sha256"].item()) != mapping:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF canonical window mapping")
    if not np.array_equal(oof["y_true"], development["y_true"].to_numpy(np.int8)):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: OOF label mapping")
    assignments = pd.read_csv(settings["inner_manifest"])
    assignments = assignments.loc[assignments["outer_fold"] == fold]
    fold_map = assignments.set_index("participant_key")["inner_fold"].to_dict()
    expected_fold = development["participant_key"].map(fold_map)
    if expected_fold.isna().any() or not np.array_equal(
        oof["inner_fold"], expected_fold.to_numpy(np.int8)
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: inner participant fold mapping")
    if development.groupby(["participant_key", "condition"]).size().empty:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: participant-condition metadata")
    return development, oof, {
        str(model): str(candidate)
        for model, candidate in zip(
            oof["model_names"].tolist(), oof["selected_candidate_ids"].tolist(), strict=True
        )
    }


def _selected_methods(settings: dict[str, Any], fold: int) -> dict[str, str]:
    selected = pd.read_csv(settings["full_calibration_selected_methods"])
    selected = selected.loc[selected["outer_fold"] == fold]
    if len(selected) != 3 or set(selected["model_name"]) != set(MODEL_ORDER):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected calibration method kapsamı")
    methods = dict(zip(selected["model_name"], selected["method_id"], strict=True))
    fold_payload = json.loads(
        (
            Path(settings["full_calibration_checkpoint_root"])
            / f"fold_{fold:03d}" / "selected_calibrators.json"
        ).read_text(encoding="utf-8")
    )
    fold_methods = {
        row["model_name"]: row["method_id"]
        for row in fold_payload["selected_calibrators"]
    }
    if methods != fold_methods:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: global/fold calibration method")
    return methods


def _cross_fitted_calibrated_oof(
    config: dict[str, Any], fold: int
) -> tuple[pd.DataFrame, int, int, int, dict[str, str], str]:
    settings = config["soft_voting_pilot"]
    calibration = config["calibration_pilot"]
    loso_marker, calibration_marker = _verify_source_checkpoints(settings, fold)
    test_participant = str(loso_marker["test_participant_key"])
    if calibration_marker.get("test_participant_key") != test_participant:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: test participant uyuşmazlığı")
    development, oof, _ = _load_inner_oof(settings, fold, test_participant)
    methods = _selected_methods(settings, fold)
    if any(method == "IDENTITY" for method in methods.values()):
        raise RuntimeError("Pilot kapsamındaki seçili calibration yöntemleri non-IDENTITY olmalı.")
    labels = oof["y_true"].astype(np.int8)
    inner_fold = oof["inner_fold"].astype(np.int8)
    long_rows: list[pd.DataFrame] = []
    fit_count = 0
    warning_count = 0
    overlap_count = 0
    for model in MODEL_ORDER:
        probabilities = np.empty(len(development), dtype=np.float64)
        scores = oof[f"{model}_score"].astype(np.float64)
        for validation_fold in range(int(settings["inner_folds"])):
            validation = inner_fold == validation_fold
            training = ~validation
            train_participants = set(development.loc[training, "participant_key"].astype(str))
            validation_participants = set(
                development.loc[validation, "participant_key"].astype(str)
            )
            overlap = train_participants & validation_participants
            overlap_count += len(overlap)
            if overlap:
                raise RuntimeError("Calibration train/validation participant sızıntısı.")
            calibrator = fit_calibrator(
                model, methods[model], scores[training], labels[training],
                development.loc[training].reset_index(drop=True), calibration,
            )
            fit_count += 1
            warning_count += calibrator.convergence_warning_count
            probabilities[validation] = apply_calibrator(
                calibrator, scores[validation], calibration
            )
        rows = development.copy()
        rows["inner_fold"] = inner_fold
        rows["model_name"] = model
        rows["calibrated_probability"] = probabilities
        long_rows.append(rows)
    aligned = align_model_predictions(
        pd.concat(long_rows, ignore_index=True),
        value_column="calibrated_probability",
        key_columns=["source_row_index"],
        metadata_columns=[
            "participant_key", "experiment", "recording_key", "window_id",
            "y_true", "condition", "inner_fold",
        ],
    )
    return aligned, fit_count, warning_count, overlap_count, methods, test_participant


def _aligned_outer(settings: dict[str, Any], fold: int) -> pd.DataFrame:
    frame = pd.read_csv(settings["full_calibration_predictions"])
    frame = frame.loc[frame["outer_fold"] == fold].copy()
    aligned = align_model_predictions(
        frame,
        value_column="calibrated_probability",
        key_columns=["outer_fold", "window_id"],
        metadata_columns=["participant_key", "experiment", "recording_key", "y_true"],
    )
    expected = 1_224 if fold == 0 else 1_220
    if len(aligned) != expected:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibrated outer window sayısı")
    return aligned


def _fold_root(settings: dict[str, Any], fold: int) -> Path:
    return Path(settings["checkpoint_root"]) / f"fold_{fold:03d}"


def _fold_marker(
    settings: dict[str, Any], fold: int, test_participant: str,
    source_hashes: dict[str, str], counts: dict[str, int],
) -> dict[str, Any]:
    root = _fold_root(settings, fold)
    return {
        "completion_status": "COMPLETE",
        "protocol_version": settings["protocol_version"],
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "base_loso_run_signature": settings["base_loso_run_signature"],
        "calibration_run_signature": settings["calibration_run_signature"],
        "calibration_config_sha256": settings["calibration_config_sha256"],
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_run_signature": soft_voting_run_signature(settings),
        "source_hashes": source_hashes,
        "file_sha256": {
            name: file_sha256(root / name) for name in SOFT_VOTING_FOLD_FILES
        },
        "counts": counts,
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": 15,
        "ensemble_fit_count": 0,
        "participant_overlap_count": 0,
    }


def verify_soft_voting_fold(
    config: dict[str, Any], fold: int
) -> dict[str, Any] | None:
    settings = config["soft_voting_pilot"]
    root = _fold_root(settings, fold)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: marker olmayan soft-voting fold dizini: {fold}"
            )
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    expected_sources = soft_voting_source_hashes(settings, fold)
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: soft-voting marker COMPLETE değil")
    if marker.get("soft_voting_run_signature") != soft_voting_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: soft-voting fold")
    if marker.get("source_hashes") != expected_sources:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: soft-voting kaynak hash")
    _verify_marker_files(root, marker, SOFT_VOTING_FOLD_FILES)
    expected_predictions = 1_224 if fold == 0 else 1_220
    counts = {
        "weight_selection_rows": csv_row_count(root / SOFT_VOTING_FOLD_FILES[0]),
        "selected_weight_rows": 1,
        "outer_prediction_rows": csv_row_count(root / SOFT_VOTING_FOLD_FILES[2]),
        "metric_rows": len(json.loads(
            (root / SOFT_VOTING_FOLD_FILES[3]).read_text(encoding="utf-8")
        )["comparisons"]),
    }
    if counts != {
        "weight_selection_rows": 67,
        "selected_weight_rows": 1,
        "outer_prediction_rows": expected_predictions,
        "metric_rows": 5,
    } or marker.get("counts") != counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: soft-voting fold sayımları")
    selected_text = (root / SOFT_VOTING_FOLD_FILES[1]).read_text(encoding="utf-8")
    if any(token in selected_text for token in ('"y_true"', '"outer_metrics"', '"outer_brier"')):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected_weights outer-test içeriği")
    return marker


def validate_soft_voting_plan(
    config: dict[str, Any], folds: list[int]
) -> dict[str, Any]:
    settings = config["soft_voting_pilot"]
    if folds != list(settings["pilot_outer_folds"]):
        raise ValueError("Soft-voting pilot yalnız sabit fold 0 ve 30 kapsamını kabul eder.")
    candidates = generate_weight_candidates(int(settings["weight_grid_denominator"]))
    fold_plans = []
    for fold in folds:
        sources = soft_voting_source_hashes(settings, fold)
        loso_marker, calibration_marker = _verify_source_checkpoints(settings, fold)
        if loso_marker["test_participant_key"] != calibration_marker["test_participant_key"]:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: kaynak test participant")
        fold_plans.append({
            "outer_fold": fold,
            "test_participant_key": loso_marker["test_participant_key"],
            "source_hashes": sources,
        })
    return {
        "status": "PLAN_VALID",
        "outer_fold_count": len(folds),
        "fold_plans": fold_plans,
        "weight_candidate_count": len(candidates),
        "selection_result_row_count": len(candidates) * len(folds),
        "expected_outer_prediction_count": 2_444,
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": 0,
        "ensemble_fit_count": 0,
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_run_signature": soft_voting_run_signature(settings),
    }


def _comparison_rows(
    outer: pd.DataFrame, selected: dict[str, Any], settings: dict[str, Any],
    test_participant: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    uniform = {"weight_id": "EXACT_UNIFORM", "w_lr": 1 / 3, "w_svm": 1 / 3, "w_rf": 1 / 3}
    comparisons = {
        "selected_soft_voting": (selected["weight_id"], ensemble_probability(outer, selected)),
        "exact_uniform_voting": (uniform["weight_id"], ensemble_probability(outer, uniform)),
        "logistic_regression": ("LR_CALIBRATED", outer["p_lr"].to_numpy(float)),
        "linear_svm": ("SVM_CALIBRATED", outer["p_svm"].to_numpy(float)),
        "random_forest": ("RF_CALIBRATED", outer["p_rf"].to_numpy(float)),
    }
    rows = []
    for comparison_id, (weight_id, probability) in comparisons.items():
        rows.append({
            "outer_fold": int(outer["outer_fold"].iloc[0]),
            "test_participant_key": test_participant,
            "comparison_id": comparison_id,
            "weight_id": weight_id,
            **probability_metric_row(
                outer, probability,
                epsilon=float(settings["metric_clipping_epsilon"]),
                ece_bins=int(settings["ece_bins"]),
            ),
        })
    by_name = {row["comparison_id"]: row for row in rows}
    base_names = ("logistic_regression", "linear_svm", "random_forest")
    best_base_name = min(base_names, key=lambda name: by_name[name]["brier"])
    selected_metrics = by_name["selected_soft_voting"]
    deltas = {}
    for reference_name in (best_base_name, "exact_uniform_voting"):
        reference = by_name[reference_name]
        deltas[reference_name] = {
            metric: float(selected_metrics[metric] - reference[metric])
            for metric in ("brier", "log_loss", "ece", "roc_auc", "balanced_accuracy")
        }
    return rows, {
        "best_single_calibrated_by_outer_brier": best_base_name,
        "descriptive_only_not_used_for_selection": True,
        "selected_minus_reference": deltas,
    }


def run_soft_voting_fold(config: dict[str, Any], fold: int) -> dict[str, Any]:
    settings = config["soft_voting_pilot"]
    existing = verify_soft_voting_fold(config, fold)
    if existing is not None:
        return {
            "status": "VERIFIED_EXISTS", "outer_fold": fold,
            "test_participant_key": existing["test_participant_key"],
            "base_model_fit_count": 0, "calibration_cross_fit_count": 0,
            "ensemble_fit_count": 0, "convergence_warning_count": 0,
        }
    sources_before = soft_voting_source_hashes(settings, fold)
    aligned_inner, fit_count, warnings, overlap, methods, test_participant = (
        _cross_fitted_calibrated_oof(config, fold)
    )
    candidates = generate_weight_candidates(int(settings["weight_grid_denominator"]))
    selection_rows = evaluate_weight_candidates(
        aligned_inner, candidates, outer_fold=fold,
        epsilon=float(settings["metric_clipping_epsilon"]),
        ece_bins=int(settings["ece_bins"]),
    )
    selected = choose_weight(
        selection_rows, tolerance=float(settings["selection_tolerance"])
    )
    selected["is_single_model"] = sum(
        float(selected[name]) > 0 for name in ("w_lr", "w_svm", "w_rf")
    ) == 1
    outer = _aligned_outer(settings, fold)
    if set(outer["participant_key"].astype(str)) != {test_participant}:
        raise RuntimeError("Outer-test participant kapsamı kaynak marker ile uyuşmuyor.")
    selected_probability = ensemble_probability(outer, selected)
    prediction_rows = outer[
        ["outer_fold", "participant_key", "experiment", "recording_key", "window_id", "y_true",
         "p_lr", "p_svm", "p_rf"]
    ].copy()
    for name in ("w_lr", "w_svm", "w_rf"):
        prediction_rows[name] = float(selected[name])
    prediction_rows["ensemble_probability"] = selected_probability
    prediction_rows["ensemble_prediction"] = (selected_probability >= 0.5).astype(np.int8)
    comparison_rows, descriptive = _comparison_rows(
        outer, selected, settings, test_participant
    )
    root = _fold_root(settings, fold)
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(root / SOFT_VOTING_FOLD_FILES[0], selection_rows, list(WEIGHT_SELECTION_COLUMNS))
    atomic_json(root / SOFT_VOTING_FOLD_FILES[1], {
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "selected_calibration_methods": methods,
        "selected_weight": {
            key: selected[key]
            for key in SELECTED_WEIGHT_COLUMNS
            if key not in {"outer_fold", "test_participant_key"}
        },
        "selection_data": "cross_fitted_inner_oof_only",
    })
    atomic_csv(
        root / SOFT_VOTING_FOLD_FILES[2],
        prediction_rows.to_dict("records"), list(OUTER_PREDICTION_COLUMNS),
    )
    atomic_json(root / SOFT_VOTING_FOLD_FILES[3], {
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "comparisons": comparison_rows,
        "descriptive_deltas": descriptive,
        "interpretation": "two_participant_engineering_pilot_not_final_ensemble_performance",
    })
    counts = {
        "weight_selection_rows": len(selection_rows), "selected_weight_rows": 1,
        "outer_prediction_rows": len(prediction_rows), "metric_rows": len(comparison_rows),
    }
    marker = _fold_marker(settings, fold, test_participant, sources_before, counts)
    atomic_json(root / "complete.json", marker)  # marker-last
    verified = verify_soft_voting_fold(config, fold)
    assert verified is not None
    if sources_before != soft_voting_source_hashes(settings, fold):
        raise RuntimeError("Soft-voting pilot kaynak dosyaları değiştirdi.")
    return {
        "status": "COMPLETED", "outer_fold": fold,
        "test_participant_key": test_participant,
        "base_model_fit_count": 0, "calibration_cross_fit_count": fit_count,
        "ensemble_fit_count": 0, "convergence_warning_count": warnings,
        "participant_overlap_count": overlap,
    }


def _combined_paths() -> dict[str, Path]:
    return {
        "selection": Path("outputs/metrics/soft_voting_pilot_selection_results.csv"),
        "selected": Path("outputs/metrics/soft_voting_pilot_selected_weights.csv"),
        "metrics": Path("outputs/metrics/soft_voting_pilot_metrics.csv"),
        "summary": Path("outputs/metrics/soft_voting_pilot_summary.json"),
        "predictions": Path("outputs/predictions/soft_voting_pilot_predictions.csv"),
        "figure": Path("outputs/figures/soft_voting_pilot_comparison.png"),
        "complete": Path("outputs/checkpoints/soft_voting_pilot_complete.json"),
    }


def _save_comparison_figure(metrics: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["selected_soft_voting", "exact_uniform_voting", *MODEL_ORDER]
    frame = metrics.groupby("comparison_id", sort=False)["brier"].mean().reindex(names)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(range(len(frame)), frame.to_numpy(float))
    axis.set_xticks(range(len(frame)), [name.replace("_", "\n") for name in frame.index])
    axis.set_ylabel("Mean outer-test Brier (descriptive)")
    axis.set_title("Two-fold soft-voting engineering pilot")
    figure.tight_layout()
    temporary = Path(str(output) + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(temporary, format="png", dpi=150, metadata={"Software": "bbbd_eeg"})
    plt.close(figure)
    with temporary.open("ab") as stream:
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output)


def _combined_source_hashes(settings: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        f"fold_{fold:03d}": soft_voting_source_hashes(settings, fold)
        for fold in settings["pilot_outer_folds"]
    }


def verify_soft_voting_complete(config: dict[str, Any]) -> dict[str, Any] | None:
    settings = config["soft_voting_pilot"]
    paths = _combined_paths()
    if not paths["complete"].is_file():
        existing = [path for name, path in paths.items() if name != "complete" and path.exists()]
        if existing:
            raise CorruptCheckpointError("CORRUPT_CHECKPOINT: birleşik marker eksik")
        return None
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: birleşik completion status")
    if marker.get("soft_voting_run_signature") != soft_voting_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: birleşik soft-voting")
    if marker.get("source_hashes") != _combined_source_hashes(settings):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: birleşik source hash")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: birleşik dosya {name}")
    expected = {"selection": 134, "selected": 2, "metrics": 10, "predictions": 2_444}
    actual = {
        name: csv_row_count(paths[name]) for name in expected
    }
    if actual != expected or marker.get("counts") != actual:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: birleşik soft-voting sayımları")
    return marker


def finalize_soft_voting_pilot(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["soft_voting_pilot"]
    existing = verify_soft_voting_complete(config)
    if existing is not None:
        return {"status": "VERIFIED_COMPLETE", "marker": existing}
    folds = list(settings["pilot_outer_folds"])
    markers = []
    roots = []
    for fold in folds:
        marker = verify_soft_voting_fold(config, fold)
        if marker is None:
            raise RuntimeError("Birleşik çıktı için bütün soft-voting fold'ları tamamlanmalı.")
        markers.append(marker)
        roots.append(_fold_root(settings, fold))
    selection = pd.concat(
        [pd.read_csv(root / SOFT_VOTING_FOLD_FILES[0]) for root in roots], ignore_index=True
    ).sort_values(["outer_fold", "weight_id"], kind="mergesort")
    predictions = pd.concat(
        [pd.read_csv(root / SOFT_VOTING_FOLD_FILES[2]) for root in roots], ignore_index=True
    ).sort_values(["outer_fold", "window_id"], kind="mergesort")
    selected_rows = []
    metric_rows = []
    for root in roots:
        selected_payload = json.loads(
            (root / SOFT_VOTING_FOLD_FILES[1]).read_text(encoding="utf-8")
        )
        selected_rows.append({
            "outer_fold": selected_payload["outer_fold"],
            "test_participant_key": selected_payload["test_participant_key"],
            **selected_payload["selected_weight"],
        })
        metrics_payload = json.loads(
            (root / SOFT_VOTING_FOLD_FILES[3]).read_text(encoding="utf-8")
        )
        metric_rows.extend(metrics_payload["comparisons"])
    selected = pd.DataFrame(selected_rows, columns=SELECTED_WEIGHT_COLUMNS).sort_values(
        "outer_fold", kind="mergesort"
    )
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS).sort_values(
        ["outer_fold", "comparison_id"], kind="mergesort"
    )
    if (
        len(selection) != 134 or len(selected) != 2 or len(metrics) != 10
        or len(predictions) != 2_444
        or predictions.duplicated(["outer_fold", "window_id"]).any()
    ):
        raise RuntimeError("Birleşik soft-voting kapsam doğrulaması başarısız.")
    paths = _combined_paths()
    atomic_csv(paths["selection"], selection.to_dict("records"), list(WEIGHT_SELECTION_COLUMNS))
    atomic_csv(paths["selected"], selected.to_dict("records"), list(SELECTED_WEIGHT_COLUMNS))
    atomic_csv(paths["metrics"], metrics.to_dict("records"), list(METRIC_COLUMNS))
    atomic_csv(paths["predictions"], predictions.to_dict("records"), list(OUTER_PREDICTION_COLUMNS))
    _save_comparison_figure(metrics, paths["figure"])
    source_hashes = _combined_source_hashes(settings)
    summary = {
        "completion_status": "COMPLETE",
        "interpretation": "two_participant_engineering_pilot_not_final_ensemble_performance",
        "outer_folds": folds,
        "test_participants": selected["test_participant_key"].tolist(),
        "weight_candidate_count": 67,
        "selection_result_row_count": len(selection),
        "selected_weight_count": len(selected),
        "outer_prediction_count": len(predictions),
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": 30,
        "ensemble_fit_count": 0,
        "participant_overlap_count": 0,
        "duplicate_prediction_count": 0,
        "nan_inf_probability_count": 0,
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_run_signature": soft_voting_run_signature(settings),
        "selected_weights": selected.to_dict("records"),
        "metrics": metrics.to_dict("records"),
        "source_hashes": source_hashes,
        "fold_marker_sha256": {
            f"fold_{fold:03d}": file_sha256(
                _fold_root(settings, fold) / "complete.json"
            ) for fold in folds
        },
    }
    atomic_json(paths["summary"], summary)
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": settings["protocol_version"],
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_run_signature": soft_voting_run_signature(settings),
        "source_hashes": source_hashes,
        "fold_marker_sha256": summary["fold_marker_sha256"],
        "counts": {
            "selection": len(selection), "selected": len(selected),
            "metrics": len(metrics), "predictions": len(predictions),
        },
        "file_sha256": {
            name: file_sha256(path)
            for name, path in paths.items() if name != "complete"
        },
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": 30,
        "ensemble_fit_count": 0,
    }
    atomic_json(paths["complete"], marker)  # combined marker-last
    verified = verify_soft_voting_complete(config)
    assert verified is not None
    return {"status": "COMPLETED", "marker": marker, "summary": summary}


def run_soft_voting_pilot(
    config: dict[str, Any], folds: list[int], *, confirmed: bool
) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Soft-voting pilot için --confirm-pilot gereklidir.")
    plan = validate_soft_voting_plan(config, folds)
    settings = config["soft_voting_pilot"]
    before = _combined_source_hashes(settings)
    fold_results = [run_soft_voting_fold(config, fold) for fold in folds]
    finalization = finalize_soft_voting_pilot(config)
    after = _combined_source_hashes(settings)
    if before != after:
        raise RuntimeError("Soft-voting pilot kaynak dosyalarını değiştirdi.")
    return {
        "status": "SOFT_VOTING_PILOT_COMPLETE",
        "plan": plan,
        "fold_status_counts": {
            status: sum(row["status"] == status for row in fold_results)
            for status in ("COMPLETED", "VERIFIED_EXISTS")
        },
        "finalization": finalization["status"],
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": int(sum(
            row["calibration_cross_fit_count"] for row in fold_results
        )),
        "ensemble_fit_count": 0,
        "convergence_warning_count": int(sum(
            row["convergence_warning_count"] for row in fold_results
        )),
        "participant_overlap_count": int(sum(
            row.get("participant_overlap_count", 0) for row in fold_results
        )),
        "source_hashes_unchanged": True,
    }
