"""Resumable 58-fold soft voting from stored group-disjoint scores only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_csv,
    atomic_json,
    csv_row_count,
    file_sha256,
)
from bbbd_eeg.full_calibration import (
    discover_outer_folds,
    verify_full_calibration_complete,
)
from bbbd_eeg.full_nested_evaluation import MODEL_ORDER
from bbbd_eeg.soft_voting import (
    WEIGHT_SELECTION_COLUMNS,
    align_model_predictions,
    choose_weight,
    ensemble_probability,
    evaluate_weight_candidates,
    generate_weight_candidates,
    probability_metric_row,
)
from bbbd_eeg.soft_voting_pilot import (
    METRIC_COLUMNS,
    OUTER_PREDICTION_COLUMNS,
    SELECTED_WEIGHT_COLUMNS,
    SOFT_VOTING_FOLD_FILES,
    _comparison_rows,
    _cross_fitted_calibrated_oof,
    _verify_marker_files,
    _verify_source_checkpoints,
    soft_voting_config_sha256,
    soft_voting_run_signature,
    soft_voting_source_hashes,
    verify_soft_voting_complete,
)


FULL_SOFT_VOTING_PROTOCOL = "group_disjoint_full_soft_voting_v1"
FULL_FOLD_COUNT = 58
EXPECTED_SELECTION_ROWS = 3_886
EXPECTED_SELECTED_ROWS = 58
EXPECTED_METRIC_ROWS = 58
EXPECTED_PREDICTION_ROWS = 81_152
EXPECTED_CROSS_FITS = 870
PILOT_COMPLETION_SHA256 = (
    "6c5e24905307e28c554ff86b2453c2178618c1f330fdda3d344abeb2a448a4ff"
)
FULL_CHECKPOINT_ROOT = Path("outputs/checkpoints/full_soft_voting")


def full_soft_voting_run_signature(settings: dict[str, Any]) -> str:
    """Bind the full run to the committed pilot protocol and output schemas."""
    payload = {
        "protocol_version": FULL_SOFT_VOTING_PROTOCOL,
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_pilot_run_signature": soft_voting_run_signature(settings),
        "outer_fold_count": FULL_FOLD_COUNT,
        "weight_candidate_count": 67,
        "selection_columns": list(WEIGHT_SELECTION_COLUMNS),
        "selected_weight_columns": list(SELECTED_WEIGHT_COLUMNS),
        "prediction_columns": list(OUTER_PREDICTION_COLUMNS),
        "metric_columns": list(METRIC_COLUMNS),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fold_root(fold: int) -> Path:
    return FULL_CHECKPOINT_ROOT / f"fold_{fold:03d}"


def _combined_paths() -> dict[str, Path]:
    return {
        "selection": Path("outputs/metrics/full_soft_voting_selection_results.csv"),
        "selected": Path("outputs/metrics/full_soft_voting_selected_weights.csv"),
        "metrics": Path("outputs/metrics/full_soft_voting_metrics.csv"),
        "summary": Path("outputs/metrics/full_soft_voting_summary.json"),
        "predictions": Path("outputs/predictions/full_soft_voting_predictions.csv"),
        "comparison_figure": Path("outputs/figures/full_soft_voting_comparison.png"),
        "weights_figure": Path("outputs/figures/full_soft_voting_weights.png"),
        "complete": Path("outputs/checkpoints/full_soft_voting_complete.json"),
    }


def _source_prediction_counts(settings: dict[str, Any]) -> dict[int, int]:
    columns = ["outer_fold", "model_name", "window_id"]
    source = pd.read_csv(settings["full_calibration_predictions"], usecols=columns)
    canonical = source.loc[source["model_name"] == MODEL_ORDER[0]].copy()
    if (
        len(canonical) != EXPECTED_PREDICTION_ROWS
        or canonical.duplicated(["outer_fold", "window_id"]).any()
        or set(canonical["outer_fold"].astype(int)) != set(range(FULL_FOLD_COUNT))
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: canonical outer prediction keys")
    return {
        int(fold): int(count)
        for fold, count in canonical.groupby("outer_fold", sort=True).size().items()
    }


def _source_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """Validate all source checkpoints and return a read-only integrity snapshot."""
    settings = config["soft_voting_pilot"]
    if verify_full_calibration_complete(config) is None:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration incomplete")
    pilot_marker = verify_soft_voting_complete(config)
    pilot_path = Path("outputs/checkpoints/soft_voting_pilot_complete.json")
    if pilot_marker is None or file_sha256(pilot_path) != PILOT_COMPLETION_SHA256:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: soft-voting pilot completion")
    global_sources = soft_voting_source_hashes(settings, 0)
    loso_markers: dict[str, str] = {}
    calibration_markers: dict[str, str] = {}
    for fold in range(FULL_FOLD_COUNT):
        _verify_source_checkpoints(settings, fold)
        name = f"fold_{fold:03d}"
        loso_markers[name] = file_sha256(
            Path(settings["full_loso_checkpoint_root"]) / name / "complete.json"
        )
        calibration_markers[name] = file_sha256(
            Path(settings["full_calibration_checkpoint_root"]) / name / "complete.json"
        )
    return {
        "global_sources": global_sources,
        "source_loso_fold_markers": loso_markers,
        "source_calibration_fold_markers": calibration_markers,
        "pilot_completion_sha256": file_sha256(pilot_path),
    }


def validate_full_soft_voting_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["soft_voting_pilot"]
    discovered = discover_outer_folds(config)
    folds = [int(fold) for fold, _ in discovered]
    if folds != list(range(FULL_FOLD_COUNT)):
        raise RuntimeError("Full soft-voting tam 58 deterministik outer fold gerektirir.")
    _source_snapshot(config)
    counts = _source_prediction_counts(settings)
    candidates = generate_weight_candidates(int(settings["weight_grid_denominator"]))
    if len(candidates) != 67 or sum(counts.values()) != EXPECTED_PREDICTION_ROWS:
        raise RuntimeError("Full soft-voting plan kapsamı beklenen sayılarla uyuşmuyor.")
    return {
        "status": "PLAN_VALID",
        "outer_fold_count": len(folds),
        "participant_count": len({participant for _, participant in discovered}),
        "weight_candidate_count": len(candidates),
        "selection_result_row_count": len(folds) * len(candidates),
        "selected_weight_row_count": len(folds),
        "metric_row_count": len(folds),
        "expected_outer_prediction_count": sum(counts.values()),
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": EXPECTED_CROSS_FITS,
        "final_calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "full_soft_voting_run_signature": full_soft_voting_run_signature(settings),
        "writes_or_fits_performed": 0,
    }


def _fold_source_hashes(settings: dict[str, Any], fold: int) -> dict[str, str]:
    result = soft_voting_source_hashes(settings, fold)
    result["soft_voting_pilot_complete"] = file_sha256(
        "outputs/checkpoints/soft_voting_pilot_complete.json"
    )
    return result


def _aligned_outer(settings: dict[str, Any], fold: int, expected_count: int) -> pd.DataFrame:
    columns = [
        "outer_fold", "participant_key", "experiment", "recording_key",
        "window_id", "y_true", "model_name", "calibrated_probability",
    ]
    source = pd.read_csv(settings["full_calibration_predictions"], usecols=columns)
    source = source.loc[source["outer_fold"] == fold].copy()
    aligned = align_model_predictions(
        source,
        value_column="calibrated_probability",
        key_columns=["outer_fold", "window_id"],
        metadata_columns=["participant_key", "experiment", "recording_key", "y_true"],
    )
    probabilities = aligned[["p_lr", "p_svm", "p_rf"]].to_numpy(float)
    if (
        len(aligned) != expected_count
        or aligned.duplicated(["outer_fold", "window_id"]).any()
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibrated outer probabilities")
    return aligned


def _fold_marker(
    settings: dict[str, Any], fold: int, test_participant: str,
    source_hashes: dict[str, str], counts: dict[str, int],
    calibration_cross_fit_count: int, convergence_warning_count: int,
) -> dict[str, Any]:
    root = _fold_root(fold)
    return {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_SOFT_VOTING_PROTOCOL,
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "base_loso_run_signature": settings["base_loso_run_signature"],
        "calibration_run_signature": settings["calibration_run_signature"],
        "calibration_config_sha256": settings["calibration_config_sha256"],
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_pilot_run_signature": soft_voting_run_signature(settings),
        "full_soft_voting_run_signature": full_soft_voting_run_signature(settings),
        "source_hashes": source_hashes,
        "file_sha256": {
            name: file_sha256(root / name) for name in SOFT_VOTING_FOLD_FILES
        },
        "counts": counts,
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": calibration_cross_fit_count,
        "final_calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "participant_overlap_count": 0,
        "convergence_warning_count": convergence_warning_count,
    }


def verify_full_soft_voting_fold(
    config: dict[str, Any], fold: int, *, expected_count: int | None = None,
) -> dict[str, Any] | None:
    settings = config["soft_voting_pilot"]
    root = _fold_root(fold)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: marker olmayan full soft-voting fold dizini: {fold}"
            )
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting marker")
    if marker.get("full_soft_voting_run_signature") != full_soft_voting_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full soft-voting fold")
    sources = _fold_source_hashes(settings, fold)
    if marker.get("source_hashes") != sources:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting source hashes")
    _verify_marker_files(root, marker, SOFT_VOTING_FOLD_FILES)
    if expected_count is None:
        expected_count = _source_prediction_counts(settings)[fold]
    metrics_payload = json.loads(
        (root / "ensemble_metrics.json").read_text(encoding="utf-8")
    )
    counts = {
        "weight_selection_rows": csv_row_count(root / "weight_selection_results.csv"),
        "selected_weight_rows": 1,
        "outer_prediction_rows": csv_row_count(root / "ensemble_outer_predictions.csv"),
        "metric_rows": len(metrics_payload.get("comparisons", [])),
    }
    expected = {
        "weight_selection_rows": 67,
        "selected_weight_rows": 1,
        "outer_prediction_rows": expected_count,
        "metric_rows": 5,
    }
    if counts != expected or marker.get("counts") != counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting fold counts")
    selected_text = (root / "selected_weights.json").read_text(encoding="utf-8")
    if any(token in selected_text for token in ('"y_true"', '"outer_metrics"', '"outer_brier"')):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected weight outer result leakage")
    predictions = pd.read_csv(root / "ensemble_outer_predictions.csv")
    probability = predictions["ensemble_probability"].to_numpy(float)
    if (
        predictions.duplicated(["outer_fold", "window_id"]).any()
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting predictions")
    return marker


def run_full_soft_voting_fold(
    config: dict[str, Any], fold: int, *, expected_count: int | None = None,
) -> dict[str, Any]:
    settings = config["soft_voting_pilot"]
    if expected_count is None:
        expected_count = _source_prediction_counts(settings)[fold]
    existing = verify_full_soft_voting_fold(
        config, fold, expected_count=expected_count
    )
    if existing is not None:
        return {
            "status": "VERIFIED_EXISTS", "outer_fold": fold,
            "test_participant_key": existing["test_participant_key"],
            "base_model_fit_count": 0, "calibration_cross_fit_count": 0,
            "final_calibrator_fit_count": 0, "ensemble_fit_count": 0,
            "convergence_warning_count": 0, "participant_overlap_count": 0,
        }
    sources_before = _fold_source_hashes(settings, fold)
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
    # Outer labels/probabilities are loaded only after the weight is fixed.
    outer = _aligned_outer(settings, fold, expected_count)
    if set(outer["participant_key"].astype(str)) != {test_participant}:
        raise RuntimeError("Outer-test participant source marker ile uyuşmuyor.")
    selected_probability = ensemble_probability(outer, selected)
    predictions = outer[
        ["outer_fold", "participant_key", "experiment", "recording_key", "window_id",
         "y_true", "p_lr", "p_svm", "p_rf"]
    ].copy()
    for name in ("w_lr", "w_svm", "w_rf"):
        predictions[name] = float(selected[name])
    predictions["ensemble_probability"] = selected_probability
    predictions["ensemble_prediction"] = (selected_probability >= 0.5).astype(np.int8)
    comparison_rows, descriptive = _comparison_rows(
        outer, selected, settings, test_participant
    )
    root = _fold_root(fold)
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
        root / SOFT_VOTING_FOLD_FILES[2], predictions.to_dict("records"),
        list(OUTER_PREDICTION_COLUMNS),
    )
    atomic_json(root / SOFT_VOTING_FOLD_FILES[3], {
        "outer_fold": fold,
        "test_participant_key": test_participant,
        "comparisons": comparison_rows,
        "descriptive_deltas": descriptive,
        "interpretation": "58_fold_out_of_sample_soft_voting_evaluation",
    })
    counts = {
        "weight_selection_rows": len(selection_rows), "selected_weight_rows": 1,
        "outer_prediction_rows": len(predictions), "metric_rows": len(comparison_rows),
    }
    marker = _fold_marker(
        settings, fold, test_participant, sources_before, counts,
        fit_count, warnings,
    )
    atomic_json(root / "complete.json", marker)  # marker-last
    if verify_full_soft_voting_fold(
        config, fold, expected_count=expected_count
    ) is None:
        raise RuntimeError("Full soft-voting fold doğrulanamadı.")
    if sources_before != _fold_source_hashes(settings, fold):
        raise RuntimeError("Full soft-voting kaynak dosyalarını değiştirdi.")
    return {
        "status": "COMPLETED", "outer_fold": fold,
        "test_participant_key": test_participant,
        "base_model_fit_count": 0, "calibration_cross_fit_count": fit_count,
        "final_calibrator_fit_count": 0, "ensemble_fit_count": 0,
        "convergence_warning_count": warnings,
        "participant_overlap_count": overlap,
    }


def _assert_pilot_semantic_equality(fold: int) -> dict[str, bool]:
    if fold not in (0, 30):
        return {}
    full = _fold_root(fold)
    pilot = Path("outputs/checkpoints/soft_voting_pilot") / f"fold_{fold:03d}"
    pd.testing.assert_frame_equal(
        pd.read_csv(full / "weight_selection_results.csv"),
        pd.read_csv(pilot / "weight_selection_results.csv"),
        check_dtype=False, check_exact=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(full / "ensemble_outer_predictions.csv"),
        pd.read_csv(pilot / "ensemble_outer_predictions.csv"),
        check_dtype=False, check_exact=True,
    )
    full_selected = json.loads((full / "selected_weights.json").read_text(encoding="utf-8"))
    pilot_selected = json.loads((pilot / "selected_weights.json").read_text(encoding="utf-8"))
    if full_selected != pilot_selected:
        raise RuntimeError(f"Full/pilot selected weight uyuşmazlığı: fold {fold}")
    full_metrics = json.loads((full / "ensemble_metrics.json").read_text(encoding="utf-8"))
    pilot_metrics = json.loads((pilot / "ensemble_metrics.json").read_text(encoding="utf-8"))
    if (
        full_metrics["comparisons"] != pilot_metrics["comparisons"]
        or full_metrics["descriptive_deltas"] != pilot_metrics["descriptive_deltas"]
    ):
        raise RuntimeError(f"Full/pilot ensemble metric uyuşmazlığı: fold {fold}")
    return {
        "weight_selection_results": True,
        "selected_weights": True,
        "ensemble_outer_predictions": True,
        "ensemble_metrics": True,
    }


def _metric_statistics(frame: pd.DataFrame, columns: list[str]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        result[column] = None if values.notna().sum() == 0 else float(values.mean())
    return result


def _weight_statistics(selected: pd.DataFrame) -> dict[str, Any]:
    def describe(frame: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for column in ("w_lr", "w_svm", "w_rf"):
            values = frame[column].to_numpy(float)
            q25, q75 = np.quantile(values, [0.25, 0.75])
            result[column] = {
                "mean": float(np.mean(values)), "median": float(np.median(values)),
                "min": float(np.min(values)), "max": float(np.max(values)),
                "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25),
            }
        return result

    active = (selected[["w_lr", "w_svm", "w_rf"]].to_numpy(float) > 0).sum(axis=1)
    exact_uniform = np.isclose(
        selected[["w_lr", "w_svm", "w_rf"]].to_numpy(float), 1 / 3,
        rtol=0.0, atol=1e-15,
    ).all(axis=1)
    return {
        "overall": describe(selected),
        "by_experiment": {
            str(int(experiment)): describe(group)
            for experiment, group in selected.groupby("experiment", sort=True)
        },
        "exact_uniform_fold_count": int(exact_uniform.sum()),
        "single_model_corner_fold_count": int((active == 1).sum()),
        "two_active_model_fold_count": int((active == 2).sum()),
        "three_active_model_fold_count": int((active == 3).sum()),
        "weight_id_frequencies": {
            str(key): int(value)
            for key, value in selected["weight_id"].value_counts().sort_index().items()
        },
        "zero_weight_frequencies": {
            model: int((selected[column].to_numpy(float) == 0).sum())
            for model, column in zip(MODEL_ORDER, ("w_lr", "w_svm", "w_rf"), strict=True)
        },
    }


def _build_summary(
    settings: dict[str, Any], selection: pd.DataFrame, selected: pd.DataFrame,
    comparison_metrics: pd.DataFrame, predictions: pd.DataFrame,
    source_snapshot: dict[str, Any], fold_markers: list[dict[str, Any]],
) -> dict[str, Any]:
    metric_names = [name for name in METRIC_COLUMNS if name not in {
        "outer_fold", "test_participant_key", "comparison_id", "weight_id"
    }]
    participant_macro = {
        comparison: _metric_statistics(group, metric_names)
        for comparison, group in comparison_metrics.groupby("comparison_id", sort=True)
    }
    experiments: dict[str, Any] = {}
    metrics_with_experiment = comparison_metrics.merge(
        selected[["outer_fold", "experiment"]], on="outer_fold", validate="many_to_one"
    )
    for experiment, experiment_rows in metrics_with_experiment.groupby("experiment", sort=True):
        experiments[str(int(experiment))] = {
            comparison: _metric_statistics(group, metric_names)
            for comparison, group in experiment_rows.groupby("comparison_id", sort=True)
        }
    probabilities = {
        "selected_soft_voting": predictions["ensemble_probability"].to_numpy(float),
        "exact_uniform_voting": predictions[["p_lr", "p_svm", "p_rf"]].mean(axis=1).to_numpy(float),
        "logistic_regression": predictions["p_lr"].to_numpy(float),
        "linear_svm": predictions["p_svm"].to_numpy(float),
        "random_forest": predictions["p_rf"].to_numpy(float),
    }
    pooled = {
        name: probability_metric_row(
            predictions, values,
            epsilon=float(settings["metric_clipping_epsilon"]),
            ece_bins=int(settings["ece_bins"]),
        )
        for name, values in probabilities.items()
    }
    selected_metrics = comparison_metrics.loc[
        comparison_metrics["comparison_id"] == "selected_soft_voting"
    ].set_index("outer_fold")
    difference_references = [
        "logistic_regression", "exact_uniform_voting", "linear_svm", "random_forest"
    ]
    differences: dict[str, Any] = {}
    for reference in difference_references:
        reference_metrics = comparison_metrics.loc[
            comparison_metrics["comparison_id"] == reference
        ].set_index("outer_fold")
        rows: dict[str, Any] = {}
        for metric in metric_names:
            delta = selected_metrics[metric] - reference_metrics[metric]
            rows[metric] = {
                "mean": float(delta.mean()), "median": float(delta.median()),
                "min": float(delta.min()), "max": float(delta.max()),
            }
        differences[reference] = rows
    main_delta = differences["logistic_regression"]["brier"]["mean"]
    return {
        "completion_status": "COMPLETE",
        "interpretation": "58_participant_out_of_sample_comparison_not_automatic_success_claim",
        "primary_comparison": {
            "name": "selected_soft_voting_minus_calibrated_logistic_regression",
            "metric": "participant_macro_brier",
            "mean_difference": main_delta,
            "direction": "negative_favors_soft_voting_positive_favors_logistic_regression",
        },
        "outer_fold_count": FULL_FOLD_COUNT,
        "participant_count": int(predictions["participant_key"].nunique()),
        "weight_candidate_count": 67,
        "selection_result_row_count": len(selection),
        "selected_weight_row_count": len(selected),
        "metric_row_count": FULL_FOLD_COUNT,
        "comparison_metric_row_count": len(comparison_metrics),
        "outer_prediction_count": len(predictions),
        "unique_prediction_key_count": int(
            predictions[["outer_fold", "window_id"]].drop_duplicates().shape[0]
        ),
        "duplicate_prediction_count": 0,
        "missing_prediction_count": 0,
        "nan_inf_probability_count": 0,
        "probability_range_violation_count": 0,
        "participant_overlap_count": 0,
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": EXPECTED_CROSS_FITS,
        "final_calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "convergence_warning_count": int(sum(
            marker["convergence_warning_count"] for marker in fold_markers
        )),
        "participant_macro": participant_macro,
        "experiments": experiments,
        "pooled_secondary": pooled,
        "selected_minus_references": differences,
        "weight_behavior": _weight_statistics(selected),
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_pilot_run_signature": soft_voting_run_signature(settings),
        "full_soft_voting_run_signature": full_soft_voting_run_signature(settings),
        "source_snapshot": source_snapshot,
        "fold_marker_sha256": {
            f"fold_{fold:03d}": file_sha256(_fold_root(fold) / "complete.json")
            for fold in range(FULL_FOLD_COUNT)
        },
        "pilot_semantic_equality": {
            f"fold_{fold:03d}": _assert_pilot_semantic_equality(fold)
            for fold in (0, 30)
        },
    }


def _save_figure_atomic(figure: Any, output: Path) -> None:
    temporary = Path(str(output) + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(temporary, format="png", dpi=150, metadata={"Software": "bbbd_eeg"})
        with temporary.open("ab") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def _save_figures(metrics: pd.DataFrame, selected: pd.DataFrame, paths: dict[str, Path]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["selected_soft_voting", "exact_uniform_voting", *MODEL_ORDER]
    means = metrics.groupby("comparison_id", sort=False)["brier"].mean().reindex(order)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(range(len(means)), means.to_numpy(float))
    axis.set_xticks(range(len(means)), [name.replace("_", "\n") for name in means.index])
    axis.set_ylabel("Participant-macro outer-test Brier")
    axis.set_title("58-fold group-disjoint soft-voting comparison")
    figure.tight_layout()
    _save_figure_atomic(figure, paths["comparison_figure"])
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5))
    x = np.arange(len(selected))
    bottom = np.zeros(len(selected))
    for label, column in zip(("LR", "SVM", "RF"), ("w_lr", "w_svm", "w_rf"), strict=True):
        values = selected[column].to_numpy(float)
        axis.bar(x, values, bottom=bottom, label=label, width=0.9)
        bottom += values
    axis.set_xlabel("Outer fold")
    axis.set_ylabel("Selected weight")
    axis.set_ylim(0, 1)
    axis.legend()
    axis.set_title("Inner-OOF-selected soft-voting weights")
    figure.tight_layout()
    _save_figure_atomic(figure, paths["weights_figure"])
    plt.close(figure)


def cleanup_markerless_combined_outputs() -> list[str]:
    """Remove only explicitly enumerated combined outputs after failed finalization."""
    paths = _combined_paths()
    if paths["complete"].exists():
        return []
    removed: list[str] = []
    for name, path in paths.items():
        if name == "complete":
            continue
        candidates = (path, Path(str(path) + ".partial"), Path(str(path) + ".finalizing"))
        for candidate in candidates:
            if candidate.is_file():
                candidate.unlink()
                removed.append(candidate.as_posix())
    return removed


def verify_full_soft_voting_complete(config: dict[str, Any]) -> dict[str, Any] | None:
    settings = config["soft_voting_pilot"]
    paths = _combined_paths()
    if not paths["complete"].is_file():
        return None
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full soft-voting completion")
    if marker.get("full_soft_voting_run_signature") != full_soft_voting_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full soft-voting combined")
    source_snapshot = _source_snapshot(config)
    if marker.get("source_snapshot") != source_snapshot:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: combined source snapshot")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: combined output {name}")
    expected = {
        "selection": EXPECTED_SELECTION_ROWS,
        "selected": EXPECTED_SELECTED_ROWS,
        "metrics": EXPECTED_METRIC_ROWS,
        "predictions": EXPECTED_PREDICTION_ROWS,
    }
    actual = {name: csv_row_count(paths[name]) for name in expected}
    if actual != expected or marker.get("counts") != actual:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: combined row counts")
    current_markers = {
        f"fold_{fold:03d}": file_sha256(_fold_root(fold) / "complete.json")
        for fold in range(FULL_FOLD_COUNT)
    }
    if marker.get("fold_marker_sha256") != current_markers:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: combined fold markers")
    return marker


def finalize_full_soft_voting(
    config: dict[str, Any], *, source_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    existing = verify_full_soft_voting_complete(config)
    if existing is not None:
        return {"status": "VERIFIED_COMPLETE", "marker": existing}
    settings = config["soft_voting_pilot"]
    counts = _source_prediction_counts(settings)
    markers: list[dict[str, Any]] = []
    roots: list[Path] = []
    for fold in range(FULL_FOLD_COUNT):
        marker = verify_full_soft_voting_fold(
            config, fold, expected_count=counts[fold]
        )
        if marker is None:
            raise RuntimeError(f"Full soft-voting finalize öncesi eksik fold: {fold}")
        markers.append(marker)
        roots.append(_fold_root(fold))
    selection = pd.concat(
        [pd.read_csv(root / "weight_selection_results.csv") for root in roots],
        ignore_index=True,
    ).sort_values(["outer_fold", "weight_id"], kind="mergesort").reset_index(drop=True)
    predictions = pd.concat(
        [pd.read_csv(root / "ensemble_outer_predictions.csv") for root in roots],
        ignore_index=True,
    ).sort_values(
        ["outer_fold", "participant_key", "window_id"], kind="mergesort"
    ).reset_index(drop=True)
    selected_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for root in roots:
        selected_payload = json.loads((root / "selected_weights.json").read_text(encoding="utf-8"))
        selected_rows.append({
            "outer_fold": selected_payload["outer_fold"],
            "test_participant_key": selected_payload["test_participant_key"],
            **selected_payload["selected_weight"],
        })
        comparison_rows.extend(
            json.loads((root / "ensemble_metrics.json").read_text(encoding="utf-8"))[
                "comparisons"
            ]
        )
    selected = pd.DataFrame(selected_rows, columns=SELECTED_WEIGHT_COLUMNS).sort_values(
        "outer_fold", kind="mergesort"
    ).reset_index(drop=True)
    selected["experiment"] = selected["test_participant_key"].str.extract(
        r"^exp(\d+)_", expand=False
    ).astype(int)
    comparison_metrics = pd.DataFrame(comparison_rows, columns=METRIC_COLUMNS).sort_values(
        ["outer_fold", "comparison_id"], kind="mergesort"
    ).reset_index(drop=True)
    metrics = comparison_metrics.loc[
        comparison_metrics["comparison_id"] == "selected_soft_voting"
    ].reset_index(drop=True)
    if (
        len(selection) != EXPECTED_SELECTION_ROWS
        or len(selected) != EXPECTED_SELECTED_ROWS
        or len(metrics) != EXPECTED_METRIC_ROWS
        or len(comparison_metrics) != EXPECTED_METRIC_ROWS * 5
        or len(predictions) != EXPECTED_PREDICTION_ROWS
        or predictions.duplicated(["outer_fold", "window_id"]).any()
    ):
        raise RuntimeError("Combined full soft-voting scope validation failed.")
    probability_columns = ["p_lr", "p_svm", "p_rf", "ensemble_probability"]
    probability = predictions[probability_columns].to_numpy(float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise RuntimeError("Combined full soft-voting NaN/Inf or range violation.")
    source = pd.read_csv(
        settings["full_calibration_predictions"],
        usecols=["outer_fold", "model_name", "window_id"],
    )
    source_keys = source.loc[source["model_name"] == MODEL_ORDER[0], [
        "outer_fold", "window_id"
    ]].sort_values(["outer_fold", "window_id"], kind="mergesort").reset_index(drop=True)
    output_keys = predictions[["outer_fold", "window_id"]].sort_values(
        ["outer_fold", "window_id"], kind="mergesort"
    ).reset_index(drop=True)
    if not source_keys.equals(output_keys):
        raise RuntimeError("Source/ensemble prediction key mismatch.")
    if source_snapshot is None:
        source_snapshot = _source_snapshot(config)
    paths = _combined_paths()
    atomic_csv(paths["selection"], selection.to_dict("records"), list(WEIGHT_SELECTION_COLUMNS))
    output_selected = selected.drop(columns="experiment")
    atomic_csv(paths["selected"], output_selected.to_dict("records"), list(SELECTED_WEIGHT_COLUMNS))
    atomic_csv(paths["metrics"], metrics.to_dict("records"), list(METRIC_COLUMNS))
    atomic_csv(paths["predictions"], predictions.to_dict("records"), list(OUTER_PREDICTION_COLUMNS))
    _save_figures(comparison_metrics, selected, paths)
    summary = _build_summary(
        settings, selection, selected, comparison_metrics, predictions,
        source_snapshot, markers,
    )
    atomic_json(paths["summary"], summary)
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_SOFT_VOTING_PROTOCOL,
        "soft_voting_config_sha256": soft_voting_config_sha256(settings),
        "soft_voting_pilot_run_signature": soft_voting_run_signature(settings),
        "full_soft_voting_run_signature": full_soft_voting_run_signature(settings),
        "source_snapshot": source_snapshot,
        "fold_marker_sha256": summary["fold_marker_sha256"],
        "counts": {
            "selection": len(selection), "selected": len(selected),
            "metrics": len(metrics), "predictions": len(predictions),
        },
        "file_sha256": {
            name: file_sha256(path) for name, path in paths.items() if name != "complete"
        },
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": EXPECTED_CROSS_FITS,
        "final_calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "participant_overlap_count": 0,
        "convergence_warning_count": summary["convergence_warning_count"],
        "pilot_semantic_equality": summary["pilot_semantic_equality"],
    }
    atomic_json(paths["complete"], marker)  # combined marker-last
    if verify_full_soft_voting_complete(config) is None:
        raise RuntimeError("Combined full soft-voting output could not be verified.")
    return {"status": "COMPLETED", "marker": marker, "summary": summary}


def run_full_soft_voting(
    config: dict[str, Any], *, confirmed: bool, report_progress: bool = True,
) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Full soft-voting requires --confirm-full-run.")
    plan = validate_full_soft_voting_plan(config)
    settings = config["soft_voting_pilot"]
    before = _source_snapshot(config)
    removed_stale_outputs = cleanup_markerless_combined_outputs()
    counts = _source_prediction_counts(settings)
    started = time.perf_counter()
    fold_results: list[dict[str, Any]] = []
    for index, (fold, _) in enumerate(discover_outer_folds(config), start=1):
        result = run_full_soft_voting_fold(
            config, fold, expected_count=counts[fold]
        )
        fold_results.append(result)
        if report_progress:
            elapsed = time.perf_counter() - started
            eta = elapsed / index * (FULL_FOLD_COUNT - index)
            print(
                f"PROGRESS {index}/58 fold={fold:03d} status={result['status']} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s base_fit=0 "
                f"calibration_cross_fit={sum(r['calibration_cross_fit_count'] for r in fold_results)} "
                f"final_calibrator_fit=0 ensemble_fit=0 "
                f"warnings={sum(r['convergence_warning_count'] for r in fold_results)}",
                file=sys.stderr, flush=True,
            )
    finalization = finalize_full_soft_voting(config, source_snapshot=before)
    after = _source_snapshot(config)
    if before != after:
        raise RuntimeError("Full soft-voting source files changed.")
    return {
        "status": "FULL_SOFT_VOTING_COMPLETE",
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
        "final_calibrator_fit_count": 0,
        "ensemble_fit_count": 0,
        "participant_overlap_count": int(sum(
            row["participant_overlap_count"] for row in fold_results
        )),
        "convergence_warning_count": int(sum(
            row["convergence_warning_count"] for row in fold_results
        )),
        "source_hashes_unchanged": True,
        "removed_stale_combined_outputs": removed_stale_outputs,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
