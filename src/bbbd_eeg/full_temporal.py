"""Resumable 58-fold evaluation of the committed temporal attention protocol."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from concurrent.futures import ProcessPoolExecutor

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
    validate_source_fold_checkpoints,
    verify_full_calibration_complete,
    verify_full_calibration_fold,
)
from bbbd_eeg.temporal_pilot import (
    FOLD_FILES,
    _baseline_summary,
    _candidate_results,
    _canonical_metadata,
    _cross_fitted_probabilities,
    _instantaneous_recordings,
    _load_fold,
    temporal_config_sha256,
    temporal_run_signature,
    temporal_source_hashes,
    verify_temporal_complete,
)
from bbbd_eeg.temporal_state import (
    apply_temporal_candidate,
    build_temporal_candidates,
    infer_stride_samples,
    recording_metrics,
    temporal_metrics,
    validate_temporal_sequence,
)


FULL_TEMPORAL_PROTOCOL = "group_disjoint_full_temporal_attention_v1"
FULL_FOLD_COUNT = 58
EXPECTED_SELECTION_ROWS = 4_176
EXPECTED_SELECTED_ROWS = 58
EXPECTED_PREDICTION_ROWS = 81_152
EXPECTED_RECORDING_COUNT = 588
EXPECTED_RECORDING_METRIC_ROWS = EXPECTED_RECORDING_COUNT * 3
EXPECTED_PARTICIPANT_METRIC_ROWS = FULL_FOLD_COUNT * 3
EXPECTED_CROSS_FITS = FULL_FOLD_COUNT * 3 * 5
TEMPORAL_PILOT_COMPLETION_SHA256 = (
    "00b4a42cb78f6b5673b7962299c05eb7c7d45a3617df59361ead9ad676bb42fe"
)
EXPECTED_TEMPORAL_CONFIG_SHA256 = (
    "7373b76db3c71acd642c037920bd3c7094611677fe89c659101dff59743808ca"
)
FULL_CHECKPOINT_ROOT = Path("outputs/checkpoints/full_temporal")

PARTICIPANT_METRIC_NAMES = (
    "participant_macro_recording_balanced_accuracy",
    "participant_macro_attentive_false_alert_rate",
    "participant_macro_distracted_miss_rate",
    "participant_macro_distracted_detection_rate",
    "participant_macro_median_first_alert_latency_seconds",
    "participant_macro_attentive_alert_burden",
    "participant_macro_distracted_alert_burden",
)


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def full_temporal_run_signature(settings: dict[str, Any]) -> str:
    """Bind the full scope to the already committed pilot protocol."""
    payload = {
        "protocol_version": FULL_TEMPORAL_PROTOCOL,
        "outer_fold_count": FULL_FOLD_COUNT,
        "candidate_count_per_fold": 72,
        "state_transition_schema_version": settings["state_transition_schema_version"],
        "base_loso_run_signature": settings["base_loso_run_signature"],
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "uncertainty_audit_run_signature": settings["uncertainty_audit_run_signature"],
        "temporal_config_sha256": temporal_config_sha256(settings),
        "temporal_pilot_run_signature": temporal_run_signature(settings),
        "candidate_grid": build_temporal_candidates(settings),
        "fold_files": list(FOLD_FILES),
        "combined_counts": {
            "selection": EXPECTED_SELECTION_ROWS,
            "selected": EXPECTED_SELECTED_ROWS,
            "recordings": EXPECTED_RECORDING_METRIC_ROWS,
            "participant_metrics": EXPECTED_PARTICIPANT_METRIC_ROWS,
            "predictions": EXPECTED_PREDICTION_ROWS,
        },
    }
    return _canonical_hash(payload)


def _fold_root(fold: int) -> Path:
    return FULL_CHECKPOINT_ROOT / f"fold_{fold:03d}"


def _combined_paths() -> dict[str, Path]:
    return {
        "selection": Path("outputs/metrics/full_temporal_selection_results.csv"),
        "selected": Path("outputs/metrics/full_temporal_selected_configs.csv"),
        "recordings": Path("outputs/metrics/full_temporal_recording_metrics.csv"),
        "participant_metrics": Path("outputs/metrics/full_temporal_participant_metrics.csv"),
        "summary": Path("outputs/metrics/full_temporal_summary.json"),
        "predictions": Path("outputs/predictions/full_temporal_predictions.csv"),
        "comparison_figure": Path("outputs/figures/full_temporal_comparison.png"),
        "config_figure": Path("outputs/figures/full_temporal_config_distribution.png"),
        "latency_figure": Path("outputs/figures/full_temporal_latency.png"),
        "complete": Path("outputs/checkpoints/full_temporal_complete.json"),
    }


def _validate_signatures(config: dict[str, Any]) -> None:
    settings = config["temporal_pilot"]
    expected = {
        "base_loso_run_signature": "30cd12dae6311edebd08d5c15b1743c47c014e9ea0843bb91534764312776cbd",
        "full_calibration_run_signature": "c6678e5b6ab78dd8e45126d2a4479e8b295603c6f56dc43e53453977e7cc6422",
        "uncertainty_audit_run_signature": "82b3b7b2589a6b8c41a7ffd2acacb834c8d78c9fd129be63c468e3a448ae24c1",
    }
    bad = [name for name, value in expected.items() if settings.get(name) != value]
    if bad:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: " + ", ".join(bad))
    if temporal_config_sha256(settings) != EXPECTED_TEMPORAL_CONFIG_SHA256:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal config")
    if temporal_run_signature(settings) != (
        "e8f23962c2616a5ad8f55597fa387fd166d22ddb86660780c2f0d4c04a8e1bf3"
    ):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal pilot")


def _source_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """Verify all upstream markers and return their immutable digest map."""
    _validate_signatures(config)
    settings = config["temporal_pilot"]
    uncertainty_path = Path(settings["uncertainty_complete"])
    uncertainty = json.loads(uncertainty_path.read_text(encoding="utf-8"))
    if (
        uncertainty.get("completion_status") != "COMPLETE"
        or uncertainty.get("run_signature") != settings["uncertainty_audit_run_signature"]
        or file_sha256(uncertainty_path) != settings["uncertainty_complete_sha256"]
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: uncertainty completion")
    full_calibration = verify_full_calibration_complete(config)
    if full_calibration is None:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration incomplete")
    if full_calibration.get("full_calibration_run_signature") != settings["full_calibration_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full calibration")
    pilot = verify_temporal_complete(config)
    pilot_path = Path("outputs/checkpoints/temporal_pilot_complete.json")
    if pilot is None or file_sha256(pilot_path) != TEMPORAL_PILOT_COMPLETION_SHA256:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal pilot completion")

    loso_markers = validate_source_fold_checkpoints(config)
    calibration_markers: dict[str, str] = {}
    fold_sources: dict[str, dict[str, str]] = {}
    for fold in range(FULL_FOLD_COUNT):
        marker = verify_full_calibration_fold(config, fold)
        if marker is None:
            raise FileNotFoundError(f"Full calibration fold marker eksik: {fold}")
        name = f"fold_{fold:03d}"
        calibration_markers[name] = file_sha256(
            Path(settings["full_calibration_checkpoint_root"]) / name / "complete.json"
        )
        fold_sources[name] = temporal_source_hashes(settings, fold)
    return {
        "global_sources": temporal_source_hashes(settings),
        "source_loso_fold_markers": loso_markers,
        "source_calibration_fold_markers": calibration_markers,
        "fold_source_hashes": fold_sources,
        "temporal_pilot_completion_sha256": file_sha256(pilot_path),
    }


def _scope(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[int, int], dict[int, int]]:
    canonical = _canonical_metadata(config["temporal_pilot"])
    if (
        len(canonical) != EXPECTED_PREDICTION_ROWS
        or canonical["window_id"].nunique() != EXPECTED_PREDICTION_ROWS
        or canonical["participant_key"].nunique() != FULL_FOLD_COUNT
        or canonical["recording_key"].nunique() != EXPECTED_RECORDING_COUNT
        or canonical.groupby("recording_key")["outer_fold"].nunique().max() != 1
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal canonical kapsam")
    counts = canonical.groupby("outer_fold", sort=True).size().astype(int).to_dict()
    recording_counts = canonical.groupby("outer_fold", sort=True)["recording_key"].nunique().astype(int).to_dict()
    if set(counts) != set(range(FULL_FOLD_COUNT)) or sum(counts.values()) != EXPECTED_PREDICTION_ROWS:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: outer-fold kapsam")
    classes = canonical["condition"].value_counts().to_dict()
    if classes != {"attentive": 40_576, "distracted_dual_task": 40_576}:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal sınıf kapsamı")
    return canonical, counts, recording_counts


def validate_full_temporal_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["temporal_pilot"]
    discovered = discover_outer_folds(config)
    if [fold for fold, _ in discovered] != list(range(FULL_FOLD_COUNT)):
        raise RuntimeError("Full temporal değerlendirme sıralı 0..57 fold gerektirir.")
    snapshot = _source_snapshot(config)
    canonical, counts, recording_counts = _scope(config)
    candidates = build_temporal_candidates(settings)
    if len(candidates) != 72 or len(canonical) != EXPECTED_PREDICTION_ROWS:
        raise RuntimeError("Full temporal plan kapsamı beklenen sayılarla uyuşmuyor.")
    return {
        "status": "PLAN_VALID",
        "outer_fold_count": FULL_FOLD_COUNT,
        "participant_count": canonical["participant_key"].nunique(),
        "candidate_count_per_fold": len(candidates),
        "selection_result_row_count": FULL_FOLD_COUNT * len(candidates),
        "selected_config_count": FULL_FOLD_COUNT,
        "recording_count": sum(recording_counts.values()),
        "expected_outer_prediction_count": sum(counts.values()),
        "planned_inner_calibrator_fit_count": EXPECTED_CROSS_FITS,
        "base_model_fit_count": 0,
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "outer_label_selection_use_count": 0,
        "output_write_count": 0,
        "temporal_config_sha256": temporal_config_sha256(settings),
        "full_temporal_run_signature": full_temporal_run_signature(settings),
        "verified_loso_fold_marker_count": len(snapshot["source_loso_fold_markers"]),
        "verified_calibration_fold_marker_count": len(snapshot["source_calibration_fold_markers"]),
    }


def _fold_source_hashes(config: dict[str, Any], fold: int) -> dict[str, str]:
    settings = config["temporal_pilot"]
    result = temporal_source_hashes(settings, fold)
    result["temporal_pilot_complete"] = file_sha256(
        "outputs/checkpoints/temporal_pilot_complete.json"
    )
    return result


def _cleanup_markerless_fold(root: Path) -> list[str]:
    if (root / "complete.json").exists():
        return []
    removed: list[str] = []
    for name in FOLD_FILES:
        for path in (root / name, Path(str(root / name) + ".partial"), Path(str(root / name) + ".finalizing")):
            if path.is_file():
                path.unlink()
                removed.append(path.as_posix())
    return removed


def verify_full_temporal_fold(
    config: dict[str, Any], fold: int, *, expected_predictions: int,
    expected_recordings: int,
) -> dict[str, Any] | None:
    settings = config["temporal_pilot"]
    root = _fold_root(fold)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            _cleanup_markerless_fold(root)
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal fold marker")
    if marker.get("full_temporal_run_signature") != full_temporal_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full temporal fold")
    if marker.get("source_hashes") != _fold_source_hashes(config, fold):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal source hashes")
    for name in FOLD_FILES:
        path = root / name
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full temporal {name}")
    counts = {
        "selection_rows": csv_row_count(root / FOLD_FILES[0]),
        "selected_config_rows": 1,
        "outer_prediction_rows": csv_row_count(root / FOLD_FILES[2]),
        "recording_metric_rows": csv_row_count(root / FOLD_FILES[3]),
        "metric_rows": 1,
    }
    expected = {
        "selection_rows": 72,
        "selected_config_rows": 1,
        "outer_prediction_rows": expected_predictions,
        "recording_metric_rows": expected_recordings,
        "metric_rows": 1,
    }
    if counts != expected or marker.get("counts") != counts:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal fold counts")
    selected_text = (root / FOLD_FILES[1]).read_text(encoding="utf-8")
    if any(token in selected_text for token in ('"y_true"', '"outer_metrics"', '"selected_metrics"')):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: selected config outer leakage")
    predictions = pd.read_csv(root / FOLD_FILES[2], usecols=["window_id", "participant_key"])
    if predictions["window_id"].duplicated().any() or predictions["participant_key"].nunique() != 1:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal prediction keys")
    if marker.get("participant_overlap_count") != 0 or marker.get("noncanonical_gap_count") != 0:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal leakage/sequence")
    return marker


def _fold_payload(
    config: dict[str, Any], fold: int, canonical: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any], int, int, dict[str, str]]:
    settings = config["temporal_pilot"]
    development, oof, outer, _, participant, methods = _load_fold(config, fold, canonical)
    development, fits, overlap = _cross_fitted_probabilities(
        development, oof, methods, config["calibration_pilot"]
    )
    development = development.sort_values(["recording_key", "window_index"], kind="mergesort").reset_index(drop=True)
    outer = outer.sort_values(["recording_key", "window_index"], kind="mergesort").reset_index(drop=True)
    stride = infer_stride_samples(development)
    checked_development, actual_stride = validate_temporal_sequence(
        development, expected_stride_samples=stride
    )
    checked_outer, outer_stride = validate_temporal_sequence(outer, expected_stride_samples=stride)
    if actual_stride != 256 or outer_stride != 256 or float(settings["sampling_rate"]) != 128.0:
        raise RuntimeError("Temporal zaman tanımları 128 Hz / 512 / 256 ile uyuşmuyor.")
    if not (checked_outer["stop_sample"] - checked_outer["start_sample"]).eq(512).all():
        raise RuntimeError("Temporal pencere uzunluğu 512 örnek değil.")
    selection, selected = _candidate_results(
        checked_development.drop(columns="sequence_discontinuity"),
        build_temporal_candidates(settings), stride_samples=stride,
        sampling_rate=float(settings["sampling_rate"]),
    )
    selection = [{"outer_fold": fold, **row} for row in selection]
    states = apply_temporal_candidate(outer, selected, stride_samples=stride)
    recordings = recording_metrics(states, stride_seconds=stride / float(settings["sampling_rate"]))
    metrics = temporal_metrics(recordings)
    instantaneous, persistence = _baseline_summary(
        outer, settings, stride, float(settings["sampling_rate"])
    )
    selected_config = {
        key: selected[key] for key in (
            "temporal_candidate_id", "alpha", "distraction_threshold", "required_consecutive",
            "uncertainty_policy", "recovery_threshold", "required_recovery_windows",
            "state_transition_schema_version",
        )
    }
    selected_config.update({
        "outer_fold": fold,
        "test_participant_key": participant,
        "selection_source": "cross_fitted_inner_oof_only",
        "outer_label_fields_included": False,
    })
    keep = [
        "outer_fold", "participant_key", "experiment", "subject_id", "recording_key", "window_id",
        "session", "condition", "task", "window_index", "start_sample", "stop_sample",
        "start_seconds", "stop_seconds", "y_true", "p_lr", "p_svm", "p_rf",
        "smoothed_probability", "attention_state", "confidence_state", "vote_disagreement",
        "disagreement_suppressed", "distraction_streak", "recovery_streak", "alert_active",
        "alert_triggered", "recovery_completed", "sequence_discontinuity",
    ]
    states = states[keep]
    recordings.insert(0, "outer_fold", fold)
    recordings.insert(1, "evaluation_variant", "selected_temporal")
    metrics_payload = {
        "outer_fold": fold,
        "test_participant_key": participant,
        "selected_metrics": metrics,
        "instantaneous_lr_baseline": instantaneous,
        "simple_persistence_baseline": persistence,
        "recording_condition_counts": recordings.condition.value_counts().sort_index().to_dict(),
        "alert_count": int(recordings.alert_count.sum()),
        "recovery_count": int(recordings.recovery_count.sum()),
        "watch_duration_seconds": float(recordings.watch_duration_seconds.sum()),
        "uncertain_window_rate": float(states.confidence_state.eq("UNCERTAIN").mean()),
        "disagreement_suppression_count": int(states.disagreement_suppressed.sum()),
        "sequence_discontinuity_count": int(states.sequence_discontinuity.sum() - states.recording_key.nunique()),
        "participant_overlap_count": overlap,
        "calibration_cross_fit_count": fits,
        "base_model_fit_count": 0,
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
    }
    return selection, selected_config, states, recordings, metrics_payload, fits, overlap, methods


def run_full_temporal_fold(
    config: dict[str, Any], fold: int, canonical: pd.DataFrame, *,
    expected_predictions: int, expected_recordings: int,
) -> dict[str, Any]:
    existing = verify_full_temporal_fold(
        config, fold, expected_predictions=expected_predictions,
        expected_recordings=expected_recordings,
    )
    if existing is not None:
        return {
            "status": "VERIFIED_EXISTS", "outer_fold": fold,
            "test_participant_key": existing["test_participant_key"],
            "calibrator_cross_fit_count": 0, "base_model_fit_count": 0,
            "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0,
            "meta_model_fit_count": 0, "participant_overlap_count": 0,
            "convergence_warning_count": 0, "sequence_violation_count": 0,
        }
    sources = _fold_source_hashes(config, fold)
    selection, selected, states, recordings, metrics, fits, overlap, _ = _fold_payload(
        config, fold, canonical
    )
    root = _fold_root(fold)
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(root / FOLD_FILES[0], selection, list(selection[0]))
    atomic_json(root / FOLD_FILES[1], selected)
    atomic_csv(root / FOLD_FILES[2], states.to_dict("records"), list(states.columns))
    atomic_csv(root / FOLD_FILES[3], recordings.to_dict("records"), list(recordings.columns))
    atomic_json(root / FOLD_FILES[4], metrics)
    if sources != _fold_source_hashes(config, fold):
        raise RuntimeError("Full temporal kaynak dosyaları fold sırasında değişti.")
    counts = {
        "selection_rows": len(selection), "selected_config_rows": 1,
        "outer_prediction_rows": len(states), "recording_metric_rows": len(recordings),
        "metric_rows": 1,
    }
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_TEMPORAL_PROTOCOL,
        "outer_fold": fold,
        "test_participant_key": selected["test_participant_key"],
        "temporal_config_sha256": temporal_config_sha256(config["temporal_pilot"]),
        "temporal_pilot_run_signature": temporal_run_signature(config["temporal_pilot"]),
        "full_temporal_run_signature": full_temporal_run_signature(config["temporal_pilot"]),
        "source_hashes": sources,
        "selected_temporal_candidate_id": selected["temporal_candidate_id"],
        "counts": counts,
        "calibrator_cross_fit_count": fits,
        "base_model_fit_count": 0,
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "participant_overlap_count": overlap,
        "convergence_warning_count": 0,
        "duplicate_window_count": 0,
        "backward_time_count": 0,
        "noncanonical_gap_count": 0,
        "sequence_violation_count": 0,
        "sequence_gap_reset_count": metrics["sequence_discontinuity_count"],
        "file_sha256": {name: file_sha256(root / name) for name in FOLD_FILES},
    }
    atomic_json(root / "complete.json", marker)  # marker-last
    if verify_full_temporal_fold(
        config, fold, expected_predictions=expected_predictions,
        expected_recordings=expected_recordings,
    ) is None:
        raise RuntimeError("Full temporal fold doğrulanamadı.")
    return {
        "status": "COMPLETED", "outer_fold": fold,
        "test_participant_key": selected["test_participant_key"],
        "calibrator_cross_fit_count": fits, "base_model_fit_count": 0,
        "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0, "participant_overlap_count": overlap,
        "convergence_warning_count": 0, "sequence_violation_count": 0,
    }


def _assert_pilot_semantic_equality(fold: int) -> dict[str, bool]:
    if fold not in (0, 30):
        return {}
    full = _fold_root(fold)
    pilot = Path("outputs/checkpoints/temporal_pilot") / f"fold_{fold:03d}"
    for name in (FOLD_FILES[0], FOLD_FILES[2], FOLD_FILES[3]):
        pd.testing.assert_frame_equal(
            pd.read_csv(full / name), pd.read_csv(pilot / name),
            check_dtype=False, check_exact=True,
        )
    full_selected = json.loads((full / FOLD_FILES[1]).read_text(encoding="utf-8"))
    pilot_selected = json.loads((pilot / FOLD_FILES[1]).read_text(encoding="utf-8"))
    if full_selected != pilot_selected:
        raise RuntimeError(f"Full/pilot temporal config uyuşmazlığı: fold {fold}")
    full_metrics = json.loads((full / FOLD_FILES[4]).read_text(encoding="utf-8"))
    pilot_metrics = json.loads((pilot / FOLD_FILES[4]).read_text(encoding="utf-8"))
    if full_metrics != pilot_metrics:
        raise RuntimeError(f"Full/pilot temporal metrics uyuşmazlığı: fold {fold}")
    return {name: True for name in FOLD_FILES}


def _participant_metric_row(recordings: pd.DataFrame, variant: str) -> dict[str, Any]:
    metrics = temporal_metrics(recordings)
    participant = str(recordings["participant_key"].iloc[0])
    experiment = int(recordings["experiment"].iloc[0])
    fold = int(recordings["outer_fold"].iloc[0])
    weights = recordings["window_count"].to_numpy(float)
    return {
        "outer_fold": fold, "participant_key": participant, "experiment": experiment,
        "evaluation_variant": variant,
        **{name: metrics[name] for name in PARTICIPANT_METRIC_NAMES},
        "recording_count": int(len(recordings)),
        "alert_count": int(recordings["alert_count"].sum()),
        "recovery_count": int(recordings["recovery_count"].sum()),
        "watch_duration_seconds": float(recordings["watch_duration_seconds"].sum()),
        "participant_uncertain_window_rate": float(np.average(recordings["uncertain_window_rate"], weights=weights)),
        "disagreement_suppression_count": int(recordings["disagreement_suppression_count"].sum()),
    }


def _all_recording_metrics(
    selected_recordings: pd.DataFrame, predictions: pd.DataFrame, settings: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_map = predictions[["participant_key", "outer_fold"]].drop_duplicates().set_index("participant_key")["outer_fold"]
    instantaneous = _instantaneous_recordings(predictions)
    instantaneous.insert(0, "outer_fold", instantaneous["participant_key"].map(fold_map).astype(int))
    instantaneous.insert(1, "evaluation_variant", "instantaneous_lr")
    simple = {
        "temporal_candidate_id": "BASELINE-SIMPLE-PERSISTENCE", "alpha": 1.0,
        "distraction_threshold": .5, "required_consecutive": 5,
        "uncertainty_policy": "NONE", "recovery_threshold": settings["recovery_threshold"],
        "required_recovery_windows": settings["required_recovery_windows"],
    }
    temporal_input_columns = [
        "outer_fold", "participant_key", "experiment", "subject_id", "recording_key",
        "window_id", "session", "condition", "task", "window_index", "start_sample",
        "stop_sample", "start_seconds", "stop_seconds", "y_true", "p_lr", "p_svm", "p_rf",
    ]
    temporal_input = predictions.loc[:, temporal_input_columns].copy()
    states = apply_temporal_candidate(temporal_input, simple, stride_samples=256)
    persistence = recording_metrics(states, stride_seconds=2.0)
    persistence.insert(0, "outer_fold", persistence["participant_key"].map(fold_map).astype(int))
    persistence.insert(1, "evaluation_variant", "simple_persistence")
    combined = pd.concat([selected_recordings, instantaneous, persistence], ignore_index=True)
    combined = combined.sort_values(
        ["outer_fold", "participant_key", "evaluation_variant", "session", "recording_key"],
        kind="mergesort",
    ).reset_index(drop=True)
    participant_rows = [
        _participant_metric_row(group.reset_index(drop=True), str(variant))
        for (_, variant), group in combined.groupby(["outer_fold", "evaluation_variant"], sort=True)
    ]
    participant = pd.DataFrame(participant_rows).sort_values(
        ["outer_fold", "participant_key", "evaluation_variant"], kind="mergesort"
    ).reset_index(drop=True)
    return combined, participant


def _frequency(values: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in values.value_counts().sort_index().items()}


def _mean_metrics(frame: pd.DataFrame) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for column in (*PARTICIPANT_METRIC_NAMES, "alert_count", "recovery_count", "watch_duration_seconds", "participant_uncertain_window_rate", "disagreement_suppression_count"):
        values = pd.to_numeric(frame[column], errors="coerce")
        result[column] = None if values.notna().sum() == 0 else float(values.mean())
    return result


def _distribution(values: pd.Series) -> dict[str, float | None]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {"min": None, "median": None, "max": None}
    return {"min": float(numeric.min()), "median": float(numeric.median()), "max": float(numeric.max())}


def _build_summary(
    config: dict[str, Any], selection: pd.DataFrame, selected: pd.DataFrame,
    recordings: pd.DataFrame, participant: pd.DataFrame, predictions: pd.DataFrame,
    source_snapshot: dict[str, Any], markers: list[dict[str, Any]],
) -> dict[str, Any]:
    variants = ("selected_temporal", "instantaneous_lr", "simple_persistence")
    macro = {
        variant: _mean_metrics(participant.loc[participant.evaluation_variant.eq(variant)])
        for variant in variants
    }
    experiments = {
        str(int(experiment)): {
            variant: _mean_metrics(group.loc[group.evaluation_variant.eq(variant)])
            for variant in variants
        }
        for experiment, group in participant.groupby("experiment", sort=True)
    }
    pooled = {
        variant: temporal_metrics(recordings.loc[recordings.evaluation_variant.eq(variant)])
        for variant in variants
    }
    indexed = participant.set_index(["participant_key", "evaluation_variant"])
    differences: dict[str, Any] = {}
    for baseline in ("simple_persistence", "instantaneous_lr"):
        metric_rows: dict[str, Any] = {}
        for metric in PARTICIPANT_METRIC_NAMES:
            delta = indexed.xs("selected_temporal", level="evaluation_variant")[metric] - indexed.xs(baseline, level="evaluation_variant")[metric]
            metric_rows[metric] = {
                "mean": float(delta.mean()), "median": float(delta.median()),
                "min": float(delta.min()), "max": float(delta.max()),
            }
        differences[baseline] = metric_rows
    selected_with_experiment = selected.copy()
    selected_with_experiment["experiment"] = selected_with_experiment["test_participant_key"].str.extract(r"^exp(\d+)_", expand=False).astype(int)

    def config_distribution(frame: pd.DataFrame) -> dict[str, Any]:
        return {
            "alpha": _frequency(frame["alpha"]),
            "distraction_threshold": _frequency(frame["distraction_threshold"]),
            "required_consecutive": _frequency(frame["required_consecutive"]),
            "uncertainty_policy": _frequency(frame["uncertainty_policy"]),
            "temporal_candidate_id": _frequency(frame["temporal_candidate_id"]),
        }

    selected_participants = participant.loc[participant.evaluation_variant.eq("selected_temporal")]
    selected_recordings = recordings.loc[recordings.evaluation_variant.eq("selected_temporal")]
    return {
        "completion_status": "COMPLETE",
        "interpretation": "recording_level_constant_condition_evaluation_not_real_time_transition_success",
        "recording_ground_truth_limitation": "condition_is_constant_within_each_recording_no_observed_within_recording_attention_transition",
        "primary_comparison": {
            "name": "inner_selected_temporal_minus_fixed_simple_persistence",
            "metric": "participant_macro_recording_balanced_accuracy",
            "mean_difference": differences["simple_persistence"]["participant_macro_recording_balanced_accuracy"]["mean"],
        },
        "outer_fold_count": FULL_FOLD_COUNT,
        "participant_count": int(predictions.participant_key.nunique()),
        "candidate_count_per_fold": 72,
        "selection_result_row_count": len(selection),
        "selected_config_count": len(selected),
        "source_recording_count": int(predictions.recording_key.nunique()),
        "recording_metric_row_count": len(recordings),
        "participant_metric_row_count": len(participant),
        "outer_prediction_count": len(predictions),
        "unique_window_count": int(predictions.window_id.nunique()),
        "class_counts": {str(k): int(v) for k, v in predictions.condition.value_counts().sort_index().items()},
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": EXPECTED_CROSS_FITS,
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "participant_overlap_count": 0,
        "outer_label_selection_use_count": 0,
        "duplicate_window_count": 0,
        "backward_time_count": 0,
        "noncanonical_gap_count": 0,
        "sequence_violation_count": 0,
        "sequence_gap_reset_count": int(sum(marker["sequence_gap_reset_count"] for marker in markers)),
        "convergence_warning_count": int(sum(marker["convergence_warning_count"] for marker in markers)),
        "participant_macro": macro,
        "experiments": experiments,
        "pooled_secondary": pooled,
        "selected_minus_baselines": differences,
        "configuration_distribution": {
            "overall": config_distribution(selected_with_experiment),
            "by_experiment": {
                str(int(experiment)): config_distribution(group)
                for experiment, group in selected_with_experiment.groupby("experiment", sort=True)
            },
            "threshold_0_55_fold_count": int(np.isclose(selected_with_experiment.distraction_threshold, .55).sum()),
            "threshold_0_55_fold_rate": float(np.isclose(selected_with_experiment.distraction_threshold, .55).mean()),
            "policy_none_fold_count": int(selected_with_experiment.uncertainty_policy.eq("NONE").sum()),
            "policy_none_fold_rate": float(selected_with_experiment.uncertainty_policy.eq("NONE").mean()),
            "total_disagreement_suppression_count": int(selected_recordings.disagreement_suppression_count.sum()),
        },
        "selected_participant_distributions": {
            "false_alert_rate": _distribution(selected_participants.participant_macro_attentive_false_alert_rate),
            "attentive_alert_burden": _distribution(selected_participants.participant_macro_attentive_alert_burden),
        },
        "fold_30_like_failures": {
            "false_alert_rate_1_participant_count": int(np.isclose(selected_participants.participant_macro_attentive_false_alert_rate, 1.0).sum()),
            "attentive_burden_ge_0_90_participant_count": int(selected_participants.participant_macro_attentive_alert_burden.ge(.90).sum()),
            "recording_balanced_accuracy_0_50_participant_count": int(np.isclose(selected_participants.participant_macro_recording_balanced_accuracy, .50).sum()),
        },
        "temporal_config_sha256": temporal_config_sha256(config["temporal_pilot"]),
        "temporal_pilot_run_signature": temporal_run_signature(config["temporal_pilot"]),
        "full_temporal_run_signature": full_temporal_run_signature(config["temporal_pilot"]),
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


def _save_figures(participant: pd.DataFrame, selected: pd.DataFrame, paths: dict[str, Path]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["selected_temporal", "simple_persistence", "instantaneous_lr"]
    means = participant.groupby("evaluation_variant")["participant_macro_recording_balanced_accuracy"].mean().reindex(order)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(range(len(means)), means.to_numpy(float))
    axis.set_xticks(range(len(means)), [name.replace("_", "\n") for name in means.index])
    axis.set_ylabel("Participant-macro recording balanced accuracy")
    axis.set_title("58-fold temporal evaluation")
    figure.tight_layout(); _save_figure_atomic(figure, paths["comparison_figure"]); plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    for axis, column in zip(axes.ravel(), ("alpha", "distraction_threshold", "required_consecutive", "uncertainty_policy"), strict=True):
        counts = selected[column].astype(str).value_counts().sort_index()
        axis.bar(counts.index, counts.to_numpy(int)); axis.set_title(column); axis.tick_params(axis="x", rotation=20)
    figure.tight_layout(); _save_figure_atomic(figure, paths["config_figure"]); plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    for variant in order:
        values = participant.loc[participant.evaluation_variant.eq(variant), "participant_macro_median_first_alert_latency_seconds"].dropna()
        axis.hist(values, bins=15, alpha=.45, label=variant)
    axis.set_xlabel("Median first-alert latency (s)"); axis.set_ylabel("Participant count"); axis.legend()
    axis.set_title("Distracted-recording first-alert latency")
    figure.tight_layout(); _save_figure_atomic(figure, paths["latency_figure"]); plt.close(figure)


def cleanup_markerless_combined_outputs() -> list[str]:
    paths = _combined_paths()
    if paths["complete"].exists():
        return []
    removed: list[str] = []
    for name, path in paths.items():
        if name == "complete":
            continue
        for candidate in (path, Path(str(path) + ".partial"), Path(str(path) + ".finalizing")):
            if candidate.is_file():
                candidate.unlink(); removed.append(candidate.as_posix())
    return removed


def verify_full_temporal_complete(config: dict[str, Any]) -> dict[str, Any] | None:
    paths = _combined_paths()
    if not paths["complete"].is_file():
        return None
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal completion")
    if marker.get("full_temporal_run_signature") != full_temporal_run_signature(config["temporal_pilot"]):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full temporal combined")
    if marker.get("source_snapshot") != _source_snapshot(config):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal source snapshot")
    for name, path in paths.items():
        if name != "complete" and (not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path)):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full temporal combined {name}")
    expected = {
        "selection": EXPECTED_SELECTION_ROWS, "selected": EXPECTED_SELECTED_ROWS,
        "recordings": EXPECTED_RECORDING_METRIC_ROWS,
        "participant_metrics": EXPECTED_PARTICIPANT_METRIC_ROWS,
        "predictions": EXPECTED_PREDICTION_ROWS,
    }
    actual = {name: csv_row_count(paths[name]) for name in expected}
    if marker.get("counts") != actual or actual != expected:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal combined counts")
    fold_hashes = {
        f"fold_{fold:03d}": file_sha256(_fold_root(fold) / "complete.json")
        for fold in range(FULL_FOLD_COUNT)
    }
    if marker.get("fold_marker_sha256") != fold_hashes:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full temporal fold markers")
    return marker


def finalize_full_temporal(
    config: dict[str, Any], canonical: pd.DataFrame, counts: dict[int, int],
    recording_counts: dict[int, int], *, source_snapshot: dict[str, Any],
) -> dict[str, Any]:
    existing = verify_full_temporal_complete(config)
    if existing is not None:
        return {"status": "VERIFIED_COMPLETE", "marker": existing}
    roots: list[Path] = []
    markers: list[dict[str, Any]] = []
    for fold in range(FULL_FOLD_COUNT):
        marker = verify_full_temporal_fold(
            config, fold, expected_predictions=counts[fold],
            expected_recordings=recording_counts[fold],
        )
        if marker is None:
            raise RuntimeError(f"Full temporal finalize öncesi eksik fold: {fold}")
        roots.append(_fold_root(fold)); markers.append(marker)
    selection = pd.concat([pd.read_csv(root / FOLD_FILES[0]) for root in roots], ignore_index=True).sort_values(
        ["outer_fold", "temporal_candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    selected = pd.DataFrame([
        json.loads((root / FOLD_FILES[1]).read_text(encoding="utf-8")) for root in roots
    ]).sort_values("outer_fold", kind="mergesort").reset_index(drop=True)
    predictions = pd.concat([pd.read_csv(root / FOLD_FILES[2]) for root in roots], ignore_index=True).sort_values(
        ["outer_fold", "participant_key", "session", "recording_key", "start_seconds", "window_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    selected_recordings = pd.concat([
        pd.read_csv(root / FOLD_FILES[3]) for root in roots
    ], ignore_index=True)
    if (
        len(selection) != EXPECTED_SELECTION_ROWS or len(selected) != EXPECTED_SELECTED_ROWS
        or len(predictions) != EXPECTED_PREDICTION_ROWS
        or predictions.window_id.nunique() != EXPECTED_PREDICTION_ROWS
        or predictions.recording_key.nunique() != EXPECTED_RECORDING_COUNT
    ):
        raise RuntimeError("Combined full temporal kapsam doğrulaması başarısız.")
    source_keys = canonical[["outer_fold", "window_id"]].sort_values(["outer_fold", "window_id"], kind="mergesort").reset_index(drop=True)
    output_keys = predictions[["outer_fold", "window_id"]].sort_values(["outer_fold", "window_id"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(source_keys, output_keys, check_dtype=False, check_exact=True)
    recordings, participant = _all_recording_metrics(
        selected_recordings, predictions, config["temporal_pilot"]
    )
    if len(recordings) != EXPECTED_RECORDING_METRIC_ROWS or len(participant) != EXPECTED_PARTICIPANT_METRIC_ROWS:
        raise RuntimeError("Combined temporal baseline metric kapsamı geçersiz.")
    paths = _combined_paths()
    atomic_csv(paths["selection"], selection.to_dict("records"), list(selection.columns))
    atomic_csv(paths["selected"], selected.to_dict("records"), list(selected.columns))
    atomic_csv(paths["recordings"], recordings.to_dict("records"), list(recordings.columns))
    atomic_csv(paths["participant_metrics"], participant.to_dict("records"), list(participant.columns))
    atomic_csv(paths["predictions"], predictions.to_dict("records"), list(predictions.columns))
    _save_figures(participant, selected, paths)
    summary = _build_summary(
        config, selection, selected, recordings, participant, predictions,
        source_snapshot, markers,
    )
    atomic_json(paths["summary"], summary)
    marker = {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_TEMPORAL_PROTOCOL,
        "temporal_config_sha256": temporal_config_sha256(config["temporal_pilot"]),
        "temporal_pilot_run_signature": temporal_run_signature(config["temporal_pilot"]),
        "full_temporal_run_signature": full_temporal_run_signature(config["temporal_pilot"]),
        "source_snapshot": source_snapshot,
        "fold_marker_sha256": summary["fold_marker_sha256"],
        "counts": {
            "selection": len(selection), "selected": len(selected),
            "recordings": len(recordings), "participant_metrics": len(participant),
            "predictions": len(predictions),
        },
        "file_sha256": {name: file_sha256(path) for name, path in paths.items() if name != "complete"},
        "base_model_fit_count": 0,
        "calibration_cross_fit_count": EXPECTED_CROSS_FITS,
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "participant_overlap_count": 0,
        "sequence_violation_count": 0,
        "pilot_semantic_equality": summary["pilot_semantic_equality"],
    }
    atomic_json(paths["complete"], marker)  # combined marker-last
    if verify_full_temporal_complete(config) is None:
        raise RuntimeError("Combined full temporal çıktı doğrulanamadı.")
    return {"status": "COMPLETED", "marker": marker, "summary": summary}


def _immutable_snapshot(config: dict[str, Any]) -> dict[str, tuple[str, int]]:
    settings = config["temporal_pilot"]
    paths = list({path.resolve() for path in (
        Path(settings["uncertainty_predictions"]), Path(settings["uncertainty_complete"]),
        Path(settings["full_calibration_complete"]), Path(settings["inner_manifest"]),
        Path("outputs/features/features.csv.partial"),
        Path("outputs/logs/feature_invalid_windows.csv.partial"),
    ) if path.is_file()})
    for fold in range(FULL_FOLD_COUNT):
        paths.extend([
            (Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "complete.json").resolve(),
            (Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_inner_oof_scores.npz").resolve(),
            (Path(settings["full_calibration_checkpoint_root"]) / f"fold_{fold:03d}" / "complete.json").resolve(),
            (Path(settings["full_calibration_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_calibrators.json").resolve(),
        ])
    return {str(path): (file_sha256(path), path.stat().st_mtime_ns) for path in paths}


def _run_fold_worker(
    config: dict[str, Any], fold: int, expected_predictions: int,
    expected_recordings: int,
) -> dict[str, Any]:
    """Process-safe fold entry point; every worker reads sources only."""
    canonical = _canonical_metadata(config["temporal_pilot"])
    return run_full_temporal_fold(
        config, fold, canonical, expected_predictions=expected_predictions,
        expected_recordings=expected_recordings,
    )


def run_full_temporal(
    config: dict[str, Any], *, confirmed: bool, report_progress: bool = True,
) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Full temporal değerlendirme için --confirm-full-run gerekli.")
    plan = validate_full_temporal_plan(config)
    source_snapshot = _source_snapshot(config)
    immutable_before = _immutable_snapshot(config)
    canonical, counts, recording_counts = _scope(config)
    removed = cleanup_markerless_combined_outputs()
    started = time.perf_counter()
    fold_results: list[dict[str, Any]] = []
    ordered_folds = [fold for fold, _ in discover_outer_folds(config)]
    worker_count = min(8, os.cpu_count() or 1, FULL_FOLD_COUNT)
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            fold: executor.submit(
                _run_fold_worker, config, fold, counts[fold], recording_counts[fold]
            )
            for fold in ordered_folds
        }
        for index, fold in enumerate(ordered_folds, start=1):
            result = futures[fold].result()
            fold_results.append(result)
            if report_progress:
                elapsed = time.perf_counter() - started
                eta = elapsed / index * (FULL_FOLD_COUNT - index)
                print(
                    f"PROGRESS {index}/58 fold={fold:03d} status={result['status']} "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s workers={worker_count} base_fit=0 "
                    f"inner_calibrator_fit={sum(row['calibrator_cross_fit_count'] for row in fold_results)} "
                    f"final_calibrator_fit=0 temporal_fit=0 meta_fit=0 "
                    f"warnings={sum(row['convergence_warning_count'] for row in fold_results)} "
                    f"participant_leakage={sum(row['participant_overlap_count'] for row in fold_results)} "
                    f"sequence_violations={sum(row['sequence_violation_count'] for row in fold_results)}",
                    file=sys.stderr, flush=True,
                )
    final = finalize_full_temporal(
        config, canonical, counts, recording_counts, source_snapshot=source_snapshot
    )
    if source_snapshot != _source_snapshot(config) or immutable_before != _immutable_snapshot(config):
        raise RuntimeError("Full temporal kaynak hash/mtime değerleri değişti.")
    return {
        "status": "FULL_TEMPORAL_COMPLETE",
        "plan": plan,
        "fold_status_counts": {
            status: sum(row["status"] == status for row in fold_results)
            for status in ("COMPLETED", "VERIFIED_EXISTS")
        },
        "finalization": final["status"],
        "recomputation_count": int(sum(row["status"] == "COMPLETED" for row in fold_results)),
        "base_model_fit_count": 0,
        "calibrator_cross_fit_count": int(sum(row["calibrator_cross_fit_count"] for row in fold_results)),
        "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0,
        "meta_model_fit_count": 0,
        "participant_overlap_count": int(sum(row["participant_overlap_count"] for row in fold_results)),
        "sequence_violation_count": int(sum(row["sequence_violation_count"] for row in fold_results)),
        "convergence_warning_count": int(sum(row["convergence_warning_count"] for row in fold_results)),
        "source_hash_mtime_change_count": 0,
        "removed_stale_combined_outputs": removed,
        "elapsed_seconds": float(time.perf_counter() - started),
        "full_temporal_run_signature": plan["full_temporal_run_signature"],
    }
