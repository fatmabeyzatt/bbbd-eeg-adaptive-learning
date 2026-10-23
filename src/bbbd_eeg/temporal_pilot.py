"""Atomic two-fold temporal attention-state engineering pilot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bbbd_eeg.calibration import apply_calibrator, fit_calibrator
from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError, SignatureMismatchError, atomic_csv, atomic_json,
    csv_row_count, file_sha256,
)
from bbbd_eeg.full_nested_evaluation import _row_mapping_sha256
from bbbd_eeg.temporal_state import (
    STATE_TRANSITION_SCHEMA_VERSION, apply_temporal_candidate,
    _apply_temporal_candidate_to_validated,
    build_temporal_candidates, choose_temporal_candidate, infer_stride_samples,
    recording_metrics, temporal_metrics, validate_temporal_sequence,
)


MODEL_ORDER = ("logistic_regression", "linear_svm", "random_forest")
MODEL_SCORE_COLUMNS = {
    "logistic_regression": "logistic_regression_score",
    "linear_svm": "linear_svm_score",
    "random_forest": "random_forest_score",
}
PROBABILITY_COLUMNS = {
    "logistic_regression": "p_lr", "linear_svm": "p_svm", "random_forest": "p_rf",
}
FOLD_FILES = (
    "temporal_selection_results.csv", "selected_temporal_config.json",
    "temporal_outer_predictions.csv", "temporal_recording_metrics.csv", "temporal_metrics.json",
)
COMBINED_PATHS = {
    "selection": Path("outputs/metrics/temporal_pilot_selection_results.csv"),
    "selected": Path("outputs/metrics/temporal_pilot_selected_configs.csv"),
    "recordings": Path("outputs/metrics/temporal_pilot_recording_metrics.csv"),
    "summary": Path("outputs/metrics/temporal_pilot_summary.json"),
    "predictions": Path("outputs/predictions/temporal_pilot_predictions.csv"),
    "figure": Path("outputs/figures/temporal_pilot_timeline.png"),
    "complete": Path("outputs/checkpoints/temporal_pilot_complete.json"),
}


def _hash(payload: Any) -> str:
    value = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def temporal_config_sha256(settings: dict[str, Any]) -> str:
    return _hash(settings)


def _fold_root(settings: dict[str, Any], fold: int) -> Path:
    return Path(settings["checkpoint_root"]) / f"fold_{fold:03d}"


def _source_paths(settings: dict[str, Any], fold: int | None = None) -> dict[str, Path]:
    paths = {
        "uncertainty_predictions": Path(settings["uncertainty_predictions"]),
        "uncertainty_summary": Path(settings["uncertainty_summary"]),
        "uncertainty_complete": Path(settings["uncertainty_complete"]),
        "full_calibration_complete": Path(settings["full_calibration_complete"]),
        "inner_manifest": Path(settings["inner_manifest"]),
    }
    if fold is not None:
        paths.update({
            "full_loso_fold_complete": Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "complete.json",
            "full_loso_fold_oof": Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_inner_oof_scores.npz",
            "full_calibration_fold_complete": Path(settings["full_calibration_checkpoint_root"]) / f"fold_{fold:03d}" / "complete.json",
            "full_calibration_fold_selected": Path(settings["full_calibration_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_calibrators.json",
        })
    return paths


def temporal_source_hashes(settings: dict[str, Any], fold: int | None = None) -> dict[str, str]:
    actual = {name: file_sha256(path) for name, path in _source_paths(settings, fold).items()}
    expected = {
        "uncertainty_predictions": settings["uncertainty_predictions_sha256"],
        "uncertainty_summary": settings["uncertainty_summary_sha256"],
        "uncertainty_complete": settings["uncertainty_complete_sha256"],
        "full_calibration_complete": settings["full_calibration_complete_sha256"],
        "inner_manifest": settings["inner_manifest_sha256"],
    }
    bad = [name for name, digest in expected.items() if actual.get(name) != digest]
    if bad:
        raise CorruptCheckpointError("SOURCE_HASH_MISMATCH: " + ", ".join(bad))
    return actual


def temporal_run_signature(settings: dict[str, Any]) -> str:
    fold_hashes = {
        f"fold_{fold:03d}": temporal_source_hashes(settings, int(fold))
        for fold in settings["pilot_outer_folds"]
    }
    return _hash({
        "protocol_version": settings["protocol_version"],
        "state_transition_schema_version": STATE_TRANSITION_SCHEMA_VERSION,
        "base_loso_run_signature": settings["base_loso_run_signature"],
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "uncertainty_audit_run_signature": settings["uncertainty_audit_run_signature"],
        "temporal_config_sha256": temporal_config_sha256(settings),
        "candidate_grid": build_temporal_candidates(settings),
        "fold_source_hashes": fold_hashes,
    })


def _canonical_metadata(settings: dict[str, Any]) -> pd.DataFrame:
    usecols = [
        "outer_fold", "window_id", "recording_key", "participant_key", "experiment",
        "subject_id", "session", "condition", "task", "window_index", "start_sample",
        "stop_sample", "start_seconds", "stop_seconds", "y_true", "p_lr", "p_svm", "p_rf",
    ]
    frame = pd.read_csv(settings["uncertainty_predictions"], usecols=usecols)
    if len(frame) != 81_152 or frame.window_id.nunique() != 81_152:
        raise CorruptCheckpointError("Uncertainty prediction canonical kapsamı geçersiz.")
    frame = frame.sort_values(["recording_key", "window_index"], kind="mergesort").reset_index(drop=True)
    if not ((frame.condition.eq("distracted_dual_task")) == frame.y_true.eq(1)).all():
        raise CorruptCheckpointError("Temporal positive-class eşlemesi geçersiz.")
    return frame


def _test_participant(frame: pd.DataFrame, fold: int) -> str:
    values = frame.loc[frame.outer_fold.eq(fold), "participant_key"].unique()
    if len(values) != 1:
        raise CorruptCheckpointError(f"Outer fold test participant kapsamı geçersiz: {fold}")
    return str(values[0])


def _load_fold(
    config: dict[str, Any], fold: int, canonical: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, dict[str, str], str, dict[str, str]]:
    settings = config["temporal_pilot"]
    sources = temporal_source_hashes(settings, fold)
    test_participant = _test_participant(canonical, fold)
    oof_path = Path(settings["full_loso_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_inner_oof_scores.npz"
    with np.load(oof_path, allow_pickle=False) as source:
        oof = {name: source[name].copy() for name in source.files}
    indices = oof["source_row_index"].astype(np.int64)
    if not np.array_equal(indices, np.flatnonzero(canonical.participant_key.ne(test_participant).to_numpy())):
        raise CorruptCheckpointError("OOF source index/test participant ayrımı geçersiz.")
    development = canonical.iloc[indices].reset_index(drop=True)
    mapping = _row_mapping_sha256(indices, development.window_id.astype(str).to_numpy())
    if mapping != str(oof["row_mapping_sha256"].item()):
        raise CorruptCheckpointError("OOF canonical window anahtar hizalaması geçersiz.")
    if not np.array_equal(development.y_true.to_numpy(np.int8), oof["y_true"]):
        raise CorruptCheckpointError("OOF label hizalaması geçersiz.")
    assignments = pd.read_csv(settings["inner_manifest"])
    assignments = assignments.loc[assignments.outer_fold.eq(fold)]
    fold_map = assignments.set_index("participant_key").inner_fold.to_dict()
    expected_fold = development.participant_key.map(fold_map)
    if expected_fold.isna().any() or not np.array_equal(expected_fold.to_numpy(np.int8), oof["inner_fold"]):
        raise CorruptCheckpointError("OOF inner participant-fold hizalaması geçersiz.")
    selected_path = Path(settings["full_calibration_checkpoint_root"]) / f"fold_{fold:03d}" / "selected_calibrators.json"
    payload = json.loads(selected_path.read_text(encoding="utf-8"))
    methods = {row["model_name"]: row["method_id"] for row in payload["selected_calibrators"]}
    if set(methods) != set(MODEL_ORDER) or payload["test_participant_key"] != test_participant:
        raise CorruptCheckpointError("Selected calibrator kapsamı geçersiz.")
    outer = canonical.loc[canonical.outer_fold.eq(fold)].reset_index(drop=True)
    if set(outer.participant_key) != {test_participant}:
        raise CorruptCheckpointError("Outer temporal participant sızıntısı.")
    return development, oof, outer, sources, test_participant, methods


def _cross_fitted_probabilities(
    development: pd.DataFrame, oof: dict[str, np.ndarray], methods: dict[str, str],
    calibration_settings: dict[str, Any],
) -> tuple[pd.DataFrame, int, int]:
    result = development.copy(); fit_count = 0; participant_overlap = 0
    folds = oof["inner_fold"].astype(np.int8); y = oof["y_true"].astype(np.int8)
    for model in MODEL_ORDER:
        probabilities = np.empty(len(result), dtype=np.float64)
        scores = oof[MODEL_SCORE_COLUMNS[model]].astype(np.float64)
        method = methods[model]
        for validation_fold in sorted(np.unique(folds)):
            validation = folds == validation_fold; training = ~validation
            train_participants = set(result.loc[training, "participant_key"])
            validation_participants = set(result.loc[validation, "participant_key"])
            overlap = train_participants & validation_participants
            participant_overlap += len(overlap)
            if overlap:
                raise RuntimeError("Calibration cross-fit participant sızıntısı.")
            calibrator = fit_calibrator(
                model, method, scores[training], y[training],
                result.loc[training].reset_index(drop=True), calibration_settings,
            )
            if method != "IDENTITY":
                fit_count += 1
            probabilities[validation] = apply_calibrator(calibrator, scores[validation], calibration_settings)
        result[PROBABILITY_COLUMNS[model]] = probabilities
    return result, fit_count, participant_overlap


def _candidate_results(
    frame: pd.DataFrame, candidates: list[dict[str, Any]], *, stride_samples: int,
    sampling_rate: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validated, actual_stride = validate_temporal_sequence(
        frame, expected_stride_samples=stride_samples
    )
    if actual_stride != stride_samples:
        raise ValueError("Temporal stride doğrulaması başarısız.")
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        states = _apply_temporal_candidate_to_validated(validated, candidate)
        recordings = recording_metrics(states, stride_seconds=stride_samples / sampling_rate)
        rows.append({**candidate, **temporal_metrics(recordings)})
    return rows, choose_temporal_candidate(rows, tolerance=1e-6)


def _instantaneous_recordings(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for recording, group in frame.groupby("recording_key", sort=True):
        alert = int(group.p_lr.ge(.5).any())
        hits = group.loc[group.p_lr.ge(.5), "start_seconds"]
        rows.append({
            "recording_key": recording, "participant_key": group.participant_key.iloc[0],
            "experiment": int(group.experiment.iloc[0]), "session": group.session.iloc[0],
            "condition": group.condition.iloc[0], "task": group.task.iloc[0],
            "y_true": int(group.y_true.iloc[0]), "recording_alert": alert,
            "first_alert_latency_seconds": None if hits.empty else float(hits.iloc[0] - group.start_seconds.iloc[0]),
            "alert_burden": float(group.p_lr.ge(.5).mean()), "alert_count": alert,
            "recovery_count": 0, "watch_duration_seconds": 0.0,
            "uncertain_window_rate": float(group[["p_lr", "p_svm", "p_rf"]].ge(.5).nunique(axis=1).gt(1).mean()),
            "disagreement_suppression_count": 0, "window_count": len(group),
        })
    return pd.DataFrame(rows)


def _baseline_summary(
    outer: pd.DataFrame, settings: dict[str, Any], stride: int, sampling_rate: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    instantaneous = temporal_metrics(_instantaneous_recordings(outer))
    simple = {
        "temporal_candidate_id": "BASELINE-SIMPLE-PERSISTENCE", "alpha": 1.0,
        "distraction_threshold": .5, "required_consecutive": 5,
        "uncertainty_policy": "NONE", "recovery_threshold": settings["recovery_threshold"],
        "required_recovery_windows": settings["required_recovery_windows"],
    }
    simple_states = apply_temporal_candidate(outer, simple, stride_samples=stride)
    persistence = temporal_metrics(recording_metrics(simple_states, stride_seconds=stride / sampling_rate))
    return instantaneous, persistence


def validate_temporal_plan(config: dict[str, Any], folds: list[int]) -> dict[str, Any]:
    settings = config["temporal_pilot"]
    if folds != list(settings["pilot_outer_folds"]):
        raise ValueError("Pilot yalnız sabit fold 0 ve 30 ile planlanabilir.")
    canonical = _canonical_metadata(settings); candidates = build_temporal_candidates(settings)
    plans = []
    for fold in folds:
        development, oof, outer, sources, participant, methods = _load_fold(config, fold, canonical)
        plans.append({
            "outer_fold": fold, "test_participant_key": participant,
            "inner_oof_rows": len(development), "outer_prediction_rows": len(outer),
            "inner_fold_count": int(np.unique(oof["inner_fold"]).size),
            "selected_calibration_methods": methods, "source_hashes": sources,
        })
    return {
        "status": "PLAN_VALID", "outer_folds": folds, "fold_plans": plans,
        "candidate_count_per_fold": len(candidates), "selection_row_count": len(candidates) * len(folds),
        "selected_configuration_count": len(folds), "outer_prediction_count": sum(x["outer_prediction_rows"] for x in plans),
        "base_model_fit_count": 0, "planned_calibration_cross_fit_count": 30,
        "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "outer_label_selection_use_count": 0, "temporal_config_sha256": temporal_config_sha256(settings),
        "run_signature": temporal_run_signature(settings),
    }


def _cleanup_markerless(root: Path) -> None:
    if (root / "complete.json").exists():
        return
    for name in FOLD_FILES:
        for path in (root / name, Path(str(root / name) + ".partial"), Path(str(root / name) + ".finalizing")):
            if path.is_file():
                path.unlink()


def verify_temporal_fold(config: dict[str, Any], fold: int) -> dict[str, Any] | None:
    settings = config["temporal_pilot"]; root = _fold_root(settings, fold); marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            _cleanup_markerless(root)
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("run_signature") != temporal_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal fold")
    if marker.get("source_hashes") != temporal_source_hashes(settings, fold):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal fold source hashes")
    for name in FOLD_FILES:
        path = root / name
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: temporal fold {name}")
    expected = {"selection": 72, "selected": 1, "predictions": marker["outer_prediction_count"]}
    actual = {
        "selection": csv_row_count(root / FOLD_FILES[0]),
        "selected": 1,
        "predictions": csv_row_count(root / FOLD_FILES[2]),
    }
    if actual != expected or marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal fold counts")
    return marker


def run_temporal_fold(config: dict[str, Any], fold: int, canonical: pd.DataFrame) -> dict[str, Any]:
    settings = config["temporal_pilot"]
    existing = verify_temporal_fold(config, fold)
    if existing:
        return {"status": "VERIFIED_EXISTS", "outer_fold": fold, "base_model_fit_count": 0,
                "calibrator_cross_fit_count": 0, "final_calibrator_fit_count": 0,
                "temporal_model_fit_count": 0, "meta_model_fit_count": 0}
    development, oof, outer, sources, participant, methods = _load_fold(config, fold, canonical)
    development, fits, overlap = _cross_fitted_probabilities(
        development, oof, methods, config["calibration_pilot"]
    )
    development = development.sort_values(["recording_key", "window_index"], kind="mergesort").reset_index(drop=True)
    outer = outer.sort_values(["recording_key", "window_index"], kind="mergesort").reset_index(drop=True)
    stride = infer_stride_samples(development)
    validate_temporal_sequence(development, expected_stride_samples=stride)
    validate_temporal_sequence(outer, expected_stride_samples=stride)
    candidates = build_temporal_candidates(settings)
    selection, selected = _candidate_results(
        development, candidates, stride_samples=stride, sampling_rate=float(settings["sampling_rate"])
    )
    selection = [{"outer_fold": fold, **row} for row in selection]
    states = apply_temporal_candidate(outer, selected, stride_samples=stride)
    recordings = recording_metrics(states, stride_seconds=stride / float(settings["sampling_rate"]))
    metrics = temporal_metrics(recordings)
    instant, persistence = _baseline_summary(outer, settings, stride, float(settings["sampling_rate"]))
    selected_config = {
        key: selected[key] for key in (
            "temporal_candidate_id", "alpha", "distraction_threshold", "required_consecutive",
            "uncertainty_policy", "recovery_threshold", "required_recovery_windows",
            "state_transition_schema_version",
        )
    }
    selected_config.update({
        "outer_fold": fold, "test_participant_key": participant,
        "selection_source": "cross_fitted_inner_oof_only", "outer_label_fields_included": False,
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
    recordings.insert(0, "outer_fold", fold); recordings.insert(1, "evaluation_variant", "selected_temporal")
    metrics_payload = {
        "outer_fold": fold, "test_participant_key": participant, "selected_metrics": metrics,
        "instantaneous_lr_baseline": instant, "simple_persistence_baseline": persistence,
        "recording_condition_counts": recordings.condition.value_counts().sort_index().to_dict(),
        "alert_count": int(recordings.alert_count.sum()), "recovery_count": int(recordings.recovery_count.sum()),
        "watch_duration_seconds": float(recordings.watch_duration_seconds.sum()),
        "uncertain_window_rate": float(states.confidence_state.eq("UNCERTAIN").mean()),
        "disagreement_suppression_count": int(states.disagreement_suppressed.sum()),
        "sequence_discontinuity_count": int(states.sequence_discontinuity.sum() - states.recording_key.nunique()),
        "participant_overlap_count": overlap, "calibration_cross_fit_count": fits,
        "base_model_fit_count": 0, "final_calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
    }
    root = _fold_root(settings, fold); root.mkdir(parents=True, exist_ok=True)
    atomic_csv(root / FOLD_FILES[0], selection, list(selection[0]))
    atomic_json(root / FOLD_FILES[1], selected_config)
    atomic_csv(root / FOLD_FILES[2], states.to_dict("records"), list(states.columns))
    atomic_csv(root / FOLD_FILES[3], recordings.to_dict("records"), list(recordings.columns))
    atomic_json(root / FOLD_FILES[4], metrics_payload)
    if sources != temporal_source_hashes(settings, fold):
        raise RuntimeError("Temporal pilot kaynakları çalışma sırasında değişti.")
    marker = {
        "completion_status": "COMPLETE", "outer_fold": fold, "test_participant_key": participant,
        "run_signature": temporal_run_signature(settings), "temporal_config_sha256": temporal_config_sha256(settings),
        "source_hashes": sources, "selected_temporal_candidate_id": selected["temporal_candidate_id"],
        "outer_prediction_count": len(states), "selection_row_count": len(selection),
        "calibrator_cross_fit_count": fits, "participant_overlap_count": overlap,
        "file_sha256": {name: file_sha256(root / name) for name in FOLD_FILES},
    }
    atomic_json(root / "complete.json", marker)
    verify_temporal_fold(config, fold)
    return {"status": "COMPLETED", "outer_fold": fold, "base_model_fit_count": 0,
            "calibrator_cross_fit_count": fits, "final_calibrator_fit_count": 0,
            "temporal_model_fit_count": 0, "meta_model_fit_count": 0}


def _atomic_figure(path: Path, predictions: pd.DataFrame) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    participants = sorted(predictions.participant_key.unique())
    figure, axes = plt.subplots(len(participants), 1, figsize=(12, 4 * len(participants)), squeeze=False)
    for axis, participant in zip(axes[:, 0], participants, strict=True):
        group = predictions.loc[predictions.participant_key.eq(participant)]
        for recording, rows in group.groupby("recording_key", sort=True):
            axis.plot(rows.start_seconds, rows.smoothed_probability, linewidth=.8, alpha=.7, label=recording)
        axis.set_title(f"{participant}: recording-local calibrated-LR EWMA")
        axis.set_ylabel("smoothed probability"); axis.set_xlabel("recording-local seconds")
    figure.tight_layout(); temporary = Path(str(path) + ".partial"); path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(temporary, format="png", dpi=150, metadata={"Software": "bbbd_eeg"})
        plt.close(figure)
        with temporary.open("ab") as stream:
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        plt.close(figure)
        if temporary.exists(): temporary.unlink()
        raise


def verify_temporal_complete(config: dict[str, Any]) -> dict[str, Any] | None:
    settings = config["temporal_pilot"]; marker_path = COMBINED_PATHS["complete"]
    if not marker_path.is_file():
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("run_signature") != temporal_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal combined")
    for name, path in COMBINED_PATHS.items():
        if name != "complete" and (not path.is_file() or marker["file_sha256"].get(name) != file_sha256(path)):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: temporal combined {name}")
    if marker.get("completion_status") != "COMPLETE" or marker.get("outer_prediction_count") != 2444:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: temporal combined counts")
    return marker


def _finalize(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["temporal_pilot"]
    existing = verify_temporal_complete(config)
    if existing:
        return {"status": "VERIFIED_COMPLETE", "recomputation_count": 0}
    roots = [_fold_root(settings, int(fold)) for fold in settings["pilot_outer_folds"]]
    selections = pd.concat([pd.read_csv(root / FOLD_FILES[0]) for root in roots], ignore_index=True)
    selected = pd.DataFrame([json.loads((root / FOLD_FILES[1]).read_text(encoding="utf-8")) for root in roots])
    predictions = pd.concat([pd.read_csv(root / FOLD_FILES[2]) for root in roots], ignore_index=True)
    recordings = pd.concat([pd.read_csv(root / FOLD_FILES[3]) for root in roots], ignore_index=True)
    metrics = [json.loads((root / FOLD_FILES[4]).read_text(encoding="utf-8")) for root in roots]
    if len(selections) != 144 or len(selected) != 2 or len(predictions) != 2444:
        raise RuntimeError("Temporal combined kapsam sayımları uyuşmuyor.")
    if predictions.window_id.nunique() != 2444 or predictions.participant_key.nunique() != 2:
        raise RuntimeError("Temporal combined prediction anahtarları geçersiz.")
    atomic_csv(COMBINED_PATHS["selection"], selections.to_dict("records"), list(selections.columns))
    atomic_csv(COMBINED_PATHS["selected"], selected.to_dict("records"), list(selected.columns))
    atomic_csv(COMBINED_PATHS["recordings"], recordings.to_dict("records"), list(recordings.columns))
    atomic_csv(COMBINED_PATHS["predictions"], predictions.to_dict("records"), list(predictions.columns))
    summary = {
        "completion_status": "COMPLETE", "engineering_scope": "two_outer_fold_temporal_pilot_not_final_performance",
        "recording_ground_truth_limitation": "condition_is_constant_within_each_recording_no_observed_attention_transition",
        "outer_folds": list(settings["pilot_outer_folds"]), "participants": selected.test_participant_key.tolist(),
        "candidate_count_per_fold": 72, "selection_row_count": 144, "outer_prediction_count": 2444,
        "selected_configs": selected.to_dict("records"), "fold_metrics": metrics,
        "base_model_fit_count": 0, "calibrator_cross_fit_count": int(sum(x["calibration_cross_fit_count"] for x in metrics)),
        "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "participant_overlap_count": int(sum(x["participant_overlap_count"] for x in metrics)),
        "temporal_config_sha256": temporal_config_sha256(settings), "run_signature": temporal_run_signature(settings),
    }
    atomic_json(COMBINED_PATHS["summary"], summary); _atomic_figure(COMBINED_PATHS["figure"], predictions)
    marker = {
        "completion_status": "COMPLETE", "run_signature": temporal_run_signature(settings),
        "temporal_config_sha256": temporal_config_sha256(settings), "outer_prediction_count": 2444,
        "selection_row_count": 144,
        "fold_marker_sha256": {f"fold_{fold:03d}": file_sha256(_fold_root(settings, int(fold)) / "complete.json") for fold in settings["pilot_outer_folds"]},
        "file_sha256": {name: file_sha256(path) for name, path in COMBINED_PATHS.items() if name != "complete"},
    }
    atomic_json(COMBINED_PATHS["complete"], marker); verify_temporal_complete(config)
    return {"status": "COMPLETED", "recomputation_count": 1}


def run_temporal_pilot(config: dict[str, Any], folds: list[int], *, confirmed: bool) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("--confirm-pilot gerekli.")
    plan = validate_temporal_plan(config, folds); settings = config["temporal_pilot"]
    before = {str(path): (file_sha256(path), path.stat().st_mtime_ns) for path in _source_paths(settings).values()}
    canonical = _canonical_metadata(settings)
    fold_results = [run_temporal_fold(config, fold, canonical) for fold in folds]
    final = _finalize(config)
    after = {str(path): (file_sha256(path), path.stat().st_mtime_ns) for path in _source_paths(settings).values()}
    if before != after:
        raise RuntimeError("Temporal pilot kaynak hash/mtime değerleri değişti.")
    return {
        "status": final["status"], "fold_results": fold_results,
        "recomputation_count": int(final["recomputation_count"]),
        "candidate_count_per_fold": 72, "selection_row_count": 144, "outer_prediction_count": 2444,
        "base_model_fit_count": 0,
        "calibrator_cross_fit_count": int(sum(row["calibrator_cross_fit_count"] for row in fold_results)),
        "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "source_hash_mtime_change_count": 0, "temporal_config_sha256": plan["temporal_config_sha256"],
        "run_signature": plan["run_signature"],
    }
