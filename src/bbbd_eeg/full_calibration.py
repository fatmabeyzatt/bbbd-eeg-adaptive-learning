"""Resumable 58-fold calibration using stored group-disjoint LOSO scores only."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bbbd_eeg.calibration import SCORE_TYPES, probability_metrics
from bbbd_eeg.calibration_pilot import (
    CALIBRATION_FOLD_FILES,
    METRIC_COLUMNS,
    PREDICTION_COLUMNS,
    SELECTED_COLUMNS,
    SELECTION_COLUMNS,
    _classification_metrics,
    _recording_metrics,
    calibration_config_sha256,
    calibration_run_signature,
    calibration_source_hashes,
    compute_calibration_fold,
    save_reliability_figure,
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
    source_hashes as loso_source_hashes,
    verify_full_loso_complete,
)


FULL_CALIBRATION_PROTOCOL = "group_disjoint_full_calibration_v1"
FULL_CALIBRATION_FOLD_COUNT = 58
FULL_CALIBRATION_CHECKPOINT_ROOT = Path("outputs/checkpoints/full_calibration")
EXPECTED_SELECTION_ROWS = 2_320
EXPECTED_SELECTED_ROWS = 174
EXPECTED_PREDICTION_ROWS = 243_456


def full_calibration_run_signature(settings: dict[str, Any]) -> str:
    """Bind full scope to the already committed calibration protocol."""
    payload = {
        "protocol_version": FULL_CALIBRATION_PROTOCOL,
        "outer_fold_count": FULL_CALIBRATION_FOLD_COUNT,
        "base_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "selection_columns": list(SELECTION_COLUMNS),
        "selected_columns": list(SELECTED_COLUMNS),
        "prediction_columns": list(PREDICTION_COLUMNS),
        "metric_columns": list(METRIC_COLUMNS),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def full_calibration_source_hashes(config: dict[str, Any]) -> dict[str, str]:
    settings = config["calibration_pilot"]
    full = config["full_loso"]
    paths = {
        "features": settings["source_features"],
        "outer_manifest": full["outer_manifest"],
        "inner_manifest": settings["inner_manifest"],
        "full_loso_predictions": settings["full_loso_predictions"],
        "full_loso_complete": settings["full_loso_complete"],
    }
    actual = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        "features": settings["source_features_sha256"],
        "outer_manifest": full["outer_manifest_sha256"],
        "inner_manifest": settings["inner_manifest_sha256"],
        "full_loso_predictions": settings["full_loso_predictions_sha256"],
        "full_loso_complete": settings["full_loso_complete_sha256"],
    }
    mismatched = [name for name in expected if actual[name] != expected[name]]
    if mismatched:
        raise ValueError("Full calibration kaynak SHA-256 uyuşmazlığı: " + ", ".join(mismatched))
    return actual


def discover_outer_folds(config: dict[str, Any]) -> list[tuple[int, str]]:
    manifest = pd.read_csv(config["full_loso"]["outer_manifest"])
    required = {"outer_fold", "test_participant_key"}
    if not required.issubset(manifest.columns):
        raise ValueError("Outer manifest gerekli fold/participant sütunlarını içermiyor.")
    rows = manifest.loc[:, ["outer_fold", "test_participant_key"]].copy()
    if rows.duplicated("outer_fold").any() or rows["test_participant_key"].duplicated().any():
        raise ValueError("Outer manifest fold veya test participant duplicate içeriyor.")
    rows = rows.sort_values("outer_fold", kind="mergesort")
    folds = rows["outer_fold"].astype(int).tolist()
    if folds != list(range(FULL_CALIBRATION_FOLD_COUNT)):
        raise ValueError("Outer manifest sıralı 0..57 fold kapsamını sağlamıyor.")
    return [
        (int(row.outer_fold), str(row.test_participant_key))
        for row in rows.itertuples(index=False)
    ]


def validate_source_fold_checkpoints(config: dict[str, Any]) -> dict[str, str]:
    """Verify all 58 source markers and every file hash before calibration."""
    settings = config["calibration_pilot"]
    full = config["full_loso"]
    nested = config["nested_benchmark"]
    complete = verify_full_loso_complete(full, nested)
    if complete is None:
        raise FileNotFoundError("Tam LOSO completion marker bulunamadı.")
    expected_signature = build_run_signature(full, nested)
    if expected_signature != settings["full_loso_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full LOSO/calibration")
    expected_sources = loso_source_hashes(full)
    marker_hashes: dict[str, str] = {}
    for fold, participant in discover_outer_folds(config):
        name = f"fold_{fold:03d}"
        root = Path(settings["full_loso_checkpoint_root"]) / name
        marker_path = root / "complete.json"
        if not marker_path.is_file():
            raise FileNotFoundError(f"Kaynak LOSO fold marker eksik: {name}")
        digest = file_sha256(marker_path)
        if complete.get("fold_marker_hashes", {}).get(name) != digest:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: LOSO marker hash {name}")
        marker = verify_checkpoint(
            root,
            expected_run_signature=expected_signature,
            expected_source_hashes=expected_sources,
        )
        if marker is None or marker.get("test_participant_key") != participant:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: LOSO participant {name}")
        marker_hashes[name] = digest
    return marker_hashes


def validate_full_calibration_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    sources = full_calibration_source_hashes(config)
    marker_hashes = validate_source_fold_checkpoints(config)
    source_predictions = pd.read_csv(
        settings["full_loso_predictions"], usecols=["outer_fold", "model_name", "window_id"]
    )
    keys = ["outer_fold", "model_name", "window_id"]
    if len(source_predictions) != EXPECTED_PREDICTION_ROWS:
        raise ValueError("Kaynak LOSO prediction satır sayısı beklenen kapsamda değil.")
    if source_predictions.duplicated(keys).any():
        raise ValueError("Kaynak LOSO prediction anahtarları duplicate içeriyor.")
    return {
        "status": "PLAN_VALID",
        "outer_fold_count": FULL_CALIBRATION_FOLD_COUNT,
        "model_count": len(MODEL_ORDER),
        "selection_result_row_count": EXPECTED_SELECTION_ROWS,
        "selected_method_row_count": EXPECTED_SELECTED_ROWS,
        "prediction_row_count": len(source_predictions),
        "base_model_fit_count": 0,
        "calibrator_fit_count": 0,
        "source_fold_marker_count": len(marker_hashes),
        "source_hashes": sources,
        "base_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "full_calibration_run_signature": full_calibration_run_signature(settings),
    }


def _fold_root(fold: int) -> Path:
    return FULL_CALIBRATION_CHECKPOINT_ROOT / f"fold_{fold:03d}"


def _source_prediction_count(config: dict[str, Any], fold: int) -> int:
    marker = json.loads(
        (Path(config["calibration_pilot"]["full_loso_checkpoint_root"])
         / f"fold_{fold:03d}" / "complete.json").read_text(encoding="utf-8")
    )
    return int(marker["counts"]["outer_prediction_rows"])


def _validate_prediction_keys(
    calibrated: pd.DataFrame, source: pd.DataFrame, *, context: str
) -> None:
    keys = ["outer_fold", "model_name", "window_id"]
    if calibrated.duplicated(keys).any():
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: duplicate prediction {context}")
    if source.duplicated(keys).any():
        raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: duplicate source prediction {context}")
    left = calibrated.loc[:, keys].sort_values(keys, kind="mergesort").reset_index(drop=True)
    right = source.loc[:, keys].sort_values(keys, kind="mergesort").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise CorruptCheckpointError(
            f"CORRUPT_CHECKPOINT: eksik/fazla prediction anahtarı {context}"
        ) from error


def verify_full_calibration_fold(
    config: dict[str, Any], fold: int
) -> dict[str, Any] | None:
    settings = config["calibration_pilot"]
    root = _fold_root(fold)
    marker_path = root / "complete.json"
    if not marker_path.is_file():
        if root.exists() and any(root.iterdir()):
            raise CorruptCheckpointError(
                f"CORRUPT_CHECKPOINT: marker olmayan full calibration fold: {fold}"
            )
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration marker COMPLETE değil")
    if marker.get("full_calibration_run_signature") != full_calibration_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full calibration fold")
    if marker.get("calibration_config_sha256") != calibration_config_sha256(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: calibration config")
    expected_sources = calibration_source_hashes(settings, fold)
    if marker.get("source_hashes") != expected_sources:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration kaynak hash'i")
    for name in CALIBRATION_FOLD_FILES:
        path = root / name
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full calibration dosyası {name}")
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
    expected = {
        "selection_result_rows": 40,
        "selected_calibrator_count": 3,
        "calibrated_outer_prediction_rows": _source_prediction_count(config, fold),
        "metric_rows": 3,
    }
    if actual != expected or marker.get("counts") != actual:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration fold sayımları")
    selection = pd.read_csv(root / CALIBRATION_FOLD_FILES[0])
    if set(selection["participant_overlap_count"].astype(int)) != {0}:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration participant sızıntısı")
    predictions = pd.read_csv(root / CALIBRATION_FOLD_FILES[2])
    probability = predictions["calibrated_probability"].to_numpy(float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: calibration probability aralığı")
    source = pd.read_csv(
        Path(settings["full_loso_checkpoint_root"])
        / f"fold_{fold:03d}" / "outer_predictions.csv"
    )
    _validate_prediction_keys(predictions, source, context=f"fold_{fold:03d}")
    return marker


def _full_fold_marker(
    config: dict[str, Any], payload: dict[str, Any], root: Path
) -> dict[str, Any]:
    settings = config["calibration_pilot"]
    selected_non_identity = sum(
        row["method_id"] != "IDENTITY" for row in payload["selected_rows"]
    )
    counts = {
        "selection_result_rows": len(payload["selection_rows"]),
        "selected_calibrator_count": len(payload["selected_rows"]),
        "calibrated_outer_prediction_rows": len(payload["prediction_rows"]),
        "metric_rows": len(payload["metric_rows"]),
    }
    return {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_CALIBRATION_PROTOCOL,
        "outer_fold": int(payload["outer_fold"]),
        "test_participant_key": payload["test_participant_key"],
        "base_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "full_calibration_run_signature": full_calibration_run_signature(settings),
        "source_hashes": payload["source_hashes"],
        "file_sha256": {name: file_sha256(root / name) for name in CALIBRATION_FOLD_FILES},
        "counts": counts,
        "base_model_fit_count": 0,
        "cross_fit_calibrator_fit_count": 30,
        "selected_non_identity_count": int(selected_non_identity),
        "calibrator_fit_count": int(payload["calibrator_fit_count"]),
        "convergence_warning_count": int(payload["convergence_warning_count"]),
        "participant_overlap_count": 0,
    }


def verify_pilot_semantics(fold: int) -> dict[str, bool]:
    if fold not in (0, 30):
        return {}
    full = _fold_root(fold)
    pilot = Path("outputs/checkpoints/calibration_pilot") / f"fold_{fold:03d}"
    result = {
        name: file_sha256(full / name) == file_sha256(pilot / name)
        for name in CALIBRATION_FOLD_FILES
    }
    if not all(result.values()):
        raise RuntimeError(f"Full/pilot calibration semantik uyuşmazlığı: fold {fold}")
    return result


def run_full_calibration_fold(config: dict[str, Any], fold: int) -> dict[str, Any]:
    existing = verify_full_calibration_fold(config, fold)
    if existing is not None:
        return {
            "status": "VERIFIED_EXISTS",
            "outer_fold": fold,
            "test_participant_key": existing["test_participant_key"],
            "base_model_fit_count": 0,
            "calibrator_fit_count": 0,
            "convergence_warning_count": 0,
            "marker": existing,
        }
    payload = compute_calibration_fold(config, fold)
    root = _fold_root(fold)
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(root / CALIBRATION_FOLD_FILES[0], payload["selection_rows"], list(SELECTION_COLUMNS))
    atomic_json(root / CALIBRATION_FOLD_FILES[1], {
        "outer_fold": fold,
        "test_participant_key": payload["test_participant_key"],
        "selected_calibrators": payload["selected_rows"],
    })
    atomic_csv(root / CALIBRATION_FOLD_FILES[2], payload["prediction_rows"], list(PREDICTION_COLUMNS))
    atomic_json(root / CALIBRATION_FOLD_FILES[3], {
        "outer_fold": fold,
        "test_participant_key": payload["test_participant_key"],
        "models": payload["metric_rows"],
    })
    marker = _full_fold_marker(config, payload, root)
    atomic_json(root / "complete.json", marker)  # marker-last
    verified = verify_full_calibration_fold(config, fold)
    assert verified is not None
    pilot_semantics = verify_pilot_semantics(fold)
    return {
        "status": "COMPLETED",
        "outer_fold": fold,
        "test_participant_key": payload["test_participant_key"],
        "base_model_fit_count": 0,
        "calibrator_fit_count": int(payload["calibrator_fit_count"]),
        "convergence_warning_count": int(payload["convergence_warning_count"]),
        "pilot_semantics": pilot_semantics,
        "marker": marker,
    }


def _combined_paths() -> dict[str, Path]:
    return {
        "selection": Path("outputs/metrics/full_calibration_selection_results.csv"),
        "selected": Path("outputs/metrics/full_calibration_selected_methods.csv"),
        "metrics": Path("outputs/metrics/full_calibration_metrics.csv"),
        "summary": Path("outputs/metrics/full_calibration_summary.json"),
        "predictions": Path("outputs/predictions/full_calibration_predictions.csv"),
        "figure": Path("outputs/figures/full_calibration_reliability.png"),
        "complete": Path("outputs/checkpoints/full_calibration_complete.json"),
    }


def _sort_with_model_order(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    result["_model_order"] = result["model_name"].map(
        {name: index for index, name in enumerate(MODEL_ORDER)}
    )
    if result["_model_order"].isna().any():
        raise ValueError("Bilinmeyen calibration model adı.")
    sort_columns = ["_model_order" if item == "model_name" else item for item in columns]
    result = result.sort_values(sort_columns, kind="mergesort").drop(columns="_model_order")
    return result.reset_index(drop=True)


def _method_frequencies(selected: pd.DataFrame, model: str) -> dict[str, int]:
    counts = selected.loc[selected["model_name"] == model, "method_id"].value_counts()
    return {str(name): int(count) for name, count in counts.sort_index().items()}


def _mean_metrics(frame: pd.DataFrame, columns: list[str]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        result[column] = None if values.notna().sum() == 0 else float(values.mean())
    return result


def _build_model_summary(
    model: str,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    selected: pd.DataFrame,
    settings: dict[str, Any],
) -> dict[str, Any]:
    participant = metrics.loc[metrics["model_name"] == model].copy()
    rows = predictions.loc[predictions["model_name"] == model].copy()
    y_true = rows["y_true"].to_numpy(np.int8)
    raw = rows["raw_score"].to_numpy(float)
    calibrated = rows["calibrated_probability"].to_numpy(float)
    epsilon = float(settings["metric_clipping_epsilon"])
    bins = int(settings["ece_bins"])
    raw_class = _classification_metrics(
        y_true, raw, 0.0 if SCORE_TYPES[model] == "decision_function" else 0.5
    )
    calibrated_pooled = probability_metrics(
        y_true, calibrated, epsilon=epsilon, ece_bins=bins
    )
    raw_proper = None
    if SCORE_TYPES[model] == "probability":
        raw_proper = probability_metrics(y_true, raw, epsilon=epsilon, ece_bins=bins)
    experiments: dict[str, Any] = {}
    for experiment, group in participant.groupby(
        participant["test_participant_key"].str.extract(r"^exp(\d+)_", expand=False),
        sort=True,
    ):
        experiments[str(experiment)] = {
            "participant_count": int(len(group)),
            "raw": _mean_metrics(group, [
                "raw_brier", "raw_log_loss", "raw_ece", "raw_roc_auc",
                "raw_window_balanced_accuracy", "raw_recording_balanced_accuracy",
            ]),
            "calibrated": _mean_metrics(group, [
                "calibrated_brier", "calibrated_log_loss", "calibrated_ece",
                "calibrated_roc_auc", "calibrated_window_balanced_accuracy",
                "calibrated_macro_f1", "calibrated_mcc",
                "calibrated_recording_balanced_accuracy",
            ]),
        }
    metric_columns = [
        "raw_brier", "raw_log_loss", "raw_ece", "raw_roc_auc",
        "raw_window_balanced_accuracy", "raw_recording_balanced_accuracy",
        "calibrated_brier", "calibrated_log_loss", "calibrated_ece",
        "calibrated_roc_auc", "calibrated_window_balanced_accuracy",
        "calibrated_macro_f1", "calibrated_mcc", "calibrated_recording_brier",
        "calibrated_recording_log_loss", "calibrated_recording_ece",
        "calibrated_recording_balanced_accuracy", "calibrated_recording_roc_auc",
        "delta_brier", "delta_log_loss", "delta_ece", "delta_roc_auc",
        "delta_window_balanced_accuracy",
    ]
    return {
        "participant_count": int(len(participant)),
        "participant_macro": _mean_metrics(participant, metric_columns),
        "pooled_window": {
            "raw_score_type": SCORE_TYPES[model],
            "raw_proper_scores": None if raw_proper is None else {
                key: raw_proper[key] for key in ("brier", "log_loss", "ece")
            },
            "raw_discrimination": raw_class,
            "calibrated": calibrated_pooled,
        },
        "experiments": experiments,
        "method_frequencies": _method_frequencies(selected, model),
        "interpretation": {
            "calibration_effect_fields": ["brier", "log_loss", "ece"],
            "discrimination_effect_fields": ["roc_auc", "balanced_accuracy"],
            "svm_raw_proper_score_comparison": model != "linear_svm",
        },
    }


def verify_full_calibration_complete(config: dict[str, Any]) -> dict[str, Any] | None:
    paths = _combined_paths()
    marker_path = paths["complete"]
    if not marker_path.is_file():
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    settings = config["calibration_pilot"]
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: full calibration completion status")
    if marker.get("full_calibration_run_signature") != full_calibration_run_signature(settings):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full calibration combined")
    if marker.get("source_hashes") != full_calibration_source_hashes(config):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: combined source hashes")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("combined_file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: full calibration combined {name}")
    expected_rows = {
        "selection": EXPECTED_SELECTION_ROWS,
        "selected": EXPECTED_SELECTED_ROWS,
        "metrics": EXPECTED_SELECTED_ROWS,
        "predictions": EXPECTED_PREDICTION_ROWS,
    }
    for name, count in expected_rows.items():
        if csv_row_count(paths[name]) != count:
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: combined row count {name}")
    probability = pd.read_csv(
        paths["predictions"], usecols=["calibrated_probability"]
    )["calibrated_probability"].to_numpy(float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: combined probability")
    return marker


def finalize_full_calibration(config: dict[str, Any]) -> dict[str, Any]:
    existing = verify_full_calibration_complete(config)
    if existing is not None:
        return {"status": "VERIFIED_COMPLETE", "marker": existing}
    paths = _combined_paths()
    if any(path.exists() for name, path in paths.items() if name != "complete"):
        raise CorruptCheckpointError(
            "CORRUPT_CHECKPOINT: marker olmayan birleştirilmiş full calibration çıktısı"
        )
    settings = config["calibration_pilot"]
    markers = []
    for fold in range(FULL_CALIBRATION_FOLD_COUNT):
        marker = verify_full_calibration_fold(config, fold)
        if marker is None:
            raise RuntimeError(f"Full calibration finalize öncesi eksik fold: {fold}")
        markers.append(marker)
    roots = [_fold_root(fold) for fold in range(FULL_CALIBRATION_FOLD_COUNT)]
    selection = pd.concat(
        [pd.read_csv(root / CALIBRATION_FOLD_FILES[0]) for root in roots], ignore_index=True
    )
    predictions = pd.concat(
        [pd.read_csv(root / CALIBRATION_FOLD_FILES[2]) for root in roots], ignore_index=True
    )
    selected_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for root in roots:
        selected_payload = json.loads(
            (root / CALIBRATION_FOLD_FILES[1]).read_text(encoding="utf-8")
        )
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
    selection = _sort_with_model_order(
        selection, ["outer_fold", "model_name", "method_id", "calibration_validation_fold"]
    )
    selected = _sort_with_model_order(selected, ["outer_fold", "model_name"])
    metrics = _sort_with_model_order(metrics, ["outer_fold", "model_name"])
    predictions = _sort_with_model_order(
        predictions, ["outer_fold", "model_name", "window_id"]
    )
    if (
        len(selection) != EXPECTED_SELECTION_ROWS
        or len(selected) != EXPECTED_SELECTED_ROWS
        or len(metrics) != EXPECTED_SELECTED_ROWS
        or len(predictions) != EXPECTED_PREDICTION_ROWS
    ):
        raise RuntimeError("Birleştirilmiş full calibration kapsam sayımları uyuşmuyor.")
    if set(selection["participant_overlap_count"].astype(int)) != {0}:
        raise RuntimeError("Full calibration participant sızıntısı bulundu.")
    source = pd.read_csv(settings["full_loso_predictions"])
    _validate_prediction_keys(predictions, source, context="combined")
    probability = predictions["calibrated_probability"].to_numpy(float)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise RuntimeError("Full calibration NaN/Inf veya probability range ihlali.")
    pilot_semantics = {
        f"fold_{fold:03d}": verify_pilot_semantics(fold) for fold in (0, 30)
    }
    atomic_csv(paths["selection"], selection.to_dict("records"), list(SELECTION_COLUMNS))
    atomic_csv(paths["selected"], selected.to_dict("records"), list(SELECTED_COLUMNS))
    atomic_csv(paths["metrics"], metrics.to_dict("records"), list(METRIC_COLUMNS))
    atomic_csv(paths["predictions"], predictions.to_dict("records"), list(PREDICTION_COLUMNS))
    save_reliability_figure(
        predictions,
        paths["figure"],
        int(settings["ece_bins"]),
        title="58-fold group-disjoint probability calibration",
    )
    non_identity = int((selected["method_id"] != "IDENTITY").sum())
    total_fits = int(sum(marker["calibrator_fit_count"] for marker in markers))
    expected_fits = FULL_CALIBRATION_FOLD_COUNT * 30 + non_identity
    if total_fits != expected_fits:
        raise RuntimeError("Calibrator fit sayısı protokol formülüyle uyuşmuyor.")
    summary = {
        "completion_status": "COMPLETE",
        "interpretation": "individual_model_full_loso_calibration_not_ensemble_performance",
        "outer_fold_count": FULL_CALIBRATION_FOLD_COUNT,
        "participant_count": int(predictions["participant_key"].nunique()),
        "selection_result_row_count": len(selection),
        "selected_method_row_count": len(selected),
        "prediction_row_count": len(predictions),
        "unique_prediction_key_count": int(
            predictions[["outer_fold", "model_name", "window_id"]].drop_duplicates().shape[0]
        ),
        "duplicate_prediction_count": 0,
        "nan_inf_probability_count": 0,
        "probability_range_violation_count": 0,
        "participant_overlap_count": 0,
        "base_model_fit_count": 0,
        "cross_fit_calibrator_fit_count": FULL_CALIBRATION_FOLD_COUNT * 30,
        "selected_non_identity_count": non_identity,
        "calibrator_fit_count": total_fits,
        "calibrator_fit_formula": "58*30 + selected_non_identity_count",
        "convergence_warning_count": int(sum(
            marker["convergence_warning_count"] for marker in markers
        )),
        "ece_bins": int(settings["ece_bins"]),
        "metric_clipping_epsilon": float(settings["metric_clipping_epsilon"]),
        "base_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "full_calibration_run_signature": full_calibration_run_signature(settings),
        "source_hashes": full_calibration_source_hashes(config),
        "pilot_semantic_equality": pilot_semantics,
        "models": {
            model: _build_model_summary(model, metrics, predictions, selected, settings)
            for model in MODEL_ORDER
        },
        "fold_marker_sha256": {
            f"fold_{fold:03d}": file_sha256(_fold_root(fold) / "complete.json")
            for fold in range(FULL_CALIBRATION_FOLD_COUNT)
        },
        "combined_file_sha256": {
            name: file_sha256(path)
            for name, path in paths.items()
            if name not in {"summary", "complete"}
        },
    }
    atomic_json(paths["summary"], summary)
    complete = {
        "completion_status": "COMPLETE",
        "protocol_version": FULL_CALIBRATION_PROTOCOL,
        "validated_fold_count": FULL_CALIBRATION_FOLD_COUNT,
        "base_model_fit_count": 0,
        "calibrator_fit_count": total_fits,
        "convergence_warning_count": summary["convergence_warning_count"],
        "counts": {
            "selection": len(selection),
            "selected": len(selected),
            "metrics": len(metrics),
            "predictions": len(predictions),
        },
        "base_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "full_calibration_run_signature": full_calibration_run_signature(settings),
        "source_hashes": full_calibration_source_hashes(config),
        "fold_marker_sha256": summary["fold_marker_sha256"],
        "combined_file_sha256": {
            name: file_sha256(path)
            for name, path in paths.items()
            if name != "complete"
        },
        "pilot_semantic_equality": pilot_semantics,
    }
    atomic_json(paths["complete"], complete)  # combined marker-last
    verified = verify_full_calibration_complete(config)
    assert verified is not None
    return {"status": "COMPLETED", "marker": complete, "summary": summary}


def run_full_calibration(
    config: dict[str, Any], *, confirmed: bool, report_progress: bool = True
) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Tam kalibrasyon için --confirm-full-run gereklidir.")
    plan = validate_full_calibration_plan(config)
    before = full_calibration_source_hashes(config)
    before_markers = validate_source_fold_checkpoints(config)
    started = time.perf_counter()
    fold_results: list[dict[str, Any]] = []
    for index, (fold, _) in enumerate(discover_outer_folds(config), start=1):
        result = run_full_calibration_fold(config, fold)
        fold_results.append(result)
        if report_progress:
            elapsed = time.perf_counter() - started
            eta = (elapsed / index) * (FULL_CALIBRATION_FOLD_COUNT - index)
            print(
                f"PROGRESS {index}/58 fold={fold:03d} status={result['status']} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s base_fit=0 "
                f"calibrator_fit={sum(r['calibrator_fit_count'] for r in fold_results)} "
                f"warnings={sum(r['convergence_warning_count'] for r in fold_results)}",
                file=sys.stderr,
                flush=True,
            )
    finalization = finalize_full_calibration(config)
    after = full_calibration_source_hashes(config)
    after_markers = validate_source_fold_checkpoints(config)
    if before != after or before_markers != after_markers:
        raise RuntimeError("Tam kalibrasyon kaynak LOSO dosyalarını değiştirdi.")
    return {
        "status": "FULL_CALIBRATION_COMPLETE",
        "plan": plan,
        "fold_status_counts": {
            status: sum(row["status"] == status for row in fold_results)
            for status in ("COMPLETED", "VERIFIED_EXISTS")
        },
        "finalization": finalization["status"],
        "base_model_fit_count": 0,
        "calibrator_fit_count": int(sum(
            row["calibrator_fit_count"] for row in fold_results
        )),
        "convergence_warning_count": int(sum(
            row["convergence_warning_count"] for row in fold_results
        )),
        "source_hashes_unchanged": True,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
