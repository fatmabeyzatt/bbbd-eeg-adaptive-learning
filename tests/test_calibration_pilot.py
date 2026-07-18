"""Synthetic checkpoint and cross-fitting tests for the calibration pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.calibration_pilot import (
    CALIBRATION_FOLD_FILES,
    _cross_fitted_method_selection,
    calibration_config_sha256,
    calibration_run_signature,
    run_calibration_fold,
    verify_calibration_checkpoint,
)
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, atomic_json, file_sha256


def _synthetic_oof() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rows, labels, scores, folds = [], [], [], []
    for participant in range(10):
        for condition, label in (("attentive", 0), ("distracted_dual_task", 1)):
            for repeat in range(2):
                rows.append({
                    "participant_key": f"p{participant}",
                    "condition": condition,
                })
                labels.append(label)
                scores.append(0.2 + 0.6 * label + repeat * 0.01)
                folds.append(participant % 5)
    return (
        pd.DataFrame(rows),
        np.asarray(labels, dtype=np.int8),
        np.asarray(scores, dtype=float),
        np.asarray(folds, dtype=np.int8),
    )


def test_cross_fitting_has_disjoint_participants_and_correct_fold_membership() -> None:
    metadata, labels, scores, folds = _synthetic_oof()
    rows, selected, _, _, warnings = _cross_fitted_method_selection(
        "logistic_regression", scores, labels, metadata, folds,
        load_config()["calibration_pilot"], 0,
    )
    assert len(rows) == 15
    assert {row["calibration_validation_fold"] for row in rows} == set(range(5))
    assert {row["participant_overlap_count"] for row in rows} == {0}
    assert all(row["calibration_validation_participant_count"] == 2 for row in rows)
    assert selected["method_id"] in {"IDENTITY", "SIGMOID", "ISOTONIC"}
    assert warnings == 0


def test_outer_test_participant_is_not_in_calibration_fit_metadata() -> None:
    metadata, labels, scores, folds = _synthetic_oof()
    metadata["participant_key"] = "train_" + metadata["participant_key"]
    assert "outer_test" not in set(metadata["participant_key"])
    rows, _, calibrator, _, _ = _cross_fitted_method_selection(
        "linear_svm", scores - 0.5, labels, metadata, folds,
        load_config()["calibration_pilot"], 0,
    )
    assert len(rows) == 10
    assert calibrator.parameters["training_participant_count"] == 10


def test_calibration_run_signature_is_deterministic_and_config_bound() -> None:
    settings = load_config()["calibration_pilot"]
    assert calibration_run_signature(settings) == calibration_run_signature(settings)
    changed = dict(settings)
    changed["selection_tolerance"] = 1.0e-5
    assert calibration_config_sha256(changed) != calibration_config_sha256(settings)
    assert calibration_run_signature(changed) != calibration_run_signature(settings)


def _write_verified_checkpoint(
    root: Path, settings: dict, source_hashes: dict[str, str]
) -> None:
    root.mkdir(parents=True)
    (root / CALIBRATION_FOLD_FILES[0]).write_text("x\n", encoding="utf-8")
    (root / CALIBRATION_FOLD_FILES[1]).write_text(json.dumps({
        "selected_calibrators": [{}, {}, {}],
    }), encoding="utf-8")
    (root / CALIBRATION_FOLD_FILES[2]).write_text("x\n", encoding="utf-8")
    (root / CALIBRATION_FOLD_FILES[3]).write_text(json.dumps({
        "models": [{}, {}, {}],
    }), encoding="utf-8")
    counts = {
        "selection_result_rows": 40, "selected_calibrator_count": 3,
        "calibrated_outer_prediction_rows": 3_672, "metric_rows": 3,
    }
    atomic_json(root / "complete.json", {
        "completion_status": "COMPLETE",
        "protocol_version": settings["protocol_version"],
        "outer_fold": 0, "test_participant_key": "exp2_sub-01",
        "full_loso_run_signature": settings["full_loso_run_signature"],
        "calibration_run_signature": calibration_run_signature(settings),
        "calibration_config_sha256": calibration_config_sha256(settings),
        "source_hashes": source_hashes,
        "file_sha256": {
            name: file_sha256(root / name) for name in CALIBRATION_FOLD_FILES
        },
        "counts": counts, "base_model_fit_count": 0,
    })


def test_valid_checkpoint_returns_verified_exists_without_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    config["calibration_pilot"]["checkpoint_root"] = str(tmp_path)
    source_hashes = {"features": "stable"}
    root = tmp_path / "fold_000"
    _write_verified_checkpoint(root, config["calibration_pilot"], source_hashes)
    monkeypatch.setattr(
        "bbbd_eeg.calibration_pilot.calibration_source_hashes",
        lambda settings, fold: source_hashes,
    )
    monkeypatch.setattr(
        "bbbd_eeg.calibration_pilot.csv_row_count",
        lambda path: 40 if "selection" in str(path) else 3_672,
    )
    result = run_calibration_fold(config, 0)
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["base_model_fit_count"] == 0
    assert result["calibrator_fit_count"] == 0


def test_corrupt_checkpoint_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    config["calibration_pilot"]["checkpoint_root"] = str(tmp_path)
    source_hashes = {"features": "stable"}
    root = tmp_path / "fold_000"
    _write_verified_checkpoint(root, config["calibration_pilot"], source_hashes)
    (root / CALIBRATION_FOLD_FILES[2]).write_text("corrupt\n", encoding="utf-8")
    monkeypatch.setattr(
        "bbbd_eeg.calibration_pilot.calibration_source_hashes",
        lambda settings, fold: source_hashes,
    )
    with pytest.raises(CorruptCheckpointError, match="calibration dosyası"):
        verify_calibration_checkpoint(config, 0)


def test_source_hash_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    config["calibration_pilot"]["checkpoint_root"] = str(tmp_path)
    root = tmp_path / "fold_000"
    _write_verified_checkpoint(root, config["calibration_pilot"], {"features": "before"})
    monkeypatch.setattr(
        "bbbd_eeg.calibration_pilot.calibration_source_hashes",
        lambda settings, fold: {"features": "after"},
    )
    with pytest.raises(CorruptCheckpointError, match="kaynak hash"):
        verify_calibration_checkpoint(config, 0)


def test_markerless_partial_directory_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    config["calibration_pilot"]["checkpoint_root"] = str(tmp_path)
    root = tmp_path / "fold_000"
    root.mkdir(parents=True)
    (root / "partial.txt").write_text("partial", encoding="utf-8")
    with pytest.raises(CorruptCheckpointError, match="marker olmayan"):
        verify_calibration_checkpoint(config, 0)


def test_base_model_fit_function_is_never_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata, labels, scores, folds = _synthetic_oof()
    monkeypatch.setattr(
        "bbbd_eeg.modeling.fit_pipeline",
        lambda *args, **kwargs: pytest.fail("Base model fit çağrılmamalı"),
    )
    rows, _, _, calibrator_fits, _ = _cross_fitted_method_selection(
        "random_forest", scores, labels, metadata, folds,
        load_config()["calibration_pilot"], 0,
    )
    assert len(rows) == 15
    assert calibrator_fits > 0


def test_fold_complete_marker_is_written_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import bbbd_eeg.calibration_pilot as module

    config = load_config()
    config["calibration_pilot"]["checkpoint_root"] = str(tmp_path)
    metadata, labels, probability, folds = _synthetic_oof()
    metadata = metadata.assign(
        window_id=[f"train-{index}" for index in range(len(metadata))],
        recording_key=[
            f"train-{participant}-{condition}"
            for participant, condition in zip(
                metadata["participant_key"], metadata["condition"], strict=True
            )
        ],
        experiment=2,
    )
    oof = {
        "y_true": labels, "inner_fold": folds,
        "logistic_regression_score": probability,
        "linear_svm_score": probability - 0.5,
        "random_forest_score": probability,
    }
    outer_rows = []
    for model, score_type in (
        ("logistic_regression", "probability"),
        ("linear_svm", "decision_function"),
        ("random_forest", "probability"),
    ):
        for index, label in enumerate((0, 0, 1, 1)):
            score = (-0.5 + label) if model == "linear_svm" else (0.2 + 0.6 * label)
            outer_rows.append({
                "outer_fold": 0, "participant_key": "outer_test", "experiment": 2,
                "recording_key": f"outer-{label}", "window_id": f"{model}-{index}",
                "y_true": label, "model_name": model,
                "selected_candidate_id": {"logistic_regression": "LR01",
                                          "linear_svm": "SVM01",
                                          "random_forest": "RF02"}[model],
                "y_pred": label, "score": score, "score_type": score_type,
            })
    stable_hashes = {"source": "unchanged"}
    monkeypatch.setattr(module, "verify_calibration_checkpoint", lambda *args: None)
    monkeypatch.setattr(
        module, "_load_verified_fold",
        lambda *args: (
            metadata, oof, pd.DataFrame(outer_rows), stable_hashes, "outer_test"
        ),
    )
    monkeypatch.setattr(
        module, "calibration_source_hashes", lambda *args: stable_hashes
    )
    writes: list[str] = []
    original_csv, original_json = module.atomic_csv, module.atomic_json

    def recording_csv(path, rows, columns):
        writes.append(Path(path).name)
        original_csv(path, rows, columns)

    def recording_json(path, payload):
        writes.append(Path(path).name)
        original_json(path, payload)

    monkeypatch.setattr(module, "atomic_csv", recording_csv)
    monkeypatch.setattr(module, "atomic_json", recording_json)
    result = module.run_calibration_fold(config, 0)
    assert writes[-1] == "complete.json"
    assert result["base_model_fit_count"] == 0
    assert result["marker"]["source_hashes"] == stable_hashes
