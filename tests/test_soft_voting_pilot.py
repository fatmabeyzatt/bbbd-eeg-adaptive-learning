from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bbbd_eeg.soft_voting_pilot as module
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError


def _config() -> dict:
    return deepcopy(load_config("configs/default.yaml"))


def test_soft_voting_signature_is_deterministic_and_config_bound() -> None:
    settings = _config()["soft_voting_pilot"]
    first = module.soft_voting_run_signature(settings)
    assert first == module.soft_voting_run_signature(settings)
    changed = deepcopy(settings)
    changed["selection_tolerance"] = 2.0e-6
    assert first != module.soft_voting_run_signature(changed)


def test_cross_fitting_excludes_validation_participants_and_has_no_final_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    participants = [f"p{i}" for i in range(10) for _ in range(4)]
    inner = np.repeat(np.arange(5), 8).astype(np.int8)
    labels = np.tile([0, 0, 1, 1], 10).astype(np.int8)
    development = pd.DataFrame({
        "source_row_index": np.arange(40), "participant_key": participants,
        "experiment": 2, "recording_key": [f"r{i}" for i in range(40)],
        "window_id": [f"w{i}" for i in range(40)], "y_true": labels,
        "condition": np.where(labels == 0, "attentive", "distracted_dual_task"),
    })
    oof = {
        "y_true": labels, "inner_fold": inner,
        "logistic_regression_score": np.linspace(0.1, 0.9, 40),
        "linear_svm_score": np.linspace(-1.0, 1.0, 40),
        "random_forest_score": np.linspace(0.2, 0.8, 40),
    }
    monkeypatch.setattr(module, "_verify_source_checkpoints", lambda *_: (
        {"test_participant_key": "held-out"}, {"test_participant_key": "held-out"}
    ))
    monkeypatch.setattr(module, "_load_inner_oof", lambda *_: (development, oof, {}))
    monkeypatch.setattr(module, "_selected_methods", lambda *_: {
        "logistic_regression": "SIGMOID", "linear_svm": "SIGMOID",
        "random_forest": "SIGMOID",
    })
    calls = []
    original = module.fit_calibrator

    def recording_fit(model, method, scores, y_true, metadata, settings):
        calls.append((model, method, set(metadata["participant_key"])))
        return original(model, method, scores, y_true, metadata, settings)

    monkeypatch.setattr(module, "fit_calibrator", recording_fit)
    aligned, fit_count, warnings, overlap, methods, participant = (
        module._cross_fitted_calibrated_oof(_config(), 0)
    )
    assert fit_count == 15
    assert len(calls) == 15
    assert all(len(participants) == 8 for _, _, participants in calls)
    assert overlap == 0 and warnings == 0 and participant == "held-out"
    assert methods["linear_svm"] == "SIGMOID"
    assert len(aligned) == 40
    assert np.isfinite(aligned[["p_lr", "p_svm", "p_rf"]]).all().all()


def test_module_has_no_base_model_fit_path() -> None:
    source = inspect.getsource(module)
    assert "fit_pipeline" not in source
    assert "train_model" not in source
    assert "source_features" not in source


def test_valid_checkpoint_returns_verified_exists_without_cross_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "verify_soft_voting_fold", lambda *_: {
        "test_participant_key": "exp2_sub-01"
    })
    monkeypatch.setattr(
        module, "_cross_fitted_calibrated_oof",
        lambda *_: pytest.fail("valid checkpoint must not fit calibrators"),
    )
    result = module.run_soft_voting_fold(_config(), 0)
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["base_model_fit_count"] == 0
    assert result["calibration_cross_fit_count"] == 0
    assert result["ensemble_fit_count"] == 0


def test_fold_complete_marker_is_written_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config["soft_voting_pilot"]["checkpoint_root"] = str(tmp_path)
    calls: list[str] = []
    original_json = module.atomic_json
    original_csv = module.atomic_csv

    def recording_json(path, payload):
        calls.append(Path(path).name)
        original_json(path, payload)

    def recording_csv(path, rows, columns):
        calls.append(Path(path).name)
        original_csv(path, rows, columns)

    inner = pd.DataFrame({
        "source_row_index": range(4), "participant_key": ["p0", "p0", "p1", "p1"],
        "experiment": 2, "recording_key": ["r0", "r1", "r2", "r3"],
        "window_id": ["i0", "i1", "i2", "i3"], "y_true": [0, 1, 0, 1],
        "condition": ["attentive", "distracted_dual_task"] * 2,
        "inner_fold": [0, 0, 1, 1],
        "p_lr": [0.2, 0.8, 0.3, 0.7],
        "p_svm": [0.3, 0.7, 0.4, 0.6],
        "p_rf": [0.4, 0.6, 0.4, 0.6],
    })
    outer = inner.drop(columns=["source_row_index", "condition", "inner_fold"]).copy()
    outer["outer_fold"] = 0
    verification = iter([None, {"completion_status": "COMPLETE"}])
    monkeypatch.setattr(module, "verify_soft_voting_fold", lambda *_: next(verification))
    monkeypatch.setattr(module, "soft_voting_source_hashes", lambda *_: {"source": "same"})
    monkeypatch.setattr(module, "_cross_fitted_calibrated_oof", lambda *_: (
        inner, 15, 0, 0,
        {"logistic_regression": "SIGMOID", "linear_svm": "SIGMOID", "random_forest": "SIGMOID"},
        "held-out",
    ))
    outer["participant_key"] = "held-out"
    monkeypatch.setattr(module, "_aligned_outer", lambda *_: outer)
    monkeypatch.setattr(module, "atomic_json", recording_json)
    monkeypatch.setattr(module, "atomic_csv", recording_csv)
    result = module.run_soft_voting_fold(config, 0)
    assert result["status"] == "COMPLETED"
    assert calls[-1] == "complete.json"
    selected_text = (tmp_path / "fold_000" / "selected_weights.json").read_text(
        encoding="utf-8"
    )
    assert "y_true" not in selected_text and "outer_metrics" not in selected_text


def test_corrupt_checkpoint_is_not_silently_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config["soft_voting_pilot"]["checkpoint_root"] = str(tmp_path)
    root = tmp_path / "fold_000"
    root.mkdir()
    (root / "complete.json").write_text(
        json.dumps({"completion_status": "INCOMPLETE"}), encoding="utf-8"
    )
    monkeypatch.setattr(module, "soft_voting_source_hashes", lambda *_: {})
    with pytest.raises(CorruptCheckpointError, match="COMPLETE"):
        module.verify_soft_voting_fold(config, 0)


def test_corrupt_checkpoint_file_hash_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    config["soft_voting_pilot"]["checkpoint_root"] = str(tmp_path)
    root = tmp_path / "fold_000"
    root.mkdir()
    for name in module.SOFT_VOTING_FOLD_FILES:
        (root / name).write_text("content", encoding="utf-8")
    marker = {
        "completion_status": "COMPLETE",
        "soft_voting_run_signature": module.soft_voting_run_signature(
            config["soft_voting_pilot"]
        ),
        "source_hashes": {},
        "file_sha256": {name: "wrong" for name in module.SOFT_VOTING_FOLD_FILES},
    }
    (root / "complete.json").write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(module, "soft_voting_source_hashes", lambda *_: {})
    with pytest.raises(CorruptCheckpointError, match="kaynak dosya"):
        module.verify_soft_voting_fold(config, 0)


def test_windows_safe_figure_atomic_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = pd.DataFrame({
        "comparison_id": [
            "selected_soft_voting", "exact_uniform_voting",
            "logistic_regression", "linear_svm", "random_forest",
        ],
        "brier": [0.20, 0.21, 0.22, 0.23, 0.24],
    })
    output = tmp_path / "comparison.png"
    calls: list[str] = []
    real_fsync = module.os.fsync
    real_replace = module.os.replace

    def recording_fsync(descriptor: int) -> None:
        calls.append("fsync")
        real_fsync(descriptor)

    def recording_replace(source, destination) -> None:
        assert calls[-1] == "fsync"
        assert Path(source).is_file()
        calls.append("replace")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "fsync", recording_fsync)
    monkeypatch.setattr(module.os, "replace", recording_replace)
    module._save_comparison_figure(metrics, output)
    assert calls == ["fsync", "replace"]
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not Path(str(output) + ".partial").exists()
    assert not list(tmp_path.glob("*.finalizing"))


def test_valid_combined_checkpoint_is_verified_without_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = {"completion_status": "COMPLETE"}
    monkeypatch.setattr(module, "verify_soft_voting_complete", lambda *_: marker)
    monkeypatch.setattr(
        module, "atomic_csv", lambda *_: pytest.fail("valid output must not be rewritten")
    )
    monkeypatch.setattr(
        module, "atomic_json", lambda *_: pytest.fail("valid marker must not be rewritten")
    )
    monkeypatch.setattr(
        module, "_save_comparison_figure",
        lambda *_: pytest.fail("valid figure must not be rewritten"),
    )
    result = module.finalize_soft_voting_pilot(_config())
    assert result == {"status": "VERIFIED_COMPLETE", "marker": marker}


def test_run_preserves_sources_and_second_run_fits_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "validate_soft_voting_plan", lambda *_: {"status": "PLAN_VALID"})
    monkeypatch.setattr(module, "_combined_source_hashes", lambda *_: {"same": {"source": "hash"}})
    results = {
        0: {"status": "COMPLETED", "calibration_cross_fit_count": 15,
            "convergence_warning_count": 0, "participant_overlap_count": 0},
        30: {"status": "COMPLETED", "calibration_cross_fit_count": 15,
             "convergence_warning_count": 0, "participant_overlap_count": 0},
    }
    monkeypatch.setattr(module, "run_soft_voting_fold", lambda _, fold: results[fold])
    monkeypatch.setattr(module, "finalize_soft_voting_pilot", lambda *_: {"status": "COMPLETED"})
    first = module.run_soft_voting_pilot(_config(), [0, 30], confirmed=True)
    assert first["calibration_cross_fit_count"] == 30
    assert first["source_hashes_unchanged"] is True

    monkeypatch.setattr(module, "run_soft_voting_fold", lambda *_: {
        "status": "VERIFIED_EXISTS", "calibration_cross_fit_count": 0,
        "convergence_warning_count": 0, "participant_overlap_count": 0,
    })
    monkeypatch.setattr(module, "finalize_soft_voting_pilot", lambda *_: {
        "status": "VERIFIED_COMPLETE"
    })
    second = module.run_soft_voting_pilot(_config(), [0, 30], confirmed=True)
    assert second["calibration_cross_fit_count"] == 0
    assert second["finalization"] == "VERIFIED_COMPLETE"


def test_selected_weight_payload_contains_no_outer_label_or_metric() -> None:
    selected = {
        "selection_data": "cross_fitted_inner_oof_only",
        "selected_weight": {"weight_id": "SVW001", "w_lr": 0.3, "w_svm": 0.3, "w_rf": 0.4},
    }
    text = json.dumps(selected, sort_keys=True)
    assert "y_true" not in text
    assert "outer_metrics" not in text
    assert "outer_brier" not in text
