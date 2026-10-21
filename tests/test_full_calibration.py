from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pandas as pd
import pytest

import bbbd_eeg.full_calibration as module
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError


def _config() -> dict:
    return deepcopy(load_config("configs/default.yaml"))


def test_full_signature_is_deterministic_and_protocol_bound() -> None:
    settings = _config()["calibration_pilot"]
    first = module.full_calibration_run_signature(settings)
    assert first == module.full_calibration_run_signature(settings)
    changed = deepcopy(settings)
    changed["selection_tolerance"] = 2.0e-6
    assert first != module.full_calibration_run_signature(changed)


def test_58_fold_discovery_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "outer.csv"
    pd.DataFrame({
        "outer_fold": list(reversed(range(58))),
        "test_participant_key": [f"participant-{i:02d}" for i in reversed(range(58))],
    }).to_csv(path, index=False)
    config = _config()
    config["full_loso"]["outer_manifest"] = str(path)
    folds = module.discover_outer_folds(config)
    assert [fold for fold, _ in folds] == list(range(58))
    assert folds[0] == (0, "participant-00")
    assert folds[-1] == (57, "participant-57")


def test_fold_discovery_rejects_duplicate_or_missing_fold(tmp_path: Path) -> None:
    path = tmp_path / "outer.csv"
    pd.DataFrame({
        "outer_fold": [0] * 58,
        "test_participant_key": [f"participant-{i:02d}" for i in range(58)],
    }).to_csv(path, index=False)
    config = _config()
    config["full_loso"]["outer_manifest"] = str(path)
    with pytest.raises(ValueError, match="duplicate"):
        module.discover_outer_folds(config)


def test_prediction_keys_require_exact_one_to_one_match() -> None:
    source = pd.DataFrame({
        "outer_fold": [0, 0],
        "model_name": ["linear_svm", "linear_svm"],
        "window_id": ["w0", "w1"],
    })
    module._validate_prediction_keys(source.copy(), source, context="test")
    with pytest.raises(CorruptCheckpointError, match="duplicate"):
        module._validate_prediction_keys(
            pd.concat([source, source.iloc[[0]]], ignore_index=True), source, context="test"
        )
    with pytest.raises(CorruptCheckpointError, match="eksik/fazla"):
        module._validate_prediction_keys(source.iloc[[0]], source, context="test")


def test_deterministic_combined_sort_uses_fold_model_and_window() -> None:
    frame = pd.DataFrame({
        "outer_fold": [1, 0, 0, 0],
        "model_name": ["random_forest", "random_forest", "logistic_regression", "linear_svm"],
        "window_id": ["w1", "w2", "w3", "w1"],
    })
    result = module._sort_with_model_order(
        frame, ["outer_fold", "model_name", "window_id"]
    )
    assert list(zip(result["outer_fold"], result["model_name"], result["window_id"])) == [
        (0, "logistic_regression", "w3"),
        (0, "linear_svm", "w1"),
        (0, "random_forest", "w2"),
        (1, "random_forest", "w1"),
    ]


def test_pilot_semantic_comparison_ignores_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "FULL_CALIBRATION_CHECKPOINT_ROOT", Path("full"))
    full = Path("full/fold_000")
    pilot = Path("outputs/checkpoints/calibration_pilot/fold_000")
    full.mkdir(parents=True)
    pilot.mkdir(parents=True)
    for name in module.CALIBRATION_FOLD_FILES:
        (full / name).write_bytes(name.encode())
        (pilot / name).write_bytes(name.encode())
    (full / "complete.json").write_text("full marker", encoding="utf-8")
    (pilot / "complete.json").write_text("pilot marker", encoding="utf-8")
    assert all(module.verify_pilot_semantics(0).values())


def test_pilot_semantic_mismatch_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "FULL_CALIBRATION_CHECKPOINT_ROOT", Path("full"))
    full = Path("full/fold_030")
    pilot = Path("outputs/checkpoints/calibration_pilot/fold_030")
    full.mkdir(parents=True)
    pilot.mkdir(parents=True)
    for name in module.CALIBRATION_FOLD_FILES:
        (full / name).write_bytes(name.encode())
        (pilot / name).write_bytes(name.encode())
    (full / module.CALIBRATION_FOLD_FILES[0]).write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="semantik"):
        module.verify_pilot_semantics(30)


def test_valid_full_fold_returns_verified_exists_without_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = {"test_participant_key": "exp2_sub-01"}
    monkeypatch.setattr(module, "verify_full_calibration_fold", lambda *_: marker)
    monkeypatch.setattr(
        module,
        "compute_calibration_fold",
        lambda *_: pytest.fail("valid checkpoint must not compute or fit"),
    )
    result = module.run_full_calibration_fold(_config(), 0)
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["base_model_fit_count"] == 0
    assert result["calibrator_fit_count"] == 0


def test_fold_marker_is_written_last_and_no_base_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "FULL_CALIBRATION_CHECKPOINT_ROOT", tmp_path)
    calls: list[str] = []
    original_json = module.atomic_json
    original_csv = module.atomic_csv

    def recording_json(path, payload):
        calls.append(Path(path).name)
        original_json(path, payload)

    def recording_csv(path, rows, columns):
        calls.append(Path(path).name)
        original_csv(path, rows, columns)

    payload = {
        "outer_fold": 1,
        "test_participant_key": "exp2_sub-02",
        "source_hashes": {},
        "selection_rows": [],
        "selected_rows": [],
        "prediction_rows": [],
        "metric_rows": [],
        "base_model_fit_count": 0,
        "calibrator_fit_count": 0,
        "convergence_warning_count": 0,
    }
    verification = iter([None, {"completion_status": "COMPLETE"}])
    monkeypatch.setattr(module, "verify_full_calibration_fold", lambda *_: next(verification))
    monkeypatch.setattr(module, "compute_calibration_fold", lambda *_: payload)
    monkeypatch.setattr(module, "verify_pilot_semantics", lambda *_: {})
    monkeypatch.setattr(module, "atomic_json", recording_json)
    monkeypatch.setattr(module, "atomic_csv", recording_csv)
    result = module.run_full_calibration_fold(_config(), 1)
    assert calls[-1] == "complete.json"
    assert result["base_model_fit_count"] == 0


def test_run_resumes_only_missing_folds_and_second_run_fits_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "validate_full_calibration_plan", lambda *_: {"status": "PLAN_VALID"})
    monkeypatch.setattr(module, "full_calibration_source_hashes", lambda *_: {"source": "same"})
    monkeypatch.setattr(module, "validate_source_fold_checkpoints", lambda *_: {"fold": "same"})
    monkeypatch.setattr(module, "discover_outer_folds", lambda *_: [(0, "p0"), (1, "p1")])
    results = {
        0: {"status": "VERIFIED_EXISTS", "calibrator_fit_count": 0,
            "convergence_warning_count": 0},
        1: {"status": "COMPLETED", "calibrator_fit_count": 33,
            "convergence_warning_count": 0},
    }
    monkeypatch.setattr(module, "run_full_calibration_fold", lambda _, fold: results[fold])
    monkeypatch.setattr(module, "finalize_full_calibration", lambda *_: {"status": "COMPLETED"})
    first = module.run_full_calibration(_config(), confirmed=True, report_progress=False)
    assert first["fold_status_counts"] == {"COMPLETED": 1, "VERIFIED_EXISTS": 1}
    assert first["calibrator_fit_count"] == 33

    monkeypatch.setattr(module, "run_full_calibration_fold", lambda *_: {
        "status": "VERIFIED_EXISTS", "calibrator_fit_count": 0,
        "convergence_warning_count": 0,
    })
    monkeypatch.setattr(module, "finalize_full_calibration", lambda *_: {
        "status": "VERIFIED_COMPLETE"
    })
    second = module.run_full_calibration(_config(), confirmed=True, report_progress=False)
    assert second["calibrator_fit_count"] == 0
    assert second["finalization"] == "VERIFIED_COMPLETE"


def test_run_rejects_source_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "validate_full_calibration_plan", lambda *_: {})
    hashes = iter([{"source": "before"}, {"source": "after"}])
    monkeypatch.setattr(module, "full_calibration_source_hashes", lambda *_: next(hashes))
    monkeypatch.setattr(module, "validate_source_fold_checkpoints", lambda *_: {"fold": "same"})
    monkeypatch.setattr(module, "discover_outer_folds", lambda *_: [])
    monkeypatch.setattr(module, "finalize_full_calibration", lambda *_: {"status": "COMPLETED"})
    with pytest.raises(RuntimeError, match="kaynak"):
        module.run_full_calibration(_config(), confirmed=True, report_progress=False)


def test_plan_reports_required_scope_without_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "full_calibration_source_hashes", lambda *_: {"source": "hash"})
    monkeypatch.setattr(
        module,
        "validate_source_fold_checkpoints",
        lambda *_: {f"fold_{i:03d}": "hash" for i in range(58)},
    )
    monkeypatch.setattr(module, "discover_outer_folds", lambda *_: [
        (i, f"participant-{i:02d}") for i in range(58)
    ])
    frame = pd.DataFrame({
        "outer_fold": [i // (3 * 1399) for i in range(module.EXPECTED_PREDICTION_ROWS)],
        "model_name": [module.MODEL_ORDER[i % 3] for i in range(module.EXPECTED_PREDICTION_ROWS)],
        "window_id": [f"w-{i:06d}" for i in range(module.EXPECTED_PREDICTION_ROWS)],
    })
    monkeypatch.setattr(module.pd, "read_csv", lambda *args, **kwargs: frame)
    plan = module.validate_full_calibration_plan(_config())
    assert plan["outer_fold_count"] == 58
    assert plan["selection_result_row_count"] == 2_320
    assert plan["selected_method_row_count"] == 174
    assert plan["prediction_row_count"] == 243_456
    assert plan["base_model_fit_count"] == 0
    assert plan["calibrator_fit_count"] == 0


def test_corrupt_combined_marker_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    monkeypatch.chdir(tmp_path)
    path = Path("outputs/checkpoints/full_calibration_complete.json")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"completion_status": "INCOMPLETE"}), encoding="utf-8")
    with pytest.raises(CorruptCheckpointError, match="completion status"):
        module.verify_full_calibration_complete(config)
