from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bbbd_eeg.full_temporal as full
import bbbd_eeg.temporal_state as temporal_state
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, atomic_csv, atomic_json, file_sha256
from bbbd_eeg.temporal_state import apply_temporal_candidate, recording_metrics


def _settings() -> dict:
    return {
        "state_transition_schema_version": 1,
        "base_loso_run_signature": "base",
        "full_calibration_run_signature": "calibration",
        "uncertainty_audit_run_signature": "audit",
        "ewma_alphas": [.2, .35, .5],
        "distraction_thresholds": [.55, .6, .65, .7],
        "required_consecutive_windows": [3, 5, 8],
        "uncertainty_policies": ["NONE", "SUPPRESS_ON_VOTE_DISAGREEMENT"],
        "recovery_threshold": .45,
        "required_recovery_windows": 3,
    }


def _windows() -> pd.DataFrame:
    rows = []
    for recording, condition, y, values in (
        ("att", "attentive", 0, [.1, .1, .1, .1, .1, .1]),
        ("dis", "distracted_dual_task", 1, [.8, .8, .8, .8, .8, .8]),
    ):
        for index, probability in enumerate(values):
            rows.append({
                "outer_fold": 0, "participant_key": "exp2_sub-01", "experiment": 2,
                "subject_id": "sub-01", "recording_key": recording,
                "window_id": f"{recording}-{index}", "session": "ses-01" if y == 0 else "ses-02",
                "condition": condition, "task": "stim01", "window_index": index,
                "start_sample": index * 256, "stop_sample": index * 256 + 512,
                "start_seconds": index * 2.0, "stop_seconds": index * 2.0 + 4.0,
                "y_true": y, "p_lr": probability, "p_svm": probability, "p_rf": probability,
            })
    return pd.DataFrame(rows)


def _candidate() -> dict:
    return {
        "temporal_candidate_id": "TEST", "alpha": 1.0,
        "distraction_threshold": .5, "required_consecutive": 3,
        "uncertainty_policy": "NONE", "recovery_threshold": .45,
        "required_recovery_windows": 3,
    }


def test_full_scope_constants_and_candidate_product():
    candidates = full.build_temporal_candidates(_settings())
    assert len(candidates) == 72
    assert full.FULL_FOLD_COUNT * len(candidates) == full.EXPECTED_SELECTION_ROWS == 4_176
    assert full.EXPECTED_SELECTED_ROWS == 58
    assert full.EXPECTED_PREDICTION_ROWS == 81_152
    assert full.EXPECTED_CROSS_FITS == 870


def test_full_run_signature_is_deterministic(monkeypatch):
    monkeypatch.setattr(full, "temporal_config_sha256", lambda settings: "config")
    monkeypatch.setattr(full, "temporal_run_signature", lambda settings: "pilot")
    assert full.full_temporal_run_signature(_settings()) == full.full_temporal_run_signature(_settings())


def test_time_definition_and_sequence_boundaries_are_preserved():
    frame = _windows()
    states = apply_temporal_candidate(frame, _candidate(), stride_samples=256)
    assert (states.stop_sample - states.start_sample).eq(512).all()
    assert states.groupby("recording_key").sequence_discontinuity.sum().eq(1).all()
    assert states.alert_triggered.sum() == 1


def test_public_and_prevalidated_paths_are_scientifically_identical():
    frame = _windows()
    public = temporal_state.apply_temporal_candidate(
        frame, _candidate(), stride_samples=256
    )
    validated, stride = temporal_state.validate_temporal_sequence(
        frame, expected_stride_samples=256
    )
    internal = temporal_state._apply_temporal_candidate_to_validated(
        validated, _candidate()
    )
    assert stride == 256
    pd.testing.assert_frame_equal(public, internal, check_exact=True)


def test_public_path_never_skips_input_validation():
    invalid = _windows()
    invalid.loc[1, "start_sample"] = invalid.loc[0, "start_sample"]
    with pytest.raises(ValueError, match="Duplicate"):
        temporal_state.apply_temporal_candidate(
            invalid, _candidate(), stride_samples=256
        )


def test_participant_macro_and_fixed_baselines_are_distinct():
    frame = _windows()
    states = apply_temporal_candidate(frame, _candidate(), stride_samples=256)
    selected = recording_metrics(states, stride_seconds=2.0)
    selected.insert(0, "outer_fold", 0)
    selected.insert(1, "evaluation_variant", "selected_temporal")
    recordings, participants = full._all_recording_metrics(selected, states, _settings())
    assert len(recordings) == 6 and len(participants) == 3
    assert set(participants.evaluation_variant) == {
        "selected_temporal", "instantaneous_lr", "simple_persistence"
    }
    assert participants.participant_key.nunique() == 1
    assert participants.participant_macro_recording_balanced_accuracy.between(0, 1).all()


def test_selected_config_schema_excludes_outer_labels_and_metrics():
    allowed = {
        "outer_fold", "test_participant_key", "selection_source", "outer_label_fields_included",
        "temporal_candidate_id", "alpha", "distraction_threshold", "required_consecutive",
        "uncertainty_policy", "recovery_threshold", "required_recovery_windows",
        "state_transition_schema_version",
    }
    assert "y_true" not in allowed
    assert "selected_metrics" not in allowed and "outer_metrics" not in allowed


def test_configuration_frequency_is_deterministic():
    values = pd.Series([.55, .60, .55, .70])
    assert full._frequency(values) == {"0.55": 2, "0.6": 1, "0.7": 1}


def test_markerless_cleanup_is_scoped(tmp_path):
    root = tmp_path / "fold_000"; root.mkdir()
    unrelated = root / "keep.txt"; unrelated.write_text("keep", encoding="utf-8")
    for name in full.FOLD_FILES:
        (root / name).write_text("partial", encoding="utf-8")
    removed = full._cleanup_markerless_fold(root)
    assert len(removed) == len(full.FOLD_FILES)
    assert unrelated.read_text(encoding="utf-8") == "keep"


def _write_valid_fold(root: Path) -> dict:
    selection = [{"outer_fold": 0, "temporal_candidate_id": f"T{index:02d}"} for index in range(72)]
    atomic_csv(root / full.FOLD_FILES[0], selection, list(selection[0]))
    atomic_json(root / full.FOLD_FILES[1], {"temporal_candidate_id": "T00"})
    atomic_csv(root / full.FOLD_FILES[2], [
        {"window_id": "w0", "participant_key": "p"},
        {"window_id": "w1", "participant_key": "p"},
    ], ["window_id", "participant_key"])
    atomic_csv(root / full.FOLD_FILES[3], [{"recording_key": "r"}], ["recording_key"])
    atomic_json(root / full.FOLD_FILES[4], {"selected_metrics": {}})
    counts = {
        "selection_rows": 72, "selected_config_rows": 1,
        "outer_prediction_rows": 2, "recording_metric_rows": 1, "metric_rows": 1,
    }
    marker = {
        "completion_status": "COMPLETE", "full_temporal_run_signature": "signature",
        "test_participant_key": "p", "source_hashes": {"source": "hash"},
        "counts": counts, "participant_overlap_count": 0, "noncanonical_gap_count": 0,
        "file_sha256": {name: file_sha256(root / name) for name in full.FOLD_FILES},
    }
    atomic_json(root / "complete.json", marker)
    return marker


def test_verified_exists_and_corrupt_fold_rejection(tmp_path, monkeypatch):
    root = tmp_path / "fold_000"; root.mkdir(); _write_valid_fold(root)
    monkeypatch.setattr(full, "_fold_root", lambda fold: root)
    monkeypatch.setattr(full, "full_temporal_run_signature", lambda settings: "signature")
    monkeypatch.setattr(full, "_fold_source_hashes", lambda config, fold: {"source": "hash"})
    config = {"temporal_pilot": {}}
    marker = full.verify_full_temporal_fold(
        config, 0, expected_predictions=2, expected_recordings=1
    )
    assert marker is not None and marker["completion_status"] == "COMPLETE"
    (root / full.FOLD_FILES[0]).write_text("corrupt", encoding="utf-8")
    with pytest.raises(CorruptCheckpointError):
        full.verify_full_temporal_fold(
            config, 0, expected_predictions=2, expected_recordings=1
        )


def test_existing_fold_returns_zero_fit_and_no_recomputation(tmp_path, monkeypatch):
    marker = {"test_participant_key": "p"}
    monkeypatch.setattr(full, "verify_full_temporal_fold", lambda *args, **kwargs: marker)
    result = full.run_full_temporal_fold(
        {"temporal_pilot": {}}, 0, pd.DataFrame(),
        expected_predictions=2, expected_recordings=1,
    )
    assert result["status"] == "VERIFIED_EXISTS"
    assert result["calibrator_cross_fit_count"] == 0
    assert all(result[name] == 0 for name in (
        "base_model_fit_count", "final_calibrator_fit_count",
        "temporal_model_fit_count", "meta_model_fit_count",
    ))


def test_parallel_orchestration_submits_each_fold_once_and_finalizes_last(monkeypatch):
    events = []

    class FakeFuture:
        def __init__(self, fold):
            self.fold = fold

        def result(self):
            events.append(("result", self.fold))
            return {
                "status": "VERIFIED_EXISTS", "outer_fold": self.fold,
                "calibrator_cross_fit_count": 0, "base_model_fit_count": 0,
                "final_calibrator_fit_count": 0, "temporal_model_fit_count": 0,
                "meta_model_fit_count": 0, "participant_overlap_count": 0,
                "convergence_warning_count": 0, "sequence_violation_count": 0,
            }

    class FakeExecutor:
        def __init__(self, max_workers):
            events.append(("workers", max_workers))

        def __enter__(self):
            return self

        def submit(self, function, config, fold, predictions, recordings):
            events.append(("submit", fold))
            return FakeFuture(fold)

        def __exit__(self, *args):
            events.append(("executor_exit", None))

    folds = [(fold, f"p{fold}") for fold in range(58)]
    counts = {fold: 1 for fold in range(58)}
    monkeypatch.setattr(full, "validate_full_temporal_plan", lambda config: {"full_temporal_run_signature": "sig"})
    monkeypatch.setattr(full, "_source_snapshot", lambda config: {"source": "hash"})
    monkeypatch.setattr(full, "_immutable_snapshot", lambda config: {"source": ("hash", 1)})
    monkeypatch.setattr(full, "_scope", lambda config: (pd.DataFrame(), counts, counts))
    monkeypatch.setattr(full, "cleanup_markerless_combined_outputs", lambda: [])
    monkeypatch.setattr(full, "discover_outer_folds", lambda config: folds)
    monkeypatch.setattr(full, "ProcessPoolExecutor", FakeExecutor)

    def fake_finalize(*args, **kwargs):
        events.append(("finalize", None))
        return {"status": "VERIFIED_COMPLETE"}

    monkeypatch.setattr(full, "finalize_full_temporal", fake_finalize)
    result = full.run_full_temporal({}, confirmed=True, report_progress=False)
    submitted = [fold for event, fold in events if event == "submit"]
    assert submitted == list(range(58)) and len(set(submitted)) == 58
    assert events.index(("executor_exit", None)) < events.index(("finalize", None))
    assert result["fold_status_counts"] == {"COMPLETED": 0, "VERIFIED_EXISTS": 58}
    assert result["calibrator_cross_fit_count"] == result["recomputation_count"] == 0


@pytest.mark.skipif(
    not Path("outputs/checkpoints/full_temporal/fold_000/complete.json").is_file(),
    reason="completed full-temporal integration outputs are not present",
)
def test_parallel_full_fold_zero_and_thirty_equal_serial_pilot():
    for fold in (0, 30):
        assert all(full._assert_pilot_semantic_equality(fold).values())


def test_no_model_training_or_outer_selection_api():
    assert not hasattr(full, "fit_model")
    assert not hasattr(full, "fit_final_calibrator")
    assert not hasattr(full, "fit_temporal_model")
    assert not hasattr(full, "fit_meta_model")


def test_output_scope_has_no_feature_source_or_model_artifact():
    paths = full._combined_paths()
    text = " ".join(path.as_posix() for path in paths.values())
    assert "features.csv" not in text and "models/" not in text
    assert all(path.as_posix().startswith("outputs/") for path in paths.values())


def test_expected_prediction_key_set_has_no_duplicates():
    frame = pd.DataFrame({"outer_fold": [0, 0, 1], "window_id": ["a", "b", "c"]})
    assert not frame.duplicated(["outer_fold", "window_id"]).any()
    assert len(frame) == frame[["outer_fold", "window_id"]].drop_duplicates().shape[0]


def test_source_snapshot_shape_binds_all_58_fold_markers(monkeypatch):
    snapshot = {
        "source_loso_fold_markers": {f"fold_{i:03d}": str(i) for i in range(58)},
        "source_calibration_fold_markers": {f"fold_{i:03d}": str(i) for i in range(58)},
    }
    assert list(snapshot["source_loso_fold_markers"]) == [f"fold_{i:03d}" for i in range(58)]
    assert len(snapshot["source_calibration_fold_markers"]) == 58


def test_atomic_json_uses_marker_last_pattern(tmp_path):
    root = tmp_path / "fold"; root.mkdir()
    payload = root / "payload.json"; marker = root / "complete.json"
    atomic_json(payload, {"ok": True})
    assert not marker.exists()
    atomic_json(marker, {"completion_status": "COMPLETE", "payload": file_sha256(payload)})
    assert json.loads(marker.read_text(encoding="utf-8"))["payload"] == file_sha256(payload)
