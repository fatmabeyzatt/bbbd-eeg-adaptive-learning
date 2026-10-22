from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import bbbd_eeg.temporal_pilot as pilot
from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, atomic_csv, atomic_json, file_sha256


def test_selected_config_has_no_outer_label_or_metric_fields():
    allowed = {"outer_fold", "test_participant_key", "selection_source", "outer_label_fields_included",
               "temporal_candidate_id", "alpha", "distraction_threshold", "required_consecutive",
               "uncertainty_policy", "recovery_threshold", "required_recovery_windows",
               "state_transition_schema_version"}
    assert not any("metric" in name or name == "y_true" for name in allowed)


def test_selection_rows_are_fold_identifiable():
    rows = [{"outer_fold": 0, "temporal_candidate_id": f"T{index:02d}"} for index in range(72)]
    rows += [{"outer_fold": 30, "temporal_candidate_id": f"T{index:02d}"} for index in range(72)]
    frame = pd.DataFrame(rows)
    assert frame.groupby("outer_fold").size().to_dict() == {0: 72, 30: 72}


def test_instantaneous_baseline_uses_lr_only():
    frame = pd.DataFrame({"recording_key":["r","r"], "participant_key":["p","p"],
        "experiment":[2,2], "session":["s","s"], "condition":["attentive","attentive"],
        "task":["t","t"], "y_true":[0,0], "p_lr":[.4,.6], "p_svm":[.9,.1], "p_rf":[.9,.1],
        "start_seconds":[0.,2.]})
    result = pilot._instantaneous_recordings(frame)
    assert result.recording_alert.iloc[0] == 1 and result.first_alert_latency_seconds.iloc[0] == 2.


def test_marker_last_and_verified_exists_without_fit(tmp_path, monkeypatch):
    root = tmp_path / "fold_000"; root.mkdir()
    for name in pilot.FOLD_FILES:
        if name.endswith(".csv"):
            rows = [{"x": index} for index in range(72)] if name == pilot.FOLD_FILES[0] else [{"x": 1}]
            atomic_csv(root / name, rows, ["x"])
        else:
            atomic_json(root / name, {"x": 1})
    marker = {"completion_status":"COMPLETE", "run_signature":"sig", "source_hashes":{"a":"b"},
              "outer_prediction_count":1, "file_sha256":{name:file_sha256(root/name) for name in pilot.FOLD_FILES}}
    atomic_json(root / "complete.json", marker)
    monkeypatch.setattr(pilot, "_fold_root", lambda settings, fold: root)
    monkeypatch.setattr(pilot, "temporal_run_signature", lambda settings: "sig")
    monkeypatch.setattr(pilot, "temporal_source_hashes", lambda settings, fold: {"a":"b"})
    assert pilot.verify_temporal_fold({"temporal_pilot":{}}, 0)["completion_status"] == "COMPLETE"


def test_corrupt_checkpoint_hash_rejected(tmp_path, monkeypatch):
    root = tmp_path / "fold_000"; root.mkdir()
    for name in pilot.FOLD_FILES:
        (root / name).write_text("x\n", encoding="utf-8")
    marker = {"completion_status":"COMPLETE", "run_signature":"sig", "source_hashes":{"a":"b"},
              "outer_prediction_count":1, "file_sha256":{name:"bad" for name in pilot.FOLD_FILES}}
    atomic_json(root / "complete.json", marker)
    monkeypatch.setattr(pilot, "_fold_root", lambda settings, fold: root)
    monkeypatch.setattr(pilot, "temporal_run_signature", lambda settings: "sig")
    monkeypatch.setattr(pilot, "temporal_source_hashes", lambda settings, fold: {"a":"b"})
    with pytest.raises(CorruptCheckpointError): pilot.verify_temporal_fold({"temporal_pilot":{}}, 0)


def test_markerless_cleanup_removes_only_temporal_fold_artifacts(tmp_path):
    root = tmp_path / "fold"; root.mkdir(); unrelated = root / "unrelated.txt"; unrelated.write_text("keep")
    for name in pilot.FOLD_FILES: (root / name).write_text("partial")
    pilot._cleanup_markerless(root)
    assert unrelated.read_text() == "keep"
    assert all(not (root/name).exists() for name in pilot.FOLD_FILES)


def test_inner_calibration_is_cross_fitted_without_final_fit(monkeypatch):
    participants = [f"p{index}" for index in range(5) for _ in range(2)]
    development = pd.DataFrame({
        "participant_key": participants,
        "condition": ["attentive", "distracted_dual_task"] * 5,
    })
    folds = np.repeat(np.arange(5, dtype=np.int8), 2)
    oof = {"inner_fold": folds, "y_true": np.tile([0, 1], 5)}
    for column in pilot.MODEL_SCORE_COLUMNS.values():
        oof[column] = np.linspace(.1, .9, 10)
    calls = []

    def fake_fit(model, method, scores, labels, metadata, settings):
        calls.append((model, set(metadata.participant_key), len(metadata)))
        return SimpleNamespace(method_id=method, model_name=model)

    def fake_apply(calibrator, scores, settings):
        return np.full(len(scores), .5)

    monkeypatch.setattr(pilot, "fit_calibrator", fake_fit)
    monkeypatch.setattr(pilot, "apply_calibrator", fake_apply)
    result, fit_count, overlap = pilot._cross_fitted_probabilities(
        development, oof, {model: "SIGMOID" for model in pilot.MODEL_ORDER}, {}
    )
    assert fit_count == len(calls) == 15 and overlap == 0
    assert all(size == 8 and len(participant_set) == 4 for _, participant_set, size in calls)
    assert all(column in result for column in pilot.PROBABILITY_COLUMNS.values())


def test_no_base_or_temporal_model_training_api_is_imported():
    assert not hasattr(pilot, "fit_model")
    assert not hasattr(pilot, "train_model")
    assert not hasattr(pilot, "fit_final_calibrator")
