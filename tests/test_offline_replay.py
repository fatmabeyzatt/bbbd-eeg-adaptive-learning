from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bbbd_eeg.offline_replay as replay
from bbbd_eeg.config import load_config
from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_bytes,
    file_sha256,
)


def _sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    temporal_rows = []
    uncertainty_rows = []
    calibration_rows = []
    definitions = (
        (0, "exp2_sub-01", 2, "sub-01", "rec-a", "attentive", 0),
        (30, "exp3_sub-01", 3, "sub-01", "rec-b", "distracted_dual_task", 1),
    )
    states = ("NORMAL", "WATCH", "SUSTAINED_DISTRACTION", "RECOVERY")
    offset = 0
    for fold, participant, experiment, subject, recording, condition, y_true in definitions:
        for index in range(2):
            window_id = f"window-{offset + index}"
            p_lr = 0.2 + 0.6 * y_true + 0.05 * index
            p_svm = min(1.0, p_lr + 0.02)
            p_rf = max(0.0, p_lr - 0.03)
            votes = tuple(int(value >= 0.5) for value in (p_lr, p_svm, p_rf))
            disagreement = len(set(votes)) > 1
            common = {
                "outer_fold": fold, "participant_key": participant,
                "experiment": experiment, "recording_key": recording,
                "window_id": window_id, "y_true": y_true,
            }
            temporal_rows.append({
                **common, "subject_id": subject, "session": "ses-01" if y_true == 0 else "ses-02",
                "condition": condition, "task": "stim01", "window_index": index,
                "start_sample": index * 256, "stop_sample": index * 256 + 512,
                "start_seconds": index * 2.0, "stop_seconds": index * 2.0 + 4.0,
                "p_lr": p_lr, "p_svm": p_svm, "p_rf": p_rf,
                "smoothed_probability": p_lr, "attention_state": states[offset + index],
                "vote_disagreement": disagreement, "disagreement_suppressed": False,
                "alert_active": states[offset + index] == "SUSTAINED_DISTRACTION",
                "sequence_discontinuity": index == 0,
            })
            uncertainty_rows.append({
                **common, "start_sample": index * 256, "start_seconds": index * 2.0,
                "p_lr": p_lr, "p_svm": p_svm, "p_rf": p_rf,
                "lr_prediction": int(p_lr >= 0.5),
                "lr_normalized_entropy": 0.5, "lr_margin_uncertainty": 0.4,
                "lr_vote": votes[0], "svm_vote": votes[1], "rf_vote": votes[2],
                "vote_pattern": "".join(str(value) for value in votes),
                "vote_disagreement": disagreement,
            })
            for model, probability in zip(replay.MODEL_ORDER, (p_lr, p_svm, p_rf), strict=True):
                calibration_rows.append({
                    **common, "model_name": model, "calibrated_probability": probability,
                })
        offset += 2
    selected = pd.DataFrame([
        {"outer_fold": 0, "test_participant_key": "exp2_sub-01", "temporal_candidate_id": "T0",
         "alpha": 0.2, "distraction_threshold": 0.55, "required_consecutive": 3,
         "uncertainty_policy": "NONE"},
        {"outer_fold": 30, "test_participant_key": "exp3_sub-01", "temporal_candidate_id": "T30",
         "alpha": 0.35, "distraction_threshold": 0.60, "required_consecutive": 5,
         "uncertainty_policy": "SUPPRESS_ON_VOTE_DISAGREEMENT"},
    ])
    return (
        pd.DataFrame(temporal_rows), pd.DataFrame(uncertainty_rows),
        pd.DataFrame(calibration_rows), selected,
    )


def _aligned() -> tuple[pd.DataFrame, dict]:
    return replay.align_replay_sources(*_sources(), enforce_full_scope=False)


def test_exact_canonical_join_and_deterministic_sorting():
    table, validation = _aligned()
    assert len(table) == table.window_id.nunique() == 4
    assert validation["join_cardinality"] == "window_one_to_one_config_many_to_one"
    assert validation["full_calibration_probability_exact"] is True
    assert table.window_id.tolist() == ["window-0", "window-1", "window-2", "window-3"]


def test_duplicate_missing_and_extra_windows_are_rejected():
    temporal, uncertainty, calibration, selected = _sources()
    with pytest.raises(ValueError, match="Duplicate"):
        replay.align_replay_sources(
            pd.concat([temporal, temporal.iloc[[0]]]), uncertainty, calibration, selected,
            enforce_full_scope=False,
        )
    with pytest.raises(ValueError, match="missing=1"):
        replay.align_replay_sources(
            temporal, uncertainty.iloc[1:], calibration, selected, enforce_full_scope=False
        )
    extra = uncertainty.iloc[[0]].copy(); extra["window_id"] = "extra-window"
    with pytest.raises(ValueError, match="extra=1"):
        replay.align_replay_sources(
            temporal, pd.concat([uncertainty, extra]), calibration, selected,
            enforce_full_scope=False,
        )


@pytest.mark.parametrize(("column", "value"), [("participant_key", "wrong"), ("recording_key", "wrong")])
def test_identity_mismatch_is_rejected(column: str, value: str):
    temporal, uncertainty, calibration, selected = _sources()
    uncertainty.loc[0, column] = value
    with pytest.raises(ValueError, match="exact uyuşmuyor"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration, selected, enforce_full_scope=False
        )


def test_calibration_missing_window_and_probability_mismatch_are_rejected():
    temporal, uncertainty, calibration, selected = _sources()
    with pytest.raises(ValueError, match="üç calibration"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration.iloc[1:], selected, enforce_full_scope=False
        )
    calibration.loc[
        (calibration.window_id == "window-0") & (calibration.model_name == "logistic_regression"),
        "calibrated_probability",
    ] = 0.9
    with pytest.raises(ValueError, match="calibration/logistic_regression"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration, selected, enforce_full_scope=False
        )


def test_time_nan_and_probability_range_violations_are_rejected():
    temporal, uncertainty, calibration, selected = _sources()
    temporal.loc[1, "start_sample"] = 0
    uncertainty.loc[1, "start_sample"] = 0
    temporal.loc[1, ["start_seconds", "stop_seconds"]] = [0.0, 4.0]
    uncertainty.loc[1, "start_seconds"] = 0.0
    with pytest.raises(ValueError, match="monoton"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration, selected, enforce_full_scope=False
        )
    temporal, uncertainty, calibration, selected = _sources()
    temporal.loc[0, "lr_normalized_entropy" if "lr_normalized_entropy" in temporal else "p_lr"] = np.nan
    uncertainty.loc[0, "p_lr"] = np.nan
    calibration.loc[
        (calibration.window_id == "window-0") & (calibration.model_name == "logistic_regression"),
        "calibrated_probability",
    ] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration, selected, enforce_full_scope=False
        )
    temporal, uncertainty, calibration, selected = _sources()
    temporal.loc[0, "p_lr"] = 1.2; uncertainty.loc[0, "p_lr"] = 1.2
    uncertainty.loc[0, "lr_prediction"] = 1
    calibration.loc[
        (calibration.window_id == "window-0") & (calibration.model_name == "logistic_regression"),
        "calibrated_probability",
    ] = 1.2
    with pytest.raises(ValueError, match="aralığı"):
        replay.align_replay_sources(
            temporal, uncertainty, calibration, selected, enforce_full_scope=False
        )


def test_replay_cursor_first_next_previous_seek_reset_and_end():
    table, _ = _aligned()
    recording = replay.build_replay_recording(table, "rec-a")
    cursor = replay.ReplayCursor(recording)
    assert cursor.snapshot().event["window_id"] == "window-0"
    assert cursor.next().event["window_id"] == "window-1"
    assert cursor.completed is True
    assert cursor.next().event["window_id"] == "window-1"
    assert cursor.previous().event["window_id"] == "window-0"
    assert cursor.seek_window("window-1").cursor_index == 1
    assert cursor.seek_time(0.5).event["window_id"] == "window-1"
    assert cursor.reset().cursor_index == 0
    assert cursor.snapshot().as_dict() == cursor.snapshot().as_dict()
    with pytest.raises(ValueError, match="sınırları dışında"):
        cursor.seek_time(99)
    with pytest.raises(ValueError, match="bulunamadı"):
        cursor.seek_window("missing")


def test_empty_recording_and_missing_recording_are_rejected():
    with pytest.raises(ValueError, match="boş"):
        replay.ReplayRecording("p", 0, "r", ())
    table, _ = _aligned()
    with pytest.raises(ValueError, match="bulunamadı"):
        replay.build_replay_recording(table, "missing")


def test_label_concealment_and_analysis_mode_label_are_exact():
    table, _ = _aligned()
    canonical_recording_id = "experiment-3|sub-01|task-stim01|ses-02"
    table.loc[table["recording_id"] == "rec-b", "recording_id"] = canonical_recording_id
    recording = replay.build_replay_recording(table, canonical_recording_id)
    public = replay.ReplayCursor(recording, analysis_mode=False).snapshot().event
    analysis = replay.ReplayCursor(recording, analysis_mode=True).snapshot().event
    assert "true_label" not in public and "true_label_name" not in public
    assert public["recording_id"].startswith("replay-recording-")
    assert "ses-02" not in public["recording_id"]
    assert analysis["recording_id"] == canonical_recording_id
    assert analysis["true_label"] == 1
    assert analysis["true_label_name"] == "distracted_dual_task"
    assert "distracted_dual_task" not in public["status_message"]
    assert not any(":\\" in str(value) for value in public.values())


@pytest.mark.parametrize(
    ("state", "presentation"),
    [("NORMAL", "ATTENTIVE"), ("WATCH", "POSSIBLE_DISTRACTION"),
     ("RECOVERY", "POSSIBLE_DISTRACTION"),
     ("SUSTAINED_DISTRACTION", "SUSTAINED_DISTRACTION")],
)
def test_guidance_mapping_states(state: str, presentation: str):
    result = replay.guidance_for_state(state, model_disagreement=False)
    assert result["presentation_state"] == presentation
    assert result["disagreement_message"] is None
    assert (result["learning_guidance"] is not None) == (state == "SUSTAINED_DISTRACTION")


def test_guidance_disagreement_and_unknown_state():
    result = replay.guidance_for_state("NORMAL", model_disagreement=True)
    assert result["disagreement_message"] == replay.DISAGREEMENT_TEXT
    assert result["learning_guidance"] is None
    with pytest.raises(ValueError, match="Bilinmeyen"):
        replay.guidance_for_state("UNKNOWN", model_disagreement=False)


def _fake_manifest() -> dict:
    return {
        "source_snapshots": {"source": {"relative_path": "outputs/source.csv", "sha256": "abc", "size_bytes": 1, "mtime_ns": 1}},
        "full_calibration_run_signature": "cal", "uncertainty_run_signature": "unc",
        "full_temporal_run_signature": "temp", "temporal_config_sha256": "cfg",
        "temporal_bootstrap_run_signature": "boot", "fold_0_30_pilot_semantic_equality": {"fold_000": {"x": True}},
    }


def test_source_hash_signature_missing_and_stale_marker_rejection(tmp_path, monkeypatch):
    config = load_config()
    settings = config["offline_replay"]
    original_snapshot = replay._snapshot
    monkeypatch.setattr(replay, "_snapshot", lambda path: {"relative_path": str(path), "sha256": "wrong", "size_bytes": 1, "mtime_ns": 1})
    with pytest.raises(CorruptCheckpointError, match="source hash"):
        replay.build_source_manifest(config)

    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        original_snapshot(missing)

    paths = {"manifest": tmp_path / "m.json", "recordings": tmp_path / "r.csv", "summary": tmp_path / "s.json", "complete": tmp_path / "c.json"}
    paths["complete"].write_text(json.dumps({"completion_status": "COMPLETE", "run_signature": "stale"}), encoding="utf-8")
    monkeypatch.setattr(replay, "_paths", lambda settings: paths)
    with pytest.raises(SignatureMismatchError, match="offline replay"):
        replay.verify_offline_replay_complete(
            {"offline_replay": settings}, _fake_manifest()
        )


def test_valid_source_marker_chain_and_wrong_run_signature(monkeypatch):
    config = load_config()
    settings = config["offline_replay"]
    hash_by_path = {
        str(settings[path_key]): settings[hash_key]
        for path_key, hash_key in replay.SOURCE_BINDINGS.values()
    }
    monkeypatch.setattr(
        replay, "_snapshot",
        lambda path: {"relative_path": str(path), "sha256": hash_by_path[str(path)], "size_bytes": 1, "mtime_ns": 1},
    )
    calibration = {"full_calibration_run_signature": settings["full_calibration_run_signature"]}
    uncertainty = {"run_signature": settings["uncertainty_run_signature"]}
    temporal = {
        "full_temporal_run_signature": settings["full_temporal_run_signature"],
        "temporal_config_sha256": settings["temporal_config_sha256"],
        "pilot_semantic_equality": {"fold_000": {"predictions": True}, "fold_030": {"predictions": True}},
    }
    bootstrap = {"run_signature": settings["temporal_bootstrap_run_signature"]}
    monkeypatch.setattr(replay, "verify_full_calibration_complete", lambda config: calibration)
    monkeypatch.setattr(replay, "verify_uncertainty_complete", lambda config: uncertainty)
    monkeypatch.setattr(replay, "verify_full_temporal_complete", lambda config: temporal)
    monkeypatch.setattr(replay, "verify_temporal_bootstrap_complete", lambda config: bootstrap)
    manifest = replay.build_source_manifest(config)
    assert manifest["full_temporal_run_signature"] == settings["full_temporal_run_signature"]
    calibration["full_calibration_run_signature"] = "wrong"
    with pytest.raises(SignatureMismatchError, match="full calibration"):
        replay.build_source_manifest(config)


def test_marker_last_second_run_zero_recomputation_and_hash_mtime_preserved(tmp_path, monkeypatch):
    table, validation = _aligned()
    settings = deepcopy(load_config()["offline_replay"])
    settings.update({
        "output_manifest": str(tmp_path / "manifest.json"),
        "output_recordings": str(tmp_path / "recordings.csv"),
        "output_summary": str(tmp_path / "summary.json"),
        "completion_marker": str(tmp_path / "complete.json"),
    })
    config = {"offline_replay": settings}
    manifest = _fake_manifest()
    monkeypatch.setattr(replay, "build_source_manifest", lambda config: deepcopy(manifest))
    monkeypatch.setattr(
        replay, "build_canonical_replay_table",
        lambda config, source_manifest=None: (table.copy(), validation.copy(), deepcopy(manifest)),
    )
    first = replay.run_offline_replay_pilot(config, confirmed=True)
    assert first["status"] == "COMPLETED" and first["recomputation_count"] == 1
    paths = replay._paths(settings)
    assert paths["complete"].stat().st_mtime_ns >= max(
        path.stat().st_mtime_ns for name, path in paths.items() if name != "complete"
    )
    before = {name: (file_sha256(path), path.stat().st_mtime_ns) for name, path in paths.items()}
    second = replay.run_offline_replay_pilot(config, confirmed=True)
    assert second["status"] == "VERIFIED_COMPLETE" and second["recomputation_count"] == 0
    assert all(second[key] == 0 for key in (
        "base_model_fit_count", "calibrator_fit_count", "temporal_model_fit_count",
        "meta_model_fit_count", "output_hash_mtime_change_count", "source_hash_mtime_change_count",
    ))
    assert before == {name: (file_sha256(path), path.stat().st_mtime_ns) for name, path in paths.items()}


def test_windows_safe_atomic_write_and_corrupt_marker(tmp_path):
    output = tmp_path / "atomic.txt"
    atomic_bytes(output, b"one"); atomic_bytes(output, b"two")
    assert output.read_bytes() == b"two"
    assert not Path(str(output) + ".partial").exists()
    marker = tmp_path / "bad.json"
    marker.write_text(json.dumps({"completion_status": "BROKEN"}), encoding="utf-8")
    settings = deepcopy(load_config()["offline_replay"])
    settings.update({
        "output_manifest": str(tmp_path / "missing-m.json"),
        "output_recordings": str(tmp_path / "missing-r.csv"),
        "output_summary": str(tmp_path / "missing-s.json"),
        "completion_marker": str(marker),
    })
    with pytest.raises(CorruptCheckpointError, match="completion status"):
        replay.verify_offline_replay_complete(
            {"offline_replay": settings}, _fake_manifest()
        )
