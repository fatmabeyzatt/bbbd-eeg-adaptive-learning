"""Tam özellik çıkarımının checkpoint, resume ve completion güvenlikleri."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.full_feature_extraction import (
    FULL_EXPECTATIONS,
    ResumableFeatureOutputs,
    build_completion_marker,
    file_sha256,
    promote_partial_outputs,
    read_checkpoint,
    validate_full_feature_csv,
    verify_completed_output,
    write_atomic_json,
)


HASHES = {
    "config_hash": "a" * 64,
    "manifest_hash": "b" * 64,
    "qc_hash": "c" * 64,
    "channel_regions_hash": "d" * 64,
    "feature_schema_hash": "e" * 64,
}
SETTINGS = {
    "feature_schema_version": 1,
    "method": "welch",
    "nperseg": 256,
    "noverlap": 128,
    "nfft": 256,
    "window": "hann",
    "detrend": "constant",
    "scaling": "density",
    "average": "mean",
}
WINDOWING = {
    "sampling_rate": 128,
    "window_length_samples": 512,
    "window_step_samples": 256,
    "edge_trim_seconds": 0,
}


def _metadata(window_id: str = "window-1", index: int = 0) -> dict[str, object]:
    values: list[object] = [
        window_id,
        "experiment-2|sub-01|task-stim01|ses-01",
        "exp2_sub-01",
        2,
        "sub-01",
        "ses-01",
        "attentive",
        "stim01",
        index,
        index * 256,
        index * 256 + 512,
        index * 2.0,
        index * 2.0 + 4.0,
        "common_average_reference",
        1,
    ]
    return dict(zip(BENCHMARK_METADATA_COLUMNS, values, strict=True))


def _features(scale: float = 1.0) -> dict[str, float]:
    return {name: scale * (index + 1) for index, name in enumerate(feature_names())}


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "features.csv", tmp_path / "invalid.csv", tmp_path / "checkpoint.json"


def test_checkpoint_write_and_read(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.write_valid(_metadata(), _features())
    payload = outputs.checkpoint(["record-1"], 1.25)
    outputs.close()
    assert read_checkpoint(checkpoint) == payload
    assert payload["valid_window_count"] == 1
    assert payload["feature_partial_bytes"] > 0
    assert payload["cumulative_processing_seconds"] == 1.25


def test_resume_truncates_uncheckpointed_rows_and_continues(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.write_valid(_metadata(), _features())
    outputs.checkpoint(["record-1"], 2.5)
    outputs.write_valid(_metadata("window-uncheckpointed", 1), _features(2.0))
    outputs.close()

    resumed = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES, resume=True)
    assert resumed.valid_count == 1
    assert resumed.completed_recording_keys == ["record-1"]
    assert resumed.cumulative_processing_seconds == 2.5
    resumed.write_valid(_metadata("window-2", 1), _features(2.0))
    resumed.checkpoint(["record-1", "record-2"])
    resumed.close()
    with resumed.partial_path.open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_resume_rejects_input_hash_mismatch(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.checkpoint([])
    outputs.close()
    changed = dict(HASHES, config_hash="f" * 64)
    with pytest.raises(ValueError, match="config_hash"):
        ResumableFeatureOutputs(final, invalid, checkpoint, changed, resume=True)


def test_duplicate_window_is_rejected(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.write_valid(_metadata(), _features())
    with pytest.raises(ValueError, match="Duplicate window_id"):
        outputs.write_invalid(_metadata(), "invalid")
    outputs.close()


def test_partial_is_promoted_only_explicitly_and_final_is_not_overwritten(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.close()
    assert outputs.partial_path.exists() and not final.exists()
    promote_partial_outputs(outputs.partial_path, final, outputs.invalid_partial_path, invalid)
    assert final.exists() and invalid.exists()
    replacement = tmp_path / "replacement.partial"
    replacement.write_text("new", encoding="utf-8")
    other = tmp_path / "invalid.partial"
    other.write_text("new", encoding="utf-8")
    with pytest.raises(FileExistsError, match="üzerine yazma"):
        promote_partial_outputs(replacement, final, other, invalid)
    assert final.read_text(encoding="utf-8").startswith("window_id,")


def test_tiny_csv_validation_checks_schema_counts_plan_and_paths(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.write_valid(_metadata(), _features())
    outputs.close()
    expected = {
        "row_count": 1,
        "class_counts": {"attentive": 1},
        "experiment_counts": {"2": 1},
        "participant_count": 1,
    }
    result = validate_full_feature_csv(
        outputs.partial_path, outputs.invalid_partial_path, WINDOWING,
        expectations=expected, ratio_threshold=10.0,
    )
    assert result["row_count"] == 1
    assert result["column_count"] == 80
    assert result["duplicate_window_count"] == 0
    assert result["absolute_path_count"] == 0
    assert result["invalid_window_count"] == 0


def test_expected_total_class_and_experiment_mismatch_is_rejected(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    outputs.write_valid(_metadata(), _features())
    outputs.close()
    wrong = {
        "row_count": 2,
        "class_counts": {"attentive": 1, "distracted_dual_task": 1},
        "experiment_counts": {"2": 1, "3": 1},
        "participant_count": 1,
    }
    with pytest.raises(ValueError, match="class_counts.*experiment_counts.*row_count"):
        validate_full_feature_csv(
            outputs.partial_path, outputs.invalid_partial_path, WINDOWING,
            expectations=wrong,
        )


def test_absolute_path_is_rejected(tmp_path: Path) -> None:
    final, invalid, checkpoint = _paths(tmp_path)
    outputs = ResumableFeatureOutputs(final, invalid, checkpoint, HASHES)
    metadata = _metadata()
    metadata["recording_key"] = r"C:\Users\Person\record.bdf"
    with pytest.raises(ValueError, match="mutlak yol"):
        outputs.write_valid(metadata, _features())
    outputs.close()


def test_completion_marker_and_verified_exists(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    marker_path = tmp_path / "features_complete.json"
    final.write_text("verified feature output\n", encoding="utf-8")
    validation = {
        "feature_count": FULL_EXPECTATIONS["feature_count"],
        "metadata_count": FULL_EXPECTATIONS["metadata_count"],
        "row_count": FULL_EXPECTATIONS["row_count"],
        "unique_window_count": FULL_EXPECTATIONS["row_count"],
        "class_counts": FULL_EXPECTATIONS["class_counts"],
        "experiment_counts": FULL_EXPECTATIONS["experiment_counts"],
        "participant_count": FULL_EXPECTATIONS["participant_count"],
        "invalid_window_count": 0,
    }
    marker = build_completion_marker(
        validation, HASHES, file_sha256(final), SETTINGS, "common_average_reference"
    )
    write_atomic_json(marker, marker_path)
    verified = verify_completed_output(
        final, marker_path, HASHES, SETTINGS, "common_average_reference"
    )
    assert verified == marker
    assert "total_processing_seconds" not in marker
    assert not any("C:\\" in str(value) for value in marker.values())


def test_existing_final_without_valid_marker_is_rejected(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    final.write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(FileExistsError, match="üzerine yazma"):
        verify_completed_output(
            final, tmp_path / "missing.json", HASHES, SETTINGS,
            "common_average_reference",
        )
