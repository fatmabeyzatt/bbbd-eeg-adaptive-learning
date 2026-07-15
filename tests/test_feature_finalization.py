"""Dışlama manifestiyle atomik özellik finalizasyonu testleri."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.feature_finalization import (
    FINAL_EXPECTATIONS,
    build_exclusion_completion_marker,
    filter_partial_with_exclusions,
    verify_exclusion_completed_output,
)
from bbbd_eeg.full_feature_extraction import (
    file_sha256,
    promote_partial_outputs,
    write_atomic_json,
)
from bbbd_eeg.window_exclusions import POLICY_NAME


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


def _plan() -> list[dict[str, object]]:
    rows = []
    for index in range(5):
        rows.append(
            {
                "window_id": f"window-{index}",
                "recording_key": "record-1",
                "participant_key": "exp3_sub-01",
                "experiment": 3,
                "subject_id": "sub-01",
                "session": "ses-01",
                "condition": "attentive",
                "task": "stim01",
                "window_index": index,
                "start_sample": index * 256,
                "stop_sample": index * 256 + 512,
                "start_seconds": index * 2.0,
                "stop_seconds": index * 2.0 + 4.0,
            }
        )
    return rows


def _exclusion(window_id: str, source: bool) -> dict[str, str]:
    index = int(window_id.split("-")[-1])
    return {
        "window_id": window_id,
        "recording_key": "record-1",
        "participant_key": "exp3_sub-01",
        "experiment": "3",
        "subject_id": "sub-01",
        "session": "ses-01",
        "condition": "attentive",
        "task": "stim01",
        "window_index": str(index),
        "start_sample": str(index * 256),
        "stop_sample": str(index * 256 + 512),
        "start_seconds": str(index * 2.0),
        "stop_seconds": str(index * 2.0 + 4.0),
        "exclusion_policy": POLICY_NAME,
        "is_source_invalid": "true" if source else "false",
        "overlaps_source_invalid": "false" if source else "true",
        "is_paired_counterpart": "false",
        "source_invalid_window_ids": "window-0",
        "exclusion_reasons": (
            "near_zero_processed_signal" if source
            else "overlaps_near_zero_processed_signal"
        ),
    }


def _write_partial(path: Path, plan_rows: list[dict[str, object]]) -> None:
    columns = BENCHMARK_METADATA_COLUMNS + tuple(feature_names())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for metadata in plan_rows:
            row = {column: metadata[column] for column in BENCHMARK_METADATA_COLUMNS[:13]}
            row["reference_mode"] = "common_average_reference"
            row["feature_schema_version"] = 1
            row.update({name: float(index + 1) for index, name in enumerate(feature_names())})
            writer.writerow(row)


def test_source_absent_present_exclusion_removed_and_plan_minus_matches(tmp_path: Path) -> None:
    plan = _plan()
    partial = tmp_path / "features.csv.partial"
    _write_partial(partial, plan[1:])  # source window-0 zaten partial içinde yok
    finalizing = tmp_path / "features.csv.finalizing"
    result = filter_partial_with_exclusions(
        partial,
        finalizing,
        plan,
        [_exclusion("window-0", True), _exclusion("window-2", False)],
        expected_partial_rows=4,
        expectations={"invalid_source_count": 1, "partial_exclusion_count": 1, "row_count": 3},
    )
    assert result["source_invalid_absent_count"] == 1
    assert result["partial_removed_window_count"] == 1
    assert result["finalizing_row_count"] == 3
    assert result["plan_minus_exclusions_match"] is True
    with finalizing.open(encoding="utf-8", newline="") as stream:
        ids = {row["window_id"] for row in csv.DictReader(stream)}
    assert ids == {"window-1", "window-3", "window-4"}


def test_failure_does_not_create_final_or_leave_finalizing(tmp_path: Path) -> None:
    plan = _plan()
    partial = tmp_path / "features.csv.partial"
    _write_partial(partial, plan)  # source yanlışlıkla partial içinde
    finalizing = tmp_path / "features.csv.finalizing"
    with pytest.raises(ValueError, match="Partial satır sayısı|kaynak invalid"):
        filter_partial_with_exclusions(
            partial,
            finalizing,
            plan,
            [_exclusion("window-0", True), _exclusion("window-2", False)],
            expected_partial_rows=4,
            expectations={"invalid_source_count": 1, "partial_exclusion_count": 1, "row_count": 3},
        )
    assert not (tmp_path / "features.csv").exists()


def test_atomic_promotion_occurs_only_after_filtering(tmp_path: Path) -> None:
    feature_temp = tmp_path / "features.csv.finalizing"
    invalid_temp = tmp_path / "invalid.csv.finalizing"
    feature_temp.write_text("verified features\n", encoding="utf-8")
    invalid_temp.write_text("verified invalids\n", encoding="utf-8")
    final = tmp_path / "features.csv"
    invalid = tmp_path / "invalid.csv"
    promote_partial_outputs(feature_temp, final, invalid_temp, invalid)
    assert final.read_text(encoding="utf-8") == "verified features\n"
    assert invalid.read_text(encoding="utf-8") == "verified invalids\n"
    assert not feature_temp.exists() and not invalid_temp.exists()


def test_completion_marker_and_verified_exists(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    final.write_text("final feature table\n", encoding="utf-8")
    hashes = {
        "exclusion_manifest_sha256": "a" * 64,
        "partial_sha256": "b" * 64,
        "checkpoint_sha256": "c" * 64,
        "invalid_details_sha256": "d" * 64,
        "manifest_hash": "e" * 64,
        "qc_hash": "f" * 64,
        "config_hash": "1" * 64,
        "partial_extraction_config_hash": "2" * 64,
        "channel_regions_hash": "3" * 64,
        "feature_schema_hash": "4" * 64,
    }
    validation = {
        "row_count": FINAL_EXPECTATIONS["row_count"],
        "column_count": 80,
        "metadata_count": 15,
        "feature_count": 65,
        "unique_window_count": FINAL_EXPECTATIONS["row_count"],
        "class_counts": FINAL_EXPECTATIONS["class_counts"],
        "experiment_counts": FINAL_EXPECTATIONS["experiment_counts"],
        "participant_count": 58,
    }
    marker = build_exclusion_completion_marker(
        validation, hashes, SETTINGS, "common_average_reference", file_sha256(final)
    )
    marker_path = tmp_path / "features_complete.json"
    write_atomic_json(marker, marker_path)
    verified = verify_exclusion_completed_output(
        final, marker_path, hashes, SETTINGS, "common_average_reference"
    )
    assert verified == marker
    assert marker["row_count"] == 81_152
    assert marker["total_excluded_window_count"] == 380


def test_source_files_remain_hash_identical(tmp_path: Path) -> None:
    plan = _plan()
    partial = tmp_path / "features.csv.partial"
    checkpoint = tmp_path / "checkpoint.json"
    _write_partial(partial, plan[1:])
    checkpoint.write_text('{"immutable":true}\n', encoding="utf-8")
    before = {path: file_sha256(path) for path in (partial, checkpoint)}
    filter_partial_with_exclusions(
        partial,
        tmp_path / "features.csv.finalizing",
        plan,
        [_exclusion("window-0", True), _exclusion("window-2", False)],
        expected_partial_rows=4,
        expectations={"invalid_source_count": 1, "partial_exclusion_count": 1, "row_count": 3},
    )
    assert {path: file_sha256(path) for path in (partial, checkpoint)} == before
