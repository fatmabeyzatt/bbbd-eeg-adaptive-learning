"""Dengeli benchmark seçimi ve artımlı/atomic çıktı güvenlikleri."""

from __future__ import annotations

import csv
from pathlib import Path
import random

import pytest

from bbbd_eeg.feature_benchmark import (
    BENCHMARK_METADATA_COLUMNS,
    BenchmarkCsvOutputs,
    select_balanced_benchmark_records,
)
from bbbd_eeg.feature_extraction import feature_names


def _record(experiment: int, subject: str, task: str, condition: str) -> dict[str, object]:
    session = "ses-01" if condition == "attentive" else "ses-02"
    return {
        "experiment": experiment,
        "subject_id": subject,
        "participant_key": f"exp{experiment}_{subject}",
        "task": task,
        "condition": condition,
        "session": session,
        "recording_key": f"experiment-{experiment}|{subject}|task-{task}|{session}",
    }


def _records() -> list[dict[str, object]]:
    rows = [
        _record(experiment, f"sub-{subject:02d}", "stim01", condition)
        for experiment, maximum in ((2, 5), (3, 4))
        for subject in range(1, maximum + 1)
        for condition in ("attentive", "distracted_dual_task")
    ]
    random.Random(91).shuffle(rows)
    return rows


def _metadata(window_id: str = "window-1") -> dict[str, object]:
    values: list[object] = [
        window_id,
        "experiment-2|sub-01|task-stim01|ses-01",
        "exp2_sub-01",
        2,
        "sub-01",
        "ses-01",
        "attentive",
        "stim01",
        0,
        0,
        512,
        0.0,
        4.0,
        "common_average_reference",
        1,
    ]
    return dict(zip(BENCHMARK_METADATA_COLUMNS, values, strict=True))


def _features() -> dict[str, float]:
    return {name: float(index + 1) for index, name in enumerate(feature_names())}


def test_balanced_selection_is_deterministic_and_respects_experiment_counts() -> None:
    pairs, selected = select_balanced_benchmark_records(_records())
    assert [pair["subject_id"] for pair in pairs] == [
        "sub-01", "sub-02", "sub-03", "sub-01", "sub-02"
    ]
    assert [pair["experiment"] for pair in pairs] == [2, 2, 2, 3, 3]
    assert len(selected) == 10
    assert [row["condition"] for row in selected] == [
        value for _ in range(5) for value in ("attentive", "distracted_dual_task")
    ]
    _, selected_again = select_balanced_benchmark_records(list(reversed(_records())))
    assert [row["recording_key"] for row in selected_again] == [
        row["recording_key"] for row in selected
    ]


def test_incremental_csv_is_partial_until_atomic_finalize(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    invalid = tmp_path / "invalid.csv"
    outputs = BenchmarkCsvOutputs(final, invalid)
    outputs.write_valid(_metadata(), _features())
    assert outputs.valid_count == 1
    assert not final.exists()
    assert (tmp_path / "features.csv.partial").exists()
    outputs.finalize(1)
    assert final.exists() and invalid.exists()
    assert not (tmp_path / "features.csv.partial").exists()
    with final.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert tuple(rows[0]) == BENCHMARK_METADATA_COLUMNS + tuple(feature_names())


def test_count_mismatch_does_not_create_final_files(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    invalid = tmp_path / "invalid.csv"
    outputs = BenchmarkCsvOutputs(final, invalid)
    outputs.write_valid(_metadata(), _features())
    with pytest.raises(ValueError, match="Beklenen/gerçek"):
        outputs.finalize(2)
    assert not final.exists()
    assert not invalid.exists()


def test_duplicate_window_id_is_rejected(tmp_path: Path) -> None:
    outputs = BenchmarkCsvOutputs(tmp_path / "features.csv", tmp_path / "invalid.csv")
    outputs.write_valid(_metadata(), _features())
    with pytest.raises(ValueError, match="Duplicate window_id"):
        outputs.write_invalid(_metadata(), "nonfinite_features")
    outputs.abort()


def test_feature_schema_order_is_exact(tmp_path: Path) -> None:
    outputs = BenchmarkCsvOutputs(tmp_path / "features.csv", tmp_path / "invalid.csv")
    reversed_features = dict(reversed(list(_features().items())))
    with pytest.raises(ValueError, match="şeması/sırası"):
        outputs.write_valid(_metadata(), reversed_features)
    outputs.abort()


def test_invalid_window_is_written_only_to_invalid_csv(tmp_path: Path) -> None:
    final = tmp_path / "features.csv"
    invalid = tmp_path / "invalid.csv"
    outputs = BenchmarkCsvOutputs(final, invalid)
    outputs.write_invalid(_metadata(), "nonfinite_features")
    outputs.finalize(1)
    assert len(final.read_text(encoding="utf-8").splitlines()) == 1
    assert len(invalid.read_text(encoding="utf-8").splitlines()) == 2
    assert "nonfinite_features" in invalid.read_text(encoding="utf-8")


def test_absolute_path_leak_is_rejected(tmp_path: Path) -> None:
    outputs = BenchmarkCsvOutputs(tmp_path / "features.csv", tmp_path / "invalid.csv")
    metadata = _metadata()
    metadata["recording_key"] = r"C:\Users\Person\record.bdf"
    with pytest.raises(ValueError, match="mutlak yol"):
        outputs.write_valid(metadata, _features())
    outputs.abort()
