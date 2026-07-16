"""Atomik fold checkpoint bütünlük ve resume testleri."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_bytes,
    atomic_csv,
    atomic_json,
    atomic_npz,
    validate_oof_npz,
    verify_checkpoint,
    write_complete_marker,
)


SOURCE_HASHES = {"features": "a" * 64, "outer": "b" * 64, "inner": "c" * 64}


def _arrays(count: int = 4) -> dict[str, np.ndarray]:
    return {
        "source_row_index": np.arange(count, dtype=np.int64),
        "y_true": np.array([0, 1] * (count // 2), dtype=np.int8),
        "inner_fold": np.arange(count, dtype=np.int8) % 2,
        "logistic_regression_score": np.linspace(0.1, 0.9, count),
        "linear_svm_score": np.linspace(-1, 1, count),
        "random_forest_score": np.linspace(0.2, 0.8, count),
        "model_names": np.asarray(["logistic_regression", "linear_svm", "random_forest"]),
        "score_types": np.asarray(["probability", "decision_function", "probability"]),
        "selected_candidate_ids": np.asarray(["LR01", "SVM01", "RF02"]),
        "run_signature": np.asarray("sig"),
        "source_features_sha256": np.asarray(SOURCE_HASHES["features"]),
        "row_mapping_sha256": np.asarray("d" * 64),
    }


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "fold_000"
    atomic_csv(folder / "inner_results.csv", [{"value": 1}], ["value"])
    atomic_json(folder / "selected_candidates.json", {
        "selected_candidates": [{"model_name": "logistic_regression"}] * 3
    })
    atomic_npz(folder / "selected_inner_oof_scores.npz", _arrays())
    atomic_csv(folder / "outer_predictions.csv", [{"value": 1}, {"value": 2}], ["value"])
    atomic_json(folder / "fold_metrics.json", {"models": [{}, {}, {}]})
    return folder


def test_atomic_partial_is_promoted_and_removed(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    atomic_bytes(path, b"verified\n")
    assert path.read_bytes() == b"verified\n"
    assert not (tmp_path / "result.json.partial").exists()


def test_marker_absence_means_not_complete(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    assert verify_checkpoint(
        folder, expected_run_signature="sig", expected_source_hashes=SOURCE_HASHES
    ) is None


def test_complete_marker_is_written_last_and_verified(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    assert not (folder / "complete.json").exists()
    marker = write_complete_marker(
        folder, protocol_version="v1", outer_fold=0, test_participant_key="p0",
        run_signature="sig", source_hashes=SOURCE_HASHES,
        model_names=["logistic_regression", "linear_svm", "random_forest"],
        selected_candidate_ids={"logistic_regression": "LR01", "linear_svm": "SVM01", "random_forest": "RF02"},
    )
    assert (folder / "complete.json").is_file()
    verified = verify_checkpoint(
        folder, expected_run_signature="sig", expected_source_hashes=SOURCE_HASHES,
        expected_counts=marker["counts"],
    )
    assert verified == marker


def test_signature_mismatch_is_rejected(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    write_complete_marker(
        folder, protocol_version="v1", outer_fold=0, test_participant_key="p0",
        run_signature="sig", source_hashes=SOURCE_HASHES, model_names=[],
        selected_candidate_ids={},
    )
    with pytest.raises(SignatureMismatchError, match="SIGNATURE_MISMATCH"):
        verify_checkpoint(
            folder, expected_run_signature="other", expected_source_hashes=SOURCE_HASHES
        )


def test_corrupt_file_hash_is_rejected_without_touching_other_fold(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    other = tmp_path / "fold_001" / "complete.json"
    atomic_json(other, {"untouched": True})
    before = other.read_bytes()
    write_complete_marker(
        folder, protocol_version="v1", outer_fold=0, test_participant_key="p0",
        run_signature="sig", source_hashes=SOURCE_HASHES, model_names=[],
        selected_candidate_ids={},
    )
    (folder / "inner_results.csv").write_text("corrupt\n", encoding="utf-8")
    with pytest.raises(CorruptCheckpointError, match="SHA-256"):
        verify_checkpoint(folder, expected_run_signature="sig", expected_source_hashes=SOURCE_HASHES)
    assert other.read_bytes() == before


def test_oof_duplicate_and_nonfinite_values_are_rejected(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    arrays = _arrays()
    arrays["source_row_index"] = np.array([0, 0, 2, 3])
    atomic_npz(folder / "selected_inner_oof_scores.npz", arrays)
    write_complete_marker(
        folder, protocol_version="v1", outer_fold=0, test_participant_key="p0",
        run_signature="sig", source_hashes=SOURCE_HASHES, model_names=[], selected_candidate_ids={},
    )
    with pytest.raises(CorruptCheckpointError, match="duplicate"):
        verify_checkpoint(folder, expected_run_signature="sig", expected_source_hashes=SOURCE_HASHES)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("linear_svm_score", np.nan, "NaN/Inf"),
        ("logistic_regression_score", 1.1, "probability"),
    ],
)
def test_oof_nonfinite_and_probability_range_are_rejected(
    tmp_path: Path, field: str, value: float, message: str
) -> None:
    path = tmp_path / "scores.npz"
    arrays = _arrays()
    arrays[field][0] = value
    atomic_npz(path, arrays)
    with pytest.raises(CorruptCheckpointError, match=message):
        validate_oof_npz(path)


def test_oof_score_type_order_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "scores.npz"
    arrays = _arrays()
    arrays["score_types"] = np.asarray(["probability", "probability", "probability"])
    atomic_npz(path, arrays)
    with pytest.raises(CorruptCheckpointError, match="score type"):
        validate_oof_npz(path)
