"""Nested benchmark split, hash ve kaynak bütünlüğü testleri."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bbbd_eeg.nested_benchmark import (
    nested_split_masks,
    normalized_prediction_frame_sha256,
    run_nested_engineering_benchmark,
)


def test_outer_test_stays_outside_inner_train_and_validation() -> None:
    metadata = pd.DataFrame({
        "participant_key": ["outer", "train", "train", "valid", "valid"],
        "window_id": ["o", "t1", "t2", "v1", "v2"],
    })
    assignments = pd.DataFrame({
        "participant_key": ["train", "valid"], "inner_fold": [1, 0],
    })
    train_mask, validation_mask = nested_split_masks(metadata, assignments, "outer", 0)
    assert set(metadata.loc[train_mask, "participant_key"]) == {"train"}
    assert set(metadata.loc[validation_mask, "participant_key"]) == {"valid"}
    assert not train_mask[0] and not validation_mask[0]
    assert not (train_mask & validation_mask).any()


def test_outer_test_in_inner_manifest_is_rejected() -> None:
    metadata = pd.DataFrame({"participant_key": ["outer", "train"], "window_id": ["o", "t"]})
    assignments = pd.DataFrame({"participant_key": ["outer", "train"], "inner_fold": [0, 1]})
    with pytest.raises(ValueError, match="Outer test participant"):
        nested_split_masks(metadata, assignments, "outer", 0)


def test_source_hash_mismatch_fails_before_benchmark_and_preserves_inputs(tmp_path: Path) -> None:
    paths = {name: tmp_path / f"{name}.csv" for name in ("features", "outer", "inner")}
    for path in paths.values():
        path.write_text("immutable\n", encoding="utf-8")
    before = {name: path.read_bytes() for name, path in paths.items()}
    settings = {
        "source_features": str(paths["features"]), "source_features_sha256": "0" * 64,
        "outer_manifest": str(paths["outer"]), "outer_manifest_sha256": "1" * 64,
        "inner_manifest": str(paths["inner"]), "inner_manifest_sha256": "2" * 64,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        run_nested_engineering_benchmark(
            settings,
            inner_output=tmp_path / "inner_out.csv", outer_output=tmp_path / "outer_out.csv",
            rbf_output=tmp_path / "rbf.csv", predictions_output=tmp_path / "pred.csv",
            summary_output=tmp_path / "summary.json",
        )
    assert {name: path.read_bytes() for name, path in paths.items()} == before


def test_normalized_prediction_hash_ignores_sub_precision_score_noise() -> None:
    frame = pd.DataFrame({
        "protocol_version": ["v1"], "outer_fold": [0], "participant_key": ["p1"],
        "experiment": [2], "recording_key": ["r1"], "window_id": ["w1"],
        "y_true": [0], "y_pred": [0], "score": [0.12345678901231],
        "score_type": ["probability"], "model_name": ["random_forest"],
        "selected_candidate_id": ["RF01"],
    })
    changed = frame.copy()
    changed.loc[0, "score"] = 0.12345678901239
    assert normalized_prediction_frame_sha256(frame) == normalized_prediction_frame_sha256(changed)
