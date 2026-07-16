"""İki-fold mühendislik pilotu seçimi ve çıktı determinizmi testleri."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bbbd_eeg.model_pilot import (
    METRIC_COLUMNS,
    normalized_metrics_sha256,
    run_engineering_pilot,
    select_pilot_outer_folds,
)


def _outer() -> pd.DataFrame:
    return pd.DataFrame([
        {"outer_fold": 2, "test_participant_key": "exp2_sub-03", "test_experiment": 2},
        {"outer_fold": 0, "test_participant_key": "exp2_sub-01", "test_experiment": 2},
        {"outer_fold": 31, "test_participant_key": "exp3_sub-02", "test_experiment": 3},
        {"outer_fold": 30, "test_participant_key": "exp3_sub-01", "test_experiment": 3},
    ])


def test_first_outer_fold_from_each_experiment_is_selected_deterministically() -> None:
    expected = select_pilot_outer_folds(_outer(), [2, 3])
    shuffled = select_pilot_outer_folds(
        _outer().sample(frac=1, random_state=123).reset_index(drop=True), [3, 2]
    )
    pd.testing.assert_frame_equal(expected, shuffled)
    assert expected.outer_fold.tolist() == [0, 30]
    assert expected.test_participant_key.tolist() == ["exp2_sub-01", "exp3_sub-01"]


def test_normalized_metric_hash_excludes_runtime_and_memory(tmp_path: Path) -> None:
    first = {column: 0 for column in METRIC_COLUMNS}
    first.update({
        "analysis_label": "engineering_pilot_not_final_performance",
        "protocol_version": "v1", "test_participant_key": "exp2_sub-01",
        "model_name": "linear_svm", "score_type": "decision_function",
        "warnings": "none",
    })
    path = tmp_path / "metrics.csv"
    pd.DataFrame([first], columns=METRIC_COLUMNS).to_csv(path, index=False, lineterminator="\n")
    before = normalized_metrics_sha256(path)
    changed = dict(first)
    changed.update({"fit_seconds": 99.0, "prediction_seconds": 88.0, "approx_peak_rss_bytes": 77})
    pd.DataFrame([changed], columns=METRIC_COLUMNS).to_csv(path, index=False, lineterminator="\n")
    assert normalized_metrics_sha256(path) == before


def test_source_hash_mismatch_fails_before_training_and_preserves_sources(tmp_path: Path) -> None:
    features = tmp_path / "features.csv"
    outer = tmp_path / "outer.csv"
    inner = tmp_path / "inner.csv"
    for path in (features, outer, inner):
        path.write_text("immutable\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in (features, outer, inner)}
    settings = {
        "source_features": str(features), "source_features_sha256": "0" * 64,
        "outer_manifest": str(outer), "outer_manifest_sha256": "1" * 64,
        "inner_manifest": str(inner), "inner_manifest_sha256": "2" * 64,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        run_engineering_pilot(
            settings,
            predictions_output=tmp_path / "predictions.csv",
            metrics_output=tmp_path / "metrics.csv",
            summary_output=tmp_path / "summary.json",
        )
    assert {path: path.read_bytes() for path in before} == before
    assert not (tmp_path / "predictions.csv").exists()


def test_missing_experiment_fold_is_rejected() -> None:
    with pytest.raises(ValueError, match="Experiment 3"):
        select_pilot_outer_folds(_outer().loc[_outer().test_experiment == 2], [2, 3])
