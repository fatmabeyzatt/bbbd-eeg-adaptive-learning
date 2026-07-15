"""Katılımcı-temelli eşlenmiş EDA için küçük sentetik testler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bbbd_eeg.eda import (
    aggregate_participants,
    aggregate_recordings,
    benjamini_hochberg,
    bootstrap_mean_confidence_intervals,
    compute_paired_feature_statistics,
    file_sha256,
    high_correlation_pairs,
    matched_pairs_rank_biserial,
    pair_task_recordings,
    paired_cohens_dz,
    validate_feature_table,
    wilcoxon_two_sided,
)
from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


SETTINGS = {
    "bootstrap_iterations": 2000,
    "bootstrap_seed": 123,
    "confidence_level": 0.95,
    "wilcoxon_zero_method": "wilcox",
    "fdr_alpha": 0.05,
}


def _synthetic_windows() -> pd.DataFrame:
    rows = []
    features = feature_names()
    participants = [(2, "exp2_sub-01", "sub-01", 1.0), (3, "exp3_sub-01", "sub-01", 3.0)]
    for experiment, participant, subject, effect in participants:
        for condition_index, (session, condition) in enumerate(
            (("ses-01", "attentive"), ("ses-02", "distracted_dual_task"))
        ):
            recording = f"experiment-{experiment}|{subject}|task-stim01|{session}"
            for window_index in range(2):
                row = {
                    "window_id": f"{recording}|window-{window_index}",
                    "recording_key": recording,
                    "participant_key": participant,
                    "experiment": experiment,
                    "subject_id": subject,
                    "session": session,
                    "condition": condition,
                    "task": "stim01",
                    "window_index": window_index,
                    "start_sample": window_index * 256,
                    "stop_sample": window_index * 256 + 512,
                    "start_seconds": window_index * 2.0,
                    "stop_seconds": window_index * 2.0 + 4.0,
                    "reference_mode": "common_average_reference",
                    "feature_schema_version": 1,
                }
                for feature_index, name in enumerate(features):
                    baseline = 10.0 + feature_index + window_index
                    row[name] = baseline + condition_index * effect * (1 + feature_index / 100)
                rows.append(row)
    return pd.DataFrame(rows, columns=list(BENCHMARK_METADATA_COLUMNS) + features)


def test_window_recording_pair_participant_hierarchy_and_direction() -> None:
    windows = _synthetic_windows()
    validate_feature_table(windows, expected_rows=8, expected_participants=2)
    recordings = aggregate_recordings(windows)
    paired, unmatched = pair_task_recordings(recordings)
    participants = aggregate_participants(paired)
    first = feature_names()[0]
    assert len(recordings) == 4
    assert len(paired) == 2
    assert len(participants) == 2
    assert unmatched == []
    assert set(participants["participant_key"]) == {"exp2_sub-01", "exp3_sub-01"}
    assert participants.set_index("participant_key").loc["exp2_sub-01", f"difference_{first}"] == 1.0
    assert participants.set_index("participant_key").loc["exp3_sub-01", f"difference_{first}"] == 3.0


def test_missing_condition_pair_is_reported() -> None:
    windows = _synthetic_windows()
    windows = windows.loc[~(
        (windows["participant_key"] == "exp3_sub-01")
        & (windows["condition"] == "distracted_dual_task")
    )]
    paired, unmatched = pair_task_recordings(aggregate_recordings(windows))
    assert len(paired) == 1
    assert len(unmatched) == 1
    assert unmatched[0]["participant_key"] == "exp3_sub-01"
    assert unmatched[0]["missing_conditions"] == ["distracted_dual_task"]


def test_only_65_features_enter_statistics_and_results_are_deterministic() -> None:
    windows = _synthetic_windows()
    windows["window_index"] = 999_999  # Metadata değeri istatistik ailesine girmemeli.
    paired, _ = pair_task_recordings(aggregate_recordings(windows))
    participants = aggregate_participants(paired)
    first = compute_paired_feature_statistics(participants, SETTINGS)
    second = compute_paired_feature_statistics(participants, SETTINGS)
    assert len(first) == 65
    assert first["feature"].tolist() == feature_names()
    pd.testing.assert_frame_equal(first, second)
    assert np.isfinite(first[["cohens_dz", "rank_biserial_correlation", "wilcoxon_p_value"]]).all().all()


def test_all_zero_differences_have_explicit_finite_result() -> None:
    differences = np.zeros(6)
    statistic, p_value, messages = wilcoxon_two_sided(differences)
    assert (statistic, p_value) == (0.0, 1.0)
    assert messages == ["all_differences_zero"]
    assert paired_cohens_dz(differences) == 0.0
    assert matched_pairs_rank_biserial(differences) == 0.0


def test_bh_fdr_is_monotonic_in_ranked_p_values() -> None:
    p_values = np.array([0.01, 0.04, 0.03, 0.20])
    q_values = benjamini_hochberg(p_values)
    assert np.allclose(q_values, [0.04, 0.05333333333333334, 0.05333333333333334, 0.20])


def test_participant_bootstrap_is_deterministic() -> None:
    matrix = np.arange(30, dtype=float).reshape(10, 3)
    first = bootstrap_mean_confidence_intervals(
        matrix, iterations=2000, seed=77, confidence_level=0.95
    )
    second = bootstrap_mean_confidence_intervals(
        matrix, iterations=2000, seed=77, confidence_level=0.95
    )
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_high_spearman_correlation_is_detected() -> None:
    participants = pd.DataFrame({
        "difference_a": [1, 2, 3, 4, 5],
        "difference_b": [2, 4, 6, 8, 10],
        "difference_c": [2, -1, 4, 0, 3],
    })
    _, pairs = high_correlation_pairs(participants, 0.90, ["a", "b", "c"])
    assert ((pairs["feature_1"] == "a") & (pairs["feature_2"] == "b")).any()
    assert pairs.loc[pairs["feature_2"] == "b", "spearman_rho"].iloc[0] == 1.0


def test_source_csv_is_not_modified(tmp_path: Path) -> None:
    source = tmp_path / "features.csv"
    windows = _synthetic_windows()
    windows.to_csv(source, index=False)
    before = file_sha256(source)
    paired, _ = pair_task_recordings(aggregate_recordings(windows))
    aggregate_participants(paired)
    assert file_sha256(source) == before
