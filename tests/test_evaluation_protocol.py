"""Katılımcı-grup nested değerlendirme protokolü için sentetik güvenlik testleri."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from bbbd_eeg.evaluation_protocol import (
    CROSS_COLUMNS,
    INNER_COLUMNS,
    OUTER_COLUMNS,
    build_cross_experiment_folds,
    build_inner_group_folds,
    build_outer_loso_folds,
    file_sha256,
    load_participant_metadata,
    manifest_bytes,
    summarize_window_metadata,
    validate_protocol,
)
from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


PROTOCOL = "test_protocol_v1"
SOURCE_HASH = "a" * 64


def _windows(participants_per_experiment: int = 6) -> pd.DataFrame:
    rows = []
    for experiment in (2, 3):
        for number in range(1, participants_per_experiment + 1):
            participant = f"exp{experiment}_sub-{number:02d}"
            subject = f"sub-{number:02d}"  # Deneyler arasında bilerek aynı BIDS etiketi.
            for condition in ("attentive", "distracted_dual_task"):
                for index in range(2 + number % 2):
                    rows.append({
                        "window_id": f"{participant}|{condition}|{index}",
                        "participant_key": participant,
                        "experiment": experiment,
                        "subject_id": subject,
                        "condition": condition,
                    })
    return pd.DataFrame(rows)


def _protocol(frame: pd.DataFrame):
    participants = summarize_window_metadata(frame)
    outer = build_outer_loso_folds(
        participants, protocol_version=PROTOCOL, source_sha256=SOURCE_HASH
    )
    inner = build_inner_group_folds(
        participants,
        outer,
        protocol_version=PROTOCOL,
        source_sha256=SOURCE_HASH,
        fold_count=5,
        seed=77,
    )
    cross = build_cross_experiment_folds(
        participants, protocol_version=PROTOCOL, source_sha256=SOURCE_HASH
    )
    return participants, outer, inner, cross


def test_each_participant_is_outer_test_once_and_windows_are_disjoint() -> None:
    windows = _windows()
    participants, outer, inner, cross = _protocol(windows)
    assert len(outer) == len(participants) == 12
    assert outer["test_participant_key"].nunique() == 12
    assert set(outer["train_participant_count"]) == {11}
    for row in outer.itertuples(index=False):
        test_ids = set(windows.loc[windows.participant_key == row.test_participant_key, "window_id"])
        train_ids = set(windows.loc[windows.participant_key != row.test_participant_key, "window_id"])
        assert test_ids.isdisjoint(train_ids)
    assert validate_protocol(participants, outer, inner, cross, inner_fold_count=5)[
        "participant_leakage_count"
    ] == 0


def test_inner_assignments_exclude_outer_test_and_are_group_disjoint() -> None:
    participants, outer, inner, _ = _protocol(_windows())
    universe = set(participants.participant_key)
    for outer_row in outer.itertuples(index=False):
        assigned = inner.loc[inner.outer_fold == outer_row.outer_fold]
        assert len(assigned) == 11
        assert assigned.participant_key.nunique() == 11
        assert outer_row.test_participant_key not in set(assigned.participant_key)
        assert set(assigned.participant_key) == universe - {outer_row.test_participant_key}
        for inner_fold in range(5):
            validation = set(assigned.loc[assigned.inner_fold == inner_fold, "participant_key"])
            training = (universe - {outer_row.test_participant_key}) - validation
            assert validation.isdisjoint(training)


def test_inner_folds_have_both_classes_and_both_experiments_when_possible() -> None:
    _, outer, inner, _ = _protocol(_windows())
    for outer_fold in outer.outer_fold:
        assigned = inner.loc[inner.outer_fold == outer_fold]
        for inner_fold in range(5):
            validation = assigned.loc[assigned.inner_fold == inner_fold]
            assert validation.attentive_count.sum() > 0
            assert validation.distracted_count.sum() > 0
            assert set(validation.experiment) == {2, 3}


def test_fold_generation_is_independent_of_input_row_order() -> None:
    first = _protocol(_windows())
    shuffled = _windows().sample(frac=1, random_state=991).reset_index(drop=True)
    second = _protocol(shuffled)
    for first_frame, second_frame in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(first_frame, second_frame)


def test_same_seed_and_data_produce_same_manifest_hash() -> None:
    _, outer_a, inner_a, cross_a = _protocol(_windows())
    _, outer_b, inner_b, cross_b = _protocol(_windows())
    for first, second, columns in (
        (outer_a, outer_b, OUTER_COLUMNS),
        (inner_a, inner_b, INNER_COLUMNS),
        (cross_a, cross_b, CROSS_COLUMNS),
    ):
        assert hashlib.sha256(manifest_bytes(first, columns)).hexdigest() == hashlib.sha256(
            manifest_bytes(second, columns)
        ).hexdigest()


def test_same_subject_labels_in_different_experiments_do_not_mix() -> None:
    participants = summarize_window_metadata(_windows())
    sub01 = participants.loc[participants.subject_id == "sub-01"]
    assert set(sub01.participant_key) == {"exp2_sub-01", "exp3_sub-01"}
    assert len(sub01) == 2


def test_cross_experiment_plan_separates_train_and_test_domains() -> None:
    participants, _, _, cross = _protocol(_windows())
    assert len(cross) == 2
    assert set(zip(cross.train_experiment, cross.test_experiment, strict=True)) == {(2, 3), (3, 2)}
    assert set(cross.train_participant_count) == {6}
    assert cross.train_window_count.sum() == participants.window_count.sum()


def _write_feature_csv(path: Path, windows: pd.DataFrame) -> None:
    rows = []
    for index, metadata in windows.iterrows():
        row = {column: "metadata" for column in BENCHMARK_METADATA_COLUMNS}
        row.update({
            "window_id": metadata.window_id,
            "recording_key": f"record-{index}",
            "participant_key": metadata.participant_key,
            "experiment": metadata.experiment,
            "subject_id": metadata.subject_id,
            "session": "ses-01" if metadata.condition == "attentive" else "ses-02",
            "condition": metadata.condition,
            "task": "stim01",
            "window_index": index,
            "start_sample": 0,
            "stop_sample": 512,
            "start_seconds": 0.0,
            "stop_seconds": 4.0,
            "reference_mode": "common_average_reference",
            "feature_schema_version": 1,
        })
        row.update({name: float(feature_index) for feature_index, name in enumerate(feature_names())})
        rows.append(row)
    pd.DataFrame(rows, columns=list(BENCHMARK_METADATA_COLUMNS) + feature_names()).to_csv(
        path, index=False, lineterminator="\n"
    )


def test_source_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "features.csv"
    _write_feature_csv(source, _windows())
    with pytest.raises(ValueError, match="SHA-256"):
        load_participant_metadata(source, "0" * 64)
    participants, summary = load_participant_metadata(source, file_sha256(source))
    assert len(participants) == 12
    assert summary["feature_count"] == 65


def test_missing_class_and_duplicate_window_are_rejected() -> None:
    windows = _windows()
    missing = windows.loc[~(
        (windows.participant_key == "exp2_sub-01")
        & (windows.condition == "distracted_dual_task")
    )]
    with pytest.raises(ValueError, match="eksik sınıf"):
        summarize_window_metadata(missing)
    duplicate = pd.concat([windows, windows.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate window_id"):
        summarize_window_metadata(duplicate)


def test_manifest_rejects_absolute_user_path() -> None:
    _, outer, _, _ = _protocol(_windows())
    outer.loc[0, "test_participant_key"] = r"C:\Users\Person\secret"
    with pytest.raises(ValueError, match="mutlak kullanıcı yolu"):
        manifest_bytes(outer, OUTER_COLUMNS)
