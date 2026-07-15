"""Örtüşme güvenli koşullar arası eşli pencere dışlama testleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from bbbd_eeg.full_feature_extraction import file_sha256
from bbbd_eeg.window_exclusions import (
    POLICY_NAME,
    build_paired_overlap_safe_exclusions,
    enrich_exclusion_summary,
    exclusion_csv_bytes,
    intervals_overlap,
)


def _plan(window_count: int = 4) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition, session in (
        ("attentive", "ses-01"),
        ("distracted_dual_task", "ses-02"),
    ):
        recording = f"experiment-3|sub-01|task-stim01|{session}"
        for index in range(window_count):
            start = index * 256
            rows.append(
                {
                    "window_id": f"{condition}-{index}",
                    "recording_key": recording,
                    "participant_key": "exp3_sub-01",
                    "experiment": 3,
                    "subject_id": "sub-01",
                    "session": session,
                    "condition": condition,
                    "task": "stim01",
                    "window_index": index,
                    "start_sample": start,
                    "stop_sample": start + 512,
                    "start_seconds": index * 2.0,
                    "stop_seconds": index * 2.0 + 4.0,
                }
            )
    return rows


def _source(plan: list[dict[str, object]], condition: str, index: int) -> dict[str, object]:
    row = next(
        item for item in plan
        if item["condition"] == condition and item["window_index"] == index
    )
    return {
        "recording_key": row["recording_key"],
        "window_index": row["window_index"],
        "start_sample": row["start_sample"],
        "stop_sample": row["stop_sample"],
    }


def test_half_open_interval_intersection() -> None:
    assert intervals_overlap(0, 512, 256, 768)
    assert not intervals_overlap(0, 512, 512, 1024)
    assert intervals_overlap(256, 768, 0, 512)


def test_source_overlap_and_paired_counterpart_exclusion() -> None:
    plan = _plan()
    rows, summary = build_paired_overlap_safe_exclusions(
        plan, [_source(plan, "attentive", 1)]
    )
    by_id = {row["window_id"]: row for row in rows}
    assert set(by_id) == {
        "attentive-0", "attentive-1", "attentive-2",
        "distracted_dual_task-0", "distracted_dual_task-1",
        "distracted_dual_task-2",
    }
    assert by_id["attentive-1"]["is_source_invalid"] is True
    assert by_id["attentive-0"]["overlaps_source_invalid"] is True
    assert by_id["distracted_dual_task-1"]["is_paired_counterpart"] is True
    assert "attentive-3" not in by_id
    assert summary == {
        "exclusion_policy": POLICY_NAME,
        "source_invalid_count": 1,
        "source_invalid_unique_paired_group_count": 1,
        "overlap_added_unique_window_count": 2,
        "paired_counterpart_added_unique_window_count": 3,
        "total_unique_excluded_window_count": 6,
    }


def test_reasons_merge_without_duplicate_windows() -> None:
    plan = _plan()
    rows, _ = build_paired_overlap_safe_exclusions(
        plan,
        [
            _source(plan, "attentive", 1),
            _source(plan, "attentive", 2),
            _source(plan, "distracted_dual_task", 2),
        ],
    )
    assert len(rows) == len({row["window_id"] for row in rows})
    merged = next(row for row in rows if row["window_id"] == "attentive-1")
    assert merged["exclusion_reasons"] == (
        "near_zero_processed_signal;overlaps_near_zero_processed_signal;"
        "paired_condition_counterpart"
    )
    assert merged["source_invalid_window_ids"].split(";") == sorted(
        merged["source_invalid_window_ids"].split(";")
    )


def test_class_balance_and_final_balance_are_preserved() -> None:
    plan = _plan(6)
    rows, base = build_paired_overlap_safe_exclusions(
        plan, [_source(plan, "attentive", 2)]
    )
    summary = enrich_exclusion_summary(base, plan, rows)
    assert summary["condition_exclusion_counts"] == {
        "attentive": 3, "distracted_dual_task": 3
    }
    assert summary["final_condition_counts"] == {
        "attentive": 3, "distracted_dual_task": 3
    }
    assert summary["final_participant_count"] == 1


def test_manifest_serialization_is_deterministic() -> None:
    plan = _plan()
    rows, _ = build_paired_overlap_safe_exclusions(
        list(reversed(plan)), [_source(plan, "attentive", 1)]
    )
    first = exclusion_csv_bytes(rows)
    second_rows, _ = build_paired_overlap_safe_exclusions(
        plan, [_source(plan, "attentive", 1)]
    )
    assert first == exclusion_csv_bytes(second_rows)
    assert b"C:\\Users\\" not in first


def test_missing_counterpart_fails_loudly() -> None:
    plan = [row for row in _plan() if row["condition"] == "attentive"]
    with pytest.raises(ValueError, match="Karşı koşul penceresi bulunamadı"):
        build_paired_overlap_safe_exclusions(
            plan, [_source(plan, "attentive", 1)]
        )


def test_partial_and_checkpoint_remain_unchanged(tmp_path: Path) -> None:
    partial = tmp_path / "features.csv.partial"
    checkpoint = tmp_path / "features_checkpoint.json"
    partial.write_text("immutable partial\n", encoding="utf-8")
    checkpoint.write_text('{"immutable":true}\n', encoding="utf-8")
    before = {path: file_sha256(path) for path in (partial, checkpoint)}
    plan = _plan()
    build_paired_overlap_safe_exclusions(plan, [_source(plan, "attentive", 1)])
    assert {path: file_sha256(path) for path in (partial, checkpoint)} == before
