"""Invalid pencere teşhisinin saf sınıflandırma ve eşleme testleri."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from bbbd_eeg.full_feature_extraction import file_sha256
from bbbd_eeg.invalid_window_diagnostics import (
    assert_portable_payload,
    classify_low_power_window,
    diagnose_before_after_car,
    find_paired_condition_record,
    group_consecutive_invalid_windows,
    select_neighbor_indices,
)


def _row(index: int, recording: str = "record-1") -> dict[str, object]:
    return {
        "recording_key": recording,
        "window_index": index,
        "start_seconds": index * 2.0,
        "stop_seconds": index * 2.0 + 4.0,
    }


def test_consecutive_invalid_block_grouping() -> None:
    blocks = group_consecutive_invalid_windows(
        [_row(4), _row(2), _row(3), _row(8), _row(1, "record-2")]
    )
    assert [(block.recording_key, block.window_indices) for block in blocks] == [
        ("record-1", (2, 3, 4)),
        ("record-1", (8,)),
        ("record-2", (1,)),
    ]


def test_neighbor_selection_skips_invalid_windows() -> None:
    block = group_consecutive_invalid_windows([_row(3), _row(4)])[0]
    assert select_neighbor_indices(block, 8, {1, 3, 4, 6}) == {
        "before": [0, 2],
        "after": [5, 7],
    }


def test_near_zero_before_car_classification() -> None:
    powers = {region: 0.0 for region in ("frontal", "central", "temporal", "parietal", "occipital")}
    assert classify_low_power_window(
        pre_car_total_power=1e-40,
        post_car_region_powers=powers,
        pre_car_exact_zero_ratio=0.0,
        epsilon=1e-30,
    ) == "near_zero_before_car"


def test_common_mode_cancelled_by_car_classification() -> None:
    powers = {region: 0.0 for region in ("frontal", "central", "temporal", "parietal", "occipital")}
    assert classify_low_power_window(
        pre_car_total_power=1e-8,
        post_car_region_powers=powers,
        pre_car_exact_zero_ratio=0.0,
        epsilon=1e-30,
    ) == "common_mode_cancelled_by_car"


def test_signal_dropout_classification_has_priority() -> None:
    powers = {region: 0.0 for region in ("frontal", "central", "temporal", "parietal", "occipital")}
    assert classify_low_power_window(
        pre_car_total_power=0.0,
        post_car_region_powers=powers,
        pre_car_exact_zero_ratio=1.0,
        epsilon=1e-30,
    ) == "signal_dropout"


def test_real_common_mode_array_is_detected_without_changing_epsilon() -> None:
    settings = {
        "nperseg": 256, "noverlap": 128, "nfft": 256, "window": "hann",
        "detrend": "constant", "scaling": "density", "average": "mean",
    }
    original = deepcopy(settings)
    channels = ["Fz", "Cz", "T7", "Pz", "Oz"]
    regions = {
        "frontal": ["Fz"], "central": ["Cz"], "temporal": ["T7"],
        "parietal": ["Pz"], "occipital": ["Oz"],
    }
    time = np.arange(512) / 128
    common = 1e-5 * np.sin(2 * np.pi * 10 * time)
    data = np.tile(common, (5, 1))
    result = diagnose_before_after_car(
        data, channels, regions, 128, settings, epsilon=1e-30
    )
    assert result["diagnosis"] == "common_mode_cancelled_by_car"
    assert result["before_car"]["total_4_30_power"] > 1e-30
    assert max(result["after_car"]["region_4_30_powers"].values()) <= 1e-30
    assert settings == original


def test_paired_condition_record_lookup() -> None:
    attentive = {
        "experiment": 3, "participant_key": "exp3_sub-15", "task": "stim02",
        "condition": "attentive", "recording_key": "attentive-record",
    }
    distracted = dict(
        attentive, condition="distracted_dual_task", recording_key="distracted-record"
    )
    assert find_paired_condition_record(attentive, [attentive, distracted]) == distracted


def test_diagnostic_helpers_do_not_change_partial_or_checkpoint(tmp_path: Path) -> None:
    partial = tmp_path / "features.csv.partial"
    checkpoint = tmp_path / "features_checkpoint.json"
    partial.write_text("window_id,value\nw1,1\n", encoding="utf-8")
    checkpoint.write_text('{"status":"in_progress"}\n', encoding="utf-8")
    before = {path: file_sha256(path) for path in (partial, checkpoint)}
    group_consecutive_invalid_windows([_row(1), _row(2)])
    assert {path: file_sha256(path) for path in (partial, checkpoint)} == before


def test_absolute_path_leak_is_rejected() -> None:
    with pytest.raises(ValueError, match="mutlak yol"):
        assert_portable_payload({"recording_key": r"C:\Users\Person\record.bdf"})
