"""Deterministik, tam ve bellek güvenli EEG pencereleme testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bbbd_eeg.windowing import (
    calculate_window_bounds,
    deterministic_window_id,
    iter_window_bounds,
    iter_window_metadata,
    read_referenced_window,
    seconds_to_samples,
)


SETTINGS = {
    "sampling_rate": 128,
    "window_length_seconds": 4,
    "window_step_seconds": 2,
    "window_length_samples": 512,
    "window_step_samples": 256,
    "allow_partial_windows": False,
    "edge_trim_seconds": 0,
    "reference_mode": "common_average_reference",
    "expected_channels": 64,
}
RECORDING = {
    "recording_key": "experiment-2|sub-01|task-stim01|ses-01",
    "participant_key": "exp2_sub-01",
    "experiment": "2",
    "subject_id": "sub-01",
    "session": "ses-01",
    "condition": "attentive",
    "task": "stim01",
}


@pytest.mark.parametrize(
    ("n_samples", "expected"),
    [
        (512, [(0, 512)]),
        (511, []),
        (768, [(0, 512), (256, 768)]),
    ],
)
def test_complete_window_counts(n_samples: int, expected: list[tuple[int, int]]) -> None:
    assert list(iter_window_bounds(n_samples, 512, 256)) == expected


def test_stop_is_exclusive_and_step_is_256_samples() -> None:
    bounds = list(iter_window_bounds(1024, 512, 256))
    assert bounds == [(0, 512), (256, 768), (512, 1024)]
    assert all(right[0] - left[0] == 256 for left, right in zip(bounds, bounds[1:]))
    assert bounds[-1][1] == 1024


def test_partial_final_window_is_dropped_and_bounds_never_exceed_recording() -> None:
    bounds = list(iter_window_bounds(1000, 512, 256))
    assert bounds == [(0, 512), (256, 768)]
    assert all(0 <= start < stop <= 1000 for start, stop in bounds)


def test_edge_trim_seconds_is_supported() -> None:
    assert calculate_window_bounds(1024, 128, 4, 2, edge_trim_seconds=1) == [
        (128, 640),
        (384, 896),
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        (-1, 128, 4, 2),
        (512, 0, 4, 2),
        (512, -128, 4, 2),
        (512, 128, -4, 2),
    ],
)
def test_invalid_lengths_and_sampling_rate_are_rejected(arguments: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError):
        calculate_window_bounds(*arguments)


def test_seconds_to_samples_matches_project_settings() -> None:
    assert seconds_to_samples(4, 128) == 512
    assert seconds_to_samples(2, 128) == 256


def test_window_id_is_deterministic_and_source_path_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    first = deterministic_window_id(RECORDING["recording_key"], 0, 0, 512)
    monkeypatch.chdir(Path(__file__).parent)
    second = deterministic_window_id(RECORDING["recording_key"], 0, 0, 512)
    assert first == second
    assert first.startswith("window-")


def test_window_metadata_contains_participant_key_and_expected_boundaries() -> None:
    rows = list(iter_window_metadata(RECORDING, 768, SETTINGS))
    assert [row["participant_key"] for row in rows] == ["exp2_sub-01"] * 2
    assert rows[0]["start_seconds"] == 0
    assert rows[0]["stop_seconds"] == 4
    assert rows[1]["window_index"] == 1


class FakeRaw:
    preload = False
    n_times = 512

    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.calls: list[tuple[int, int]] = []

    def get_data(self, *, picks: list[int], start: int, stop: int) -> np.ndarray:
        self.calls.append((start, stop))
        return self.data[picks, start:stop]


def test_single_window_read_applies_car_and_preserves_shape() -> None:
    data = np.arange(64 * 512, dtype=float).reshape(64, 512)
    raw = FakeRaw(data)
    result = read_referenced_window(
        raw,
        0,
        512,
        list(range(64)),
        expected_channels=64,
        expected_samples=512,
        reference_mode="common_average_reference",
    )
    assert raw.calls == [(0, 512)]
    assert result.shape == (64, 512)
    np.testing.assert_allclose(result.mean(axis=0), 0.0, atol=1e-11)


def test_preloaded_raw_is_rejected() -> None:
    raw = FakeRaw(np.zeros((64, 512)))
    raw.preload = True
    with pytest.raises(ValueError, match="preload=False"):
        read_referenced_window(
            raw, 0, 512, list(range(64)),
            expected_channels=64, expected_samples=512,
            reference_mode="common_average_reference",
        )
