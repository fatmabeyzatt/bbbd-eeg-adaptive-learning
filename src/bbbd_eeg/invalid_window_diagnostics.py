"""Düşük güçlü EEG pencereleri için salt-okunur bilimsel teşhis araçları."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from statistics import median
from typing import Any, Iterable

import numpy as np
from scipy.integrate import trapezoid

from bbbd_eeg.feature_extraction import (
    REGION_ORDER,
    aggregate_region_psd,
    compute_channel_welch_psd,
)
from bbbd_eeg.preprocessing import apply_common_average_reference


WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True)
class InvalidBlock:
    recording_key: str
    block_index: int
    window_indices: tuple[int, ...]
    first_start_seconds: float
    last_stop_seconds: float


def group_consecutive_invalid_windows(rows: Iterable[dict[str, Any]]) -> list[InvalidBlock]:
    """Invalid pencereleri kayıt ve ardışık window_index bloklarına ayırır."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["recording_key"]), []).append(row)
    blocks: list[InvalidBlock] = []
    for recording_key in sorted(grouped):
        ordered = sorted(grouped[recording_key], key=lambda row: int(row["window_index"]))
        if len({int(row["window_index"]) for row in ordered}) != len(ordered):
            raise ValueError(f"Duplicate invalid window_index: {recording_key}")
        current: list[dict[str, Any]] = []
        block_index = 0
        for row in ordered:
            if current and int(row["window_index"]) != int(current[-1]["window_index"]) + 1:
                blocks.append(_make_block(recording_key, block_index, current))
                block_index += 1
                current = []
            current.append(row)
        if current:
            blocks.append(_make_block(recording_key, block_index, current))
    return blocks


def _make_block(
    recording_key: str, block_index: int, rows: list[dict[str, Any]]
) -> InvalidBlock:
    return InvalidBlock(
        recording_key=recording_key,
        block_index=block_index,
        window_indices=tuple(int(row["window_index"]) for row in rows),
        first_start_seconds=float(rows[0]["start_seconds"]),
        last_stop_seconds=float(rows[-1]["stop_seconds"]),
    )


def select_neighbor_indices(
    block: InvalidBlock,
    total_window_count: int,
    invalid_indices: set[int],
    maximum_each_side: int = 2,
) -> dict[str, list[int]]:
    """Bloktan önce/sonra en yakın en fazla iki geçerli pencereyi seçer."""
    if total_window_count < 0 or maximum_each_side < 0:
        raise ValueError("Pencere ve komşu sayıları negatif olamaz.")
    first, last = block.window_indices[0], block.window_indices[-1]
    before: list[int] = []
    index = first - 1
    while index >= 0 and len(before) < maximum_each_side:
        if index not in invalid_indices:
            before.append(index)
        index -= 1
    before.reverse()
    after: list[int] = []
    index = last + 1
    while index < total_window_count and len(after) < maximum_each_side:
        if index not in invalid_indices:
            after.append(index)
        index += 1
    return {"before": before, "after": after}


def classify_low_power_window(
    *,
    pre_car_total_power: float,
    post_car_region_powers: dict[str, float],
    pre_car_exact_zero_ratio: float,
    epsilon: float,
    dropout_ratio: float = 0.95,
) -> str:
    """Epsilon politikasını değiştirmeden düşük güç mekanizmasını sınıflandırır."""
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("Epsilon pozitif ve sonlu olmalıdır.")
    if not 0 <= pre_car_exact_zero_ratio <= 1:
        raise ValueError("Exact-zero oranı 0–1 aralığında olmalıdır.")
    if set(post_car_region_powers) != set(REGION_ORDER):
        raise ValueError("Beş bölgenin CAR sonrası güçleri gereklidir.")
    low_regions = [value <= epsilon for value in post_car_region_powers.values()]
    if pre_car_exact_zero_ratio >= dropout_ratio:
        return "signal_dropout"
    if pre_car_total_power <= epsilon:
        return "near_zero_before_car"
    if all(low_regions):
        return "common_mode_cancelled_by_car"
    if any(low_regions):
        return "regional_low_power"
    return "unresolved_low_power"


def find_paired_condition_record(
    record: dict[str, Any], records: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    """Aynı deney+participant+task içindeki karşı koşul kaydını bulur."""
    matches = [
        candidate
        for candidate in records
        if int(candidate["experiment"]) == int(record["experiment"])
        and candidate["participant_key"] == record["participant_key"]
        and candidate["task"] == record["task"]
        and candidate["condition"] != record["condition"]
    ]
    if len(matches) > 1:
        raise ValueError(f"Birden fazla karşı koşul kaydı: {record['recording_key']}")
    return matches[0] if matches else None


def _integrated_power(frequencies: np.ndarray, spectrum: np.ndarray) -> float:
    mask = (frequencies >= 4.0) & (frequencies <= 30.0)
    if np.count_nonzero(mask) < 2:
        raise ValueError("4–30 Hz gücü için yetersiz frekans noktası.")
    return float(trapezoid(spectrum[mask], frequencies[mask]))


def calculate_signal_metrics(
    data: np.ndarray,
    channel_names: list[str],
    regions: dict[str, list[str]],
    sampling_rate: float,
    welch_settings: dict[str, Any],
) -> dict[str, Any]:
    """Tek 64×512 pencerenin genlik, benzerlik ve 4–30 Hz güç ölçülerini çıkarır."""
    array = np.asarray(data, dtype=float)
    if array.ndim != 2 or array.shape[0] != len(channel_names):
        raise ValueError("Sinyal matrisi channels × samples biçiminde olmalıdır.")
    finite = np.isfinite(array)
    nonfinite_count = int(array.size - np.count_nonzero(finite))
    if nonfinite_count:
        return {
            "exact_zero_ratio": float(np.count_nonzero(array == 0) / array.size),
            "nonfinite_count": nonfinite_count,
            "all_values_finite": False,
        }
    variances = np.var(array, axis=1)
    peak_to_peak = np.ptp(array, axis=1)
    rms_by_channel = np.sqrt(np.mean(np.square(array), axis=1))
    positive_variance = variances > 0
    correlation_median: float | None = None
    correlation_maximum: float | None = None
    if np.count_nonzero(positive_variance) >= 2:
        correlations = np.corrcoef(array[positive_variance])
        upper = np.abs(correlations[np.triu_indices_from(correlations, k=1)])
        upper = upper[np.isfinite(upper)]
        if upper.size:
            correlation_median = float(np.median(upper))
            correlation_maximum = float(np.max(upper))
    welch = compute_channel_welch_psd(array, sampling_rate, welch_settings)
    regional_psd = aggregate_region_psd(welch.values, channel_names, regions)
    region_powers = {
        region: _integrated_power(welch.frequencies_hz, regional_psd[region])
        for region in REGION_ORDER
    }
    total_power = _integrated_power(welch.frequencies_hz, welch.values.mean(axis=0))
    return {
        "exact_zero_ratio": float(np.count_nonzero(array == 0) / array.size),
        "nonfinite_count": 0,
        "all_values_finite": True,
        "channel_variance": variances.tolist(),
        "channel_peak_to_peak": peak_to_peak.tolist(),
        "channel_rms": rms_by_channel.tolist(),
        "rms": float(np.sqrt(np.mean(np.square(array)))),
        "maximum_absolute_amplitude": float(np.max(np.abs(array))),
        "total_4_30_power": total_power,
        "region_4_30_powers": region_powers,
        "zero_variance_channel_count": int(np.count_nonzero(variances == 0)),
        "matrix_rank": int(np.linalg.matrix_rank(array)),
        "median_absolute_channel_correlation": correlation_median,
        "maximum_absolute_channel_correlation": correlation_maximum,
        "all_channels_exactly_identical": bool(np.all(array == array[0])),
        "all_channels_nearly_identical": bool(
            np.allclose(array, array[0][None, :], rtol=1e-6, atol=1e-12)
        ),
    }


def diagnose_before_after_car(
    data: np.ndarray,
    channel_names: list[str],
    regions: dict[str, list[str]],
    sampling_rate: float,
    welch_settings: dict[str, Any],
    epsilon: float,
) -> dict[str, Any]:
    before = calculate_signal_metrics(
        data, channel_names, regions, sampling_rate, welch_settings
    )
    after_data = apply_common_average_reference(data)
    after = calculate_signal_metrics(
        after_data, channel_names, regions, sampling_rate, welch_settings
    )
    diagnosis = classify_low_power_window(
        pre_car_total_power=float(before["total_4_30_power"]),
        post_car_region_powers=after["region_4_30_powers"],
        pre_car_exact_zero_ratio=float(before["exact_zero_ratio"]),
        epsilon=epsilon,
    )
    return {"before_car": before, "after_car": after, "diagnosis": diagnosis}


def power_summary(values: Iterable[float]) -> dict[str, float | None]:
    array = np.asarray(list(values), dtype=float)
    if not array.size:
        return {"minimum": None, "median": None, "maximum": None}
    return {
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "maximum": float(np.max(array)),
    }


def recording_invalid_summary(
    record: dict[str, Any], invalid_rows: list[dict[str, Any]], total_windows: int,
    blocks: list[InvalidBlock],
) -> dict[str, Any]:
    ordered = sorted(invalid_rows, key=lambda row: int(row["window_index"]))
    count = len(ordered)
    return {
        "recording_key": record["recording_key"],
        "participant_key": record["participant_key"],
        "condition": record["condition"],
        "task": record["task"],
        "total_window_count": total_windows,
        "invalid_window_count": count,
        "invalid_fraction": count / total_windows if total_windows else 0.0,
        "first_invalid_start_seconds": float(ordered[0]["start_seconds"]) if ordered else None,
        "last_invalid_stop_seconds": float(ordered[-1]["stop_seconds"]) if ordered else None,
        "consecutive_invalid_block_count": len(blocks),
    }


def balanced_exclusion_counts(
    invalid_rows: Iterable[dict[str, Any]],
    paired_keys: dict[tuple[str, int], tuple[str, str] | None],
    original_class_counts: dict[str, int],
) -> dict[str, Any]:
    """Invalid+karşı pencere eşli dışlamasının sınıf başına benzersiz etkisini hesaplar."""
    removals: dict[str, set[tuple[str, int]]] = {
        condition: set() for condition in original_class_counts
    }
    missing_pairs = 0
    for row in invalid_rows:
        own = (str(row["recording_key"]), int(row["window_index"]))
        removals[str(row["condition"])].add(own)
        pair = paired_keys.get(own)
        if pair is None:
            missing_pairs += 1
            continue
        paired_recording_key, paired_condition = pair
        removals[paired_condition].add((paired_recording_key, int(row["window_index"])))
    removed = {condition: len(keys) for condition, keys in removals.items()}
    remaining = {
        condition: original_class_counts[condition] - removed.get(condition, 0)
        for condition in original_class_counts
    }
    return {
        "removed_unique_windows_by_condition": removed,
        "remaining_windows_by_condition": remaining,
        "balanced_after_exclusion": len(set(remaining.values())) == 1,
        "missing_paired_window_count": missing_pairs,
    }


def assert_portable_payload(payload: Any) -> None:
    """JSON/CSV payload içinde mutlak POSIX veya Windows yolu bulunmasını reddeder."""
    if isinstance(payload, dict):
        for value in payload.values():
            assert_portable_payload(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            assert_portable_payload(value)
    elif isinstance(payload, str):
        if payload.startswith("/") or WINDOWS_ABSOLUTE_PATH.match(payload):
            raise ValueError("Teşhis çıktısına mutlak yol yazılamaz.")


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
