"""Tam çıkarımdaki düşük güçlü pencereleri dosyalara dokunmadan teşhis et."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from bbbd_eeg.config import load_config
from bbbd_eeg.feature_extraction import REGION_ORDER, feature_names, load_channel_regions
from bbbd_eeg.full_feature_extraction import file_sha256, read_checkpoint, write_atomic_json
from bbbd_eeg.invalid_window_diagnostics import (
    InvalidBlock,
    assert_portable_payload,
    balanced_exclusion_counts,
    diagnose_before_after_car,
    find_paired_condition_record,
    group_consecutive_invalid_windows,
    json_cell,
    power_summary,
    recording_invalid_summary,
    select_neighbor_indices,
)
from bbbd_eeg.windowing import (
    calculate_window_bounds,
    load_eligible_window_records,
)


EXPECTED_REASON = (
    "total_4_30_power_below_epsilon:frontal,central,temporal,parietal,occipital"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="154 düşük güçlü BBBD penceresini teşhis et.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regions", default="configs/channel_regions.yaml")
    parser.add_argument("--manifest", default="data/metadata/eeg_manifest.csv")
    parser.add_argument("--qc", default="data/metadata/eeg_header_qc.csv")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--partial", default="outputs/features/features.csv.partial")
    parser.add_argument("--checkpoint", default="outputs/features/features_checkpoint.json")
    parser.add_argument(
        "--invalid", default="outputs/logs/feature_invalid_windows.csv.partial"
    )
    parser.add_argument(
        "--json-output", default="outputs/metrics/invalid_window_diagnostics.json"
    )
    parser.add_argument(
        "--details-output", default="outputs/metrics/invalid_window_details.csv"
    )
    parser.add_argument(
        "--figure-output", default="outputs/figures/invalid_window_diagnostics.png"
    )
    return parser


def _safe_path(record: dict[str, Any], raw_root: str | Path, field: str) -> Path:
    relative = PurePosixPath(record[field])
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Güvensiz BDF göreli yolu: {field}")
    return Path(raw_root) / f"experiment{record['experiment']}" / Path(*relative.parts)


class _ReadOnlyBdfCache:
    def __init__(
        self,
        raw_root: str | Path,
        windowing: dict[str, Any],
        regions: dict[str, list[str]],
        settings: dict[str, Any],
        epsilon: float,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.windowing = windowing
        self.regions = regions
        self.settings = settings
        self.epsilon = epsilon
        self.handles: dict[tuple[str, str], tuple[Any, list[int], list[str]]] = {}
        self.bounds: dict[str, list[tuple[int, int]]] = {}
        self.metrics: dict[tuple[str, int, str], dict[str, Any]] = {}

    def _open(
        self, record: dict[str, Any], source: str
    ) -> tuple[Any, list[int], list[str]]:
        key = (record["recording_key"], source)
        if key not in self.handles:
            field = "raw_bdf_relative_path" if source == "raw" else "processed_bdf_relative_path"
            raw = mne.io.read_raw_bdf(
                _safe_path(record, self.raw_root, field), preload=False, verbose="ERROR"
            )
            picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
            names = [raw.ch_names[index] for index in picks]
            self.handles[key] = (raw, picks, names)
        return self.handles[key]

    def window_bounds(self, record: dict[str, Any]) -> list[tuple[int, int]]:
        key = record["recording_key"]
        if key not in self.bounds:
            raw, _, _ = self._open(record, "processed")
            self.bounds[key] = calculate_window_bounds(
                int(raw.n_times),
                float(self.windowing["sampling_rate"]),
                float(self.windowing["window_length_seconds"]),
                float(self.windowing["window_step_seconds"]),
                edge_trim_seconds=float(self.windowing["edge_trim_seconds"]),
                allow_partial_windows=bool(self.windowing["allow_partial_windows"]),
            )
        return self.bounds[key]

    def diagnose(
        self, record: dict[str, Any], window_index: int, source: str = "processed"
    ) -> dict[str, Any]:
        cache_key = (record["recording_key"], window_index, source)
        if cache_key in self.metrics:
            return self.metrics[cache_key]
        raw, picks, names = self._open(record, source)
        bounds = self.window_bounds(record)
        if not 0 <= window_index < len(bounds):
            raise IndexError(f"Pencere kayıtta yok: {record['recording_key']}#{window_index}")
        start, stop = bounds[window_index]
        data = raw.get_data(picks=picks, start=start, stop=stop)
        expected_shape = (
            int(self.windowing["expected_channels"]),
            int(self.windowing["window_length_samples"]),
        )
        if data.shape != expected_shape:
            raise ValueError(f"Teşhis penceresi şekli geçersiz: {data.shape}")
        result = diagnose_before_after_car(
            data,
            names,
            self.regions,
            float(raw.info["sfreq"]),
            self.settings,
            self.epsilon,
        )
        result["header"] = {
            "sfreq": float(raw.info["sfreq"]),
            "eeg_channel_count": len(picks),
            "n_times": int(raw.n_times),
            "duration_seconds": int(raw.n_times) / float(raw.info["sfreq"]),
            "channel_names": names,
        }
        self.metrics[cache_key] = result
        return result

    def comparable(self, record: dict[str, Any]) -> tuple[bool, str]:
        processed, processed_picks, processed_names = self._open(record, "processed")
        raw, raw_picks, raw_names = self._open(record, "raw")
        comparable = (
            np.isclose(processed.info["sfreq"], raw.info["sfreq"], rtol=0, atol=1e-9)
            and len(processed_picks) == len(raw_picks)
            and int(processed.n_times) == int(raw.n_times)
            and processed_names == raw_names
        )
        return comparable, "time_comparable" if comparable else "not_time_comparable"

    def close(self) -> None:
        for raw, _, _ in self.handles.values():
            raw.close()


def _load_invalid(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 154:
        raise ValueError(f"154 invalid pencere beklenirken {len(rows)} bulundu.")
    subjects = Counter(row["participant_key"] for row in rows)
    if subjects != {"exp3_sub-15": 10, "exp3_sub-16": 144}:
        raise ValueError(f"Invalid katılımcı dağılımı beklenmiyor: {dict(subjects)}")
    if any(row["invalid_reason"] != EXPECTED_REASON for row in rows):
        raise ValueError("Beklenmeyen invalid pencere nedeni bulundu.")
    return sorted(rows, key=lambda row: (row["recording_key"], int(row["window_index"])))


def _verify_partial_header_and_count(path: str | Path) -> int:
    expected = list(
        (
            "window_id", "recording_key", "participant_key", "experiment", "subject_id",
            "session", "condition", "task", "window_index", "start_sample", "stop_sample",
            "start_seconds", "stop_seconds", "reference_mode", "feature_schema_version",
        )
    ) + feature_names()
    count = 0
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != expected:
            raise ValueError("Partial özellik CSV şeması beklenen 80 sütunla uyuşmuyor.")
        for _ in reader:
            count += 1
    return count


def _neighbor_payload(
    cache: _ReadOnlyBdfCache,
    record: dict[str, Any],
    indices: list[int],
    epsilon: float,
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for index in indices:
        metrics = cache.diagnose(record, index)
        after = metrics["after_car"]
        valid = all(value > epsilon for value in after["region_4_30_powers"].values())
        payload.append(
            {
                "window_index": index,
                "start_seconds": index * 2.0,
                "stop_seconds": index * 2.0 + 4.0,
                "valid": valid,
                "post_car_total_4_30_power": after["total_4_30_power"],
                "post_car_region_4_30_powers": after["region_4_30_powers"],
            }
        )
    return payload


def _plot(details: list[dict[str, Any]], blocks: list[dict[str, Any]], path: str | Path, epsilon: float) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 1, figsize=(14, 13))
    recording_keys = sorted({row["recording_key"] for row in details})
    y_by_key = {key: index for index, key in enumerate(recording_keys)}
    for block in blocks:
        axes[0].barh(
            y_by_key[block["recording_key"]],
            block["last_stop_seconds"] - block["first_start_seconds"],
            left=block["first_start_seconds"], height=0.6, color="#C00000",
        )
    axes[0].set_yticks(range(len(recording_keys)), recording_keys, fontsize=7)
    axes[0].set_xlabel("Kayıt zamanı (s)")
    axes[0].set_title("Ardışık invalid pencere blokları")

    indices = np.arange(len(details))
    pre = np.asarray([row["pre_car_total_4_30_power"] for row in details])
    post = np.asarray([row["post_car_total_4_30_power"] for row in details])
    floor = np.finfo(float).tiny
    axes[1].scatter(indices, np.maximum(pre, floor), s=12, label="işlenmiş CAR öncesi")
    axes[1].scatter(indices, np.maximum(post, floor), s=12, label="işlenmiş CAR sonrası")
    axes[1].axhline(epsilon, color="black", linestyle="--", label="epsilon")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Invalid pencere sırası")
    axes[1].set_ylabel("4–30 Hz güç (V²)")
    axes[1].set_title("CAR öncesi/sonrası güç")
    axes[1].legend()

    raw_pre = np.asarray([
        row["raw_pre_car_total_4_30_power"]
        if row["raw_pre_car_total_4_30_power"] is not None else np.nan
        for row in details
    ])
    neighbor = [
        item["post_car_total_4_30_power"]
        for row in details
        for side in (row["neighbor_before"], row["neighbor_after"])
        for item in side
    ]
    axes[2].scatter(indices, np.maximum(pre, floor), s=12, label="işlenmiş pre-CAR")
    if np.isfinite(raw_pre).any():
        axes[2].scatter(indices, np.maximum(raw_pre, floor), s=12, label="ham pre-CAR")
    if neighbor:
        axes[2].scatter(
            np.linspace(0, max(1, len(details) - 1), len(neighbor)),
            np.maximum(neighbor, floor), s=8, alpha=0.5, label="komşu geçerli post-CAR",
        )
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Pencere sırası")
    axes[2].set_ylabel("4–30 Hz güç (V²)")
    axes[2].set_title("Ham/işlenmiş ve komşu pencere karşılaştırması")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180, metadata={"Software": "bbbd_eeg"})
    plt.close(figure)


def run(args: argparse.Namespace) -> dict[str, Any]:
    protected = [Path(args.partial), Path(args.checkpoint)]
    before_hashes = {path.name: file_sha256(path) for path in protected}
    config_hash_before = file_sha256(args.config)
    config = load_config(args.config)
    epsilon = float(config["feature_extraction"]["epsilon"])
    windowing = config["windowing"]
    regions = load_channel_regions(args.regions)
    checkpoint = read_checkpoint(args.checkpoint)
    if int(checkpoint.get("completed_record_count", -1)) != 588:
        raise ValueError("Teşhis için 588 kayıtlık checkpoint gerekir.")
    if int(checkpoint.get("unique_window_count", -1)) != 81_532:
        raise ValueError("Teşhis için 81.532 pencerelik checkpoint gerekir.")
    partial_valid_rows = _verify_partial_header_and_count(args.partial)
    invalid_rows = _load_invalid(args.invalid)
    records = load_eligible_window_records(args.manifest, args.qc)
    by_key = {record["recording_key"]: record for record in records}
    invalid_by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in invalid_rows:
        invalid_by_record[row["recording_key"]].append(row)
    blocks = group_consecutive_invalid_windows(invalid_rows)
    blocks_by_record: dict[str, list[InvalidBlock]] = defaultdict(list)
    block_by_window: dict[tuple[str, int], InvalidBlock] = {}
    for block in blocks:
        blocks_by_record[block.recording_key].append(block)
        for index in block.window_indices:
            block_by_window[(block.recording_key, index)] = block

    cache = _ReadOnlyBdfCache(
        args.raw_root, windowing, regions, config["feature_extraction"], epsilon
    )
    details: list[dict[str, Any]] = []
    block_payloads: list[dict[str, Any]] = []
    paired_keys: dict[tuple[str, int], tuple[str, str] | None] = {}
    try:
        neighbor_by_block: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
        for block in blocks:
            record = by_key[block.recording_key]
            bounds = cache.window_bounds(record)
            invalid_indices = {
                int(row["window_index"]) for row in invalid_by_record[block.recording_key]
            }
            selected = select_neighbor_indices(block, len(bounds), invalid_indices)
            neighbor_by_block[(block.recording_key, block.block_index)] = {
                side: _neighbor_payload(cache, record, indices, epsilon)
                for side, indices in selected.items()
            }
            block_payloads.append(
                {
                    "recording_key": block.recording_key,
                    "block_index": block.block_index,
                    "window_indices": list(block.window_indices),
                    "invalid_window_count": len(block.window_indices),
                    "first_start_seconds": block.first_start_seconds,
                    "last_stop_seconds": block.last_stop_seconds,
                    "neighbors": neighbor_by_block[(block.recording_key, block.block_index)],
                }
            )

        for invalid in invalid_rows:
            record = by_key[invalid["recording_key"]]
            index = int(invalid["window_index"])
            processed = cache.diagnose(record, index)
            comparable, comparison_status = cache.comparable(record)
            raw_metrics = cache.diagnose(record, index, "raw") if comparable else None
            paired_record = find_paired_condition_record(record, records)
            paired_metrics: dict[str, Any] | None = None
            paired_exists = False
            paired_valid: bool | None = None
            if paired_record is not None and index < len(cache.window_bounds(paired_record)):
                paired_exists = True
                paired_metrics = cache.diagnose(paired_record, index)
                paired_valid = all(
                    value > epsilon
                    for value in paired_metrics["after_car"]["region_4_30_powers"].values()
                )
                paired_keys[(record["recording_key"], index)] = (
                    paired_record["recording_key"], paired_record["condition"]
                )
            else:
                paired_keys[(record["recording_key"], index)] = None
            block = block_by_window[(record["recording_key"], index)]
            neighbors = neighbor_by_block[(block.recording_key, block.block_index)]
            before = processed["before_car"]
            after = processed["after_car"]
            detail = {
                "recording_key": record["recording_key"],
                "participant_key": record["participant_key"],
                "condition": record["condition"],
                "task": record["task"],
                "window_index": index,
                "start_sample": int(invalid["start_sample"]),
                "stop_sample": int(invalid["stop_sample"]),
                "start_seconds": float(invalid["start_seconds"]),
                "stop_seconds": float(invalid["stop_seconds"]),
                "block_index": block.block_index,
                "diagnosis": processed["diagnosis"],
                "epsilon": epsilon,
                "pre_car_exact_zero_ratio": before["exact_zero_ratio"],
                "post_car_exact_zero_ratio": after["exact_zero_ratio"],
                "pre_car_nonfinite_count": before["nonfinite_count"],
                "post_car_nonfinite_count": after["nonfinite_count"],
                "pre_car_total_4_30_power": before["total_4_30_power"],
                "post_car_total_4_30_power": after["total_4_30_power"],
                "pre_car_power_to_epsilon_ratio": before["total_4_30_power"] / epsilon,
                "post_car_power_to_epsilon_ratio": after["total_4_30_power"] / epsilon,
                "pre_car_region_4_30_powers": before["region_4_30_powers"],
                "post_car_region_4_30_powers": after["region_4_30_powers"],
                "pre_car_channel_variance": before["channel_variance"],
                "post_car_channel_variance": after["channel_variance"],
                "pre_car_channel_peak_to_peak": before["channel_peak_to_peak"],
                "post_car_channel_peak_to_peak": after["channel_peak_to_peak"],
                "pre_car_channel_rms": before["channel_rms"],
                "post_car_channel_rms": after["channel_rms"],
                "pre_car_rms": before["rms"],
                "post_car_rms": after["rms"],
                "pre_car_maximum_absolute_amplitude": before["maximum_absolute_amplitude"],
                "post_car_maximum_absolute_amplitude": after["maximum_absolute_amplitude"],
                "pre_car_zero_variance_channel_count": before["zero_variance_channel_count"],
                "post_car_zero_variance_channel_count": after["zero_variance_channel_count"],
                "pre_car_matrix_rank": before["matrix_rank"],
                "post_car_matrix_rank": after["matrix_rank"],
                "pre_car_median_absolute_channel_correlation": before["median_absolute_channel_correlation"],
                "post_car_median_absolute_channel_correlation": after["median_absolute_channel_correlation"],
                "pre_car_maximum_absolute_channel_correlation": before["maximum_absolute_channel_correlation"],
                "post_car_maximum_absolute_channel_correlation": after["maximum_absolute_channel_correlation"],
                "pre_car_all_channels_exactly_identical": before["all_channels_exactly_identical"],
                "post_car_all_channels_exactly_identical": after["all_channels_exactly_identical"],
                "pre_car_all_channels_nearly_identical": before["all_channels_nearly_identical"],
                "post_car_all_channels_nearly_identical": after["all_channels_nearly_identical"],
                "raw_comparison_status": comparison_status,
                "processed_sfreq": processed["header"]["sfreq"],
                "processed_eeg_channel_count": processed["header"]["eeg_channel_count"],
                "processed_n_times": processed["header"]["n_times"],
                "processed_duration_seconds": processed["header"]["duration_seconds"],
                "raw_sfreq": raw_metrics["header"]["sfreq"] if raw_metrics else None,
                "raw_eeg_channel_count": (
                    raw_metrics["header"]["eeg_channel_count"] if raw_metrics else None
                ),
                "raw_n_times": raw_metrics["header"]["n_times"] if raw_metrics else None,
                "raw_duration_seconds": (
                    raw_metrics["header"]["duration_seconds"] if raw_metrics else None
                ),
                "raw_pre_car_total_4_30_power": (
                    raw_metrics["before_car"]["total_4_30_power"] if raw_metrics else None
                ),
                "raw_post_car_total_4_30_power": (
                    raw_metrics["after_car"]["total_4_30_power"] if raw_metrics else None
                ),
                "raw_diagnosis": raw_metrics["diagnosis"] if raw_metrics else None,
                "paired_recording_key": paired_record["recording_key"] if paired_record else None,
                "paired_condition": paired_record["condition"] if paired_record else None,
                "paired_window_exists": paired_exists,
                "paired_window_valid": paired_valid,
                "paired_post_car_total_4_30_power": (
                    paired_metrics["after_car"]["total_4_30_power"] if paired_metrics else None
                ),
                "neighbor_before": neighbors["before"],
                "neighbor_after": neighbors["after"],
            }
            details.append(detail)
    finally:
        cache.close()

    recording_summaries = []
    for key in sorted(invalid_by_record):
        record = by_key[key]
        recording_summaries.append(
            recording_invalid_summary(
                record,
                invalid_by_record[key],
                len(cache.bounds[key]),
                blocks_by_record[key],
            )
        )
    invalid_post_powers = [row["post_car_total_4_30_power"] for row in details]
    invalid_pre_powers = [row["pre_car_total_4_30_power"] for row in details]
    neighbor_powers = [
        item["post_car_total_4_30_power"]
        for block in block_payloads
        for side in (block["neighbors"]["before"], block["neighbors"]["after"])
        for item in side
    ]
    raw_pre_powers = [
        row["raw_pre_car_total_4_30_power"]
        for row in details if row["raw_pre_car_total_4_30_power"] is not None
    ]
    raw_post_powers = [
        row["raw_post_car_total_4_30_power"]
        for row in details if row["raw_post_car_total_4_30_power"] is not None
    ]
    diagnosis_counts = dict(sorted(Counter(row["diagnosis"] for row in details).items()))
    participant_condition_task = Counter(
        (row["participant_key"], row["condition"], row["task"]) for row in details
    )
    paired_exclusion = balanced_exclusion_counts(
        invalid_rows,
        paired_keys,
        {"attentive": 40_766, "distracted_dual_task": 40_766},
    )
    summary = {
        "status": "DIAGNOSED_READ_ONLY",
        "epsilon": epsilon,
        "protected_input_hashes_before": before_hashes,
        "config_hash_before": config_hash_before,
        "partial_valid_feature_row_count": partial_valid_rows,
        "checkpoint_unique_window_count": int(checkpoint["unique_window_count"]),
        "invalid_window_count": len(details),
        "invalid_recording_count": len(recording_summaries),
        "recording_summaries": recording_summaries,
        "invalid_blocks": block_payloads,
        "diagnosis_counts": diagnosis_counts,
        "participant_condition_task_counts": [
            {
                "participant_key": key[0], "condition": key[1], "task": key[2], "count": count
            }
            for key, count in sorted(participant_condition_task.items())
        ],
        "processed_invalid_pre_car_power": power_summary(invalid_pre_powers),
        "processed_invalid_post_car_power": power_summary(invalid_post_powers),
        "neighbor_valid_post_car_power": power_summary(neighbor_powers),
        "raw_invalid_pre_car_power": power_summary(raw_pre_powers),
        "raw_invalid_post_car_power": power_summary(raw_post_powers),
        "raw_time_comparable_window_count": sum(
            row["raw_comparison_status"] == "time_comparable" for row in details
        ),
        "paired_window_found_count": sum(row["paired_window_exists"] for row in details),
        "paired_window_valid_count": sum(row["paired_window_valid"] is True for row in details),
        "paired_window_invalid_count": sum(row["paired_window_valid"] is False for row in details),
        "paired_exclusion_impact": paired_exclusion,
        "epsilon_ratio_summary": {
            "invalid_pre_car": power_summary(
                row["pre_car_power_to_epsilon_ratio"] for row in details
            ),
            "invalid_post_car": power_summary(
                row["post_car_power_to_epsilon_ratio"] for row in details
            ),
            "interpretation": (
                "Ratios quantify distance from epsilon only; lowering epsilon does not establish "
                "that residual values are physiological EEG."
            ),
        },
        "source_files": {
            "partial": Path(args.partial).name,
            "checkpoint": Path(args.checkpoint).name,
            "invalid_windows": Path(args.invalid).name,
        },
    }
    assert_portable_payload(summary)
    assert_portable_payload(details)
    output_details = Path(args.details_output)
    output_details.parent.mkdir(parents=True, exist_ok=True)
    scalar_columns = list(details[0])
    with output_details.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scalar_columns, lineterminator="\n")
        writer.writeheader()
        for detail in details:
            writer.writerow(
                {
                    key: json_cell(value) if isinstance(value, (dict, list)) else value
                    for key, value in detail.items()
                }
            )
    write_atomic_json(summary, args.json_output)
    _plot(details, block_payloads, args.figure_output, epsilon)

    after_hashes = {path.name: file_sha256(path) for path in protected}
    config_hash_after = file_sha256(args.config)
    if before_hashes != after_hashes:
        raise RuntimeError("Partial/checkpoint teşhis sırasında değişti.")
    if config_hash_before != config_hash_after:
        raise RuntimeError("Config/epsilon teşhis sırasında değişti.")
    summary["protected_input_hashes_after"] = after_hashes
    summary["protected_inputs_unchanged"] = True
    summary["config_hash_after"] = config_hash_after
    summary["epsilon_unchanged"] = True
    assert_portable_payload(summary)
    write_atomic_json(summary, args.json_output)
    return summary


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        summary = run(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    print(f"Teşhis JSON: {Path(args.json_output).as_posix()}")
    print(f"Detay CSV: {Path(args.details_output).as_posix()}")
    print(f"Grafik: {Path(args.figure_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
