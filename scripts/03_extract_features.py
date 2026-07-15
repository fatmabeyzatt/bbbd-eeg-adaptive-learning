"""BBBD için yalnızca altı pencerelik eşleştirilmiş Welch özellik pilotu."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import psutil

from bbbd_eeg.config import load_config
from bbbd_eeg.feature_benchmark import (
    BenchmarkCsvOutputs,
    experiment_condition_distribution,
    normalized_csv_sha256,
    select_balanced_benchmark_records,
    write_atomic_json,
)
from bbbd_eeg.feature_extraction import (
    REGION_ORDER,
    extract_regional_features,
    feature_names,
    load_channel_regions,
)
from bbbd_eeg.feature_finalization import (
    FINAL_EXPECTATIONS,
    build_exclusion_completion_marker,
    filter_partial_with_exclusions,
    load_window_exclusions,
    verify_exclusion_completed_output,
    write_source_invalid_log,
)
from bbbd_eeg.full_feature_extraction import (
    FULL_EXPECTATIONS,
    ResumableFeatureOutputs,
    build_input_hashes,
    file_sha256,
    promote_partial_outputs,
    read_checkpoint,
    validate_full_feature_csv,
    write_atomic_json as write_full_atomic_json,
)
from bbbd_eeg.windowing import (
    WINDOW_METADATA_COLUMNS,
    build_window_plan_summary,
    calculate_window_bounds,
    iter_window_metadata,
    load_eligible_window_records,
    read_referenced_window,
)
from bbbd_eeg.window_exclusions import build_full_window_plan


PILOT_METADATA_COLUMNS = WINDOW_METADATA_COLUMNS + ("feature_valid", "invalid_reason")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Altı pencerelik BBBD Welch özellik pilotu.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot-pair", action="store_true")
    modes.add_argument("--benchmark", action="store_true")
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--finalize-with-exclusions", action="store_true")
    parser.add_argument("--confirm-full-extraction", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--participant-key")
    parser.add_argument("--task")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regions", default="configs/channel_regions.yaml")
    parser.add_argument("--manifest", default="data/metadata/eeg_manifest.csv")
    parser.add_argument("--qc", default="data/metadata/eeg_header_qc.csv")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--features-output", default="outputs/features/pilot_features.csv")
    parser.add_argument("--summary-output", default="outputs/metrics/pilot_feature_summary.json")
    parser.add_argument("--figure-output", default="outputs/figures/pilot_psd.png")
    parser.add_argument(
        "--benchmark-features-output",
        default="outputs/features/benchmark_features.csv",
    )
    parser.add_argument(
        "--benchmark-summary-output",
        default="outputs/metrics/feature_benchmark_summary.json",
    )
    parser.add_argument(
        "--benchmark-invalid-output",
        default="outputs/logs/feature_benchmark_invalid_windows.csv",
    )
    parser.add_argument("--full-output", default="outputs/features/features.csv")
    parser.add_argument(
        "--full-checkpoint-output",
        default="outputs/features/features_checkpoint.json",
    )
    parser.add_argument(
        "--full-completion-output",
        default="outputs/features/features_complete.json",
    )
    parser.add_argument(
        "--full-invalid-output",
        default="outputs/logs/feature_invalid_windows.csv",
    )
    parser.add_argument(
        "--full-summary-output",
        default="outputs/metrics/full_feature_summary.json",
    )
    parser.add_argument(
        "--exclusions", default="data/metadata/window_exclusions.csv"
    )
    parser.add_argument(
        "--invalid-details", default="outputs/metrics/invalid_window_details.csv"
    )
    return parser


def _safe_bdf_path(record: dict[str, Any], raw_root: str | Path) -> Path:
    relative = PurePosixPath(record["processed_bdf_relative_path"])
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Güvensiz işlenmiş BDF göreli yolu.")
    return Path(raw_root) / f"experiment{record['experiment']}" / Path(*relative.parts)


def _pilot_indices(count: int) -> list[tuple[str, int]]:
    if count < 3:
        raise ValueError("Pilot kayıt ilk, orta ve son için yeterli tam pencere içermiyor.")
    return [("first", 0), ("middle", count // 2), ("last", count - 1)]


def _select_pair(
    records: list[dict[str, Any]], participant_key: str, task_argument: str
) -> list[dict[str, Any]]:
    task = task_argument[5:] if task_argument.startswith("task-") else task_argument
    selected = [
        row for row in records
        if row["participant_key"] == participant_key and row["task"] == task
        and row["condition"] in {"attentive", "distracted_dual_task"}
    ]
    by_condition = {row["condition"]: row for row in selected}
    expected = ("attentive", "distracted_dual_task")
    if len(selected) != 2 or any(condition not in by_condition for condition in expected):
        raise ValueError("Participant/task için tek attentive ve distracted_dual_task çifti bulunamadı.")
    return [by_condition[condition] for condition in expected]


def _write_features(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(PILOT_METADATA_COLUMNS) + feature_names()
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _write_json(payload: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _plot_psd(
    spectra: dict[str, list[dict[str, np.ndarray]]],
    frequencies: np.ndarray,
    output_path: str | Path,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    flat_axes = axes.ravel()
    colors = {"attentive": "#4472C4", "distracted_dual_task": "#ED7D31"}
    frequency_mask = (frequencies >= 4) & (frequencies <= 30)
    for axis, region in zip(flat_axes, REGION_ORDER, strict=False):
        for condition in ("attentive", "distracted_dual_task"):
            mean_psd = np.mean(
                [item[region] for item in spectra[condition]], axis=0
            )
            axis.plot(
                frequencies[frequency_mask], mean_psd[frequency_mask],
                label=condition, color=colors[condition]
            )
        axis.set_title(region)
        axis.set_ylabel("PSD (V²/Hz)")
        axis.grid(alpha=0.2)
    flat_axes[len(REGION_ORDER)].axis("off")
    flat_axes[0].legend()
    for axis in flat_axes[:len(REGION_ORDER)]:
        axis.set_xlabel("Frequency (Hz)")
    figure.suptitle("BBBD pilot regional Welch PSD (channel PSD mean)")
    figure.tight_layout()
    figure.savefig(output, dpi=180, metadata={"Software": "bbbd_eeg"})
    plt.close(figure)


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    settings = config["feature_extraction"]
    windowing = config["windowing"]
    regions = load_channel_regions(args.regions)
    records = load_eligible_window_records(args.manifest, args.qc)
    pair = _select_pair(records, args.participant_key, args.task)
    output_rows: list[dict[str, Any]] = []
    spectra: dict[str, list[dict[str, np.ndarray]]] = {
        "attentive": [], "distracted_dual_task": []
    }
    frequency_axis: np.ndarray | None = None

    for record in pair:
        raw = mne.io.read_raw_bdf(_safe_bdf_path(record, args.raw_root), preload=False, verbose="ERROR")
        try:
            picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
            channel_names = [raw.ch_names[index] for index in picks]
            bounds = calculate_window_bounds(
                int(raw.n_times), float(windowing["sampling_rate"]),
                float(windowing["window_length_seconds"]),
                float(windowing["window_step_seconds"]),
                edge_trim_seconds=float(windowing["edge_trim_seconds"]),
                allow_partial_windows=bool(windowing["allow_partial_windows"]),
            )
            metadata = list(iter_window_metadata(record, int(raw.n_times), windowing))
            for _, index in _pilot_indices(len(bounds)):
                start, stop = bounds[index]
                window = read_referenced_window(
                    raw, start, stop, picks,
                    expected_channels=int(windowing["expected_channels"]),
                    expected_samples=int(windowing["window_length_samples"]),
                    reference_mode=str(windowing["reference_mode"]),
                )
                result = extract_regional_features(
                    window, channel_names, regions,
                    float(windowing["sampling_rate"]), settings,
                    config["frequency_bands"],
                )
                row = dict(metadata[index])
                row["feature_valid"] = "true" if result.valid else "false"
                row["invalid_reason"] = result.invalid_reason
                row.update(result.features)
                output_rows.append(row)
                spectra[record["condition"]].append(result.regional_psd)
                frequency_axis = result.frequencies_hz
                del window
        finally:
            raw.close()

    output_rows.sort(key=lambda row: (row["condition"], row["window_index"]))
    _write_features(output_rows, args.features_output)
    if frequency_axis is None:
        raise RuntimeError("Pilot PSD frekans ekseni üretilemedi.")
    _plot_psd(spectra, frequency_axis, args.figure_output)

    valid_rows = [row for row in output_rows if row["feature_valid"] == "true"]
    feature_values = [row[name] for row in valid_rows for name in feature_names()]
    condition_summary: dict[str, Any] = {}
    for condition in ("attentive", "distracted_dual_task"):
        rows = [row for row in valid_rows if row["condition"] == condition]
        condition_summary[condition] = {
            region: {
                band: float(np.mean([row[f"{region}_{band}_power"] for row in rows]))
                for band in ("theta", "alpha", "beta")
            }
            for region in REGION_ORDER
        }
    summary = {
        "participant_key": args.participant_key,
        "task": args.task,
        "pilot_window_count": len(output_rows),
        "valid_window_count": len(valid_rows),
        "invalid_window_count": len(output_rows) - len(valid_rows),
        "all_features_finite": bool(np.isfinite(feature_values).all()),
        "feature_count": len(feature_names()),
        "feature_names": feature_names(),
        "condition_regional_band_power_v2": condition_summary,
        "minimum_feature_value": float(min(feature_values)),
        "maximum_feature_value": float(max(feature_values)),
        "psd_figure_created": Path(args.figure_output).is_file(),
        "psd_unit": "V^2/Hz",
        "absolute_power_unit": "V^2",
        "car_applied": windowing["reference_mode"] == "common_average_reference",
        "region_psd_aggregation": settings["region_psd_aggregation"],
        "window_signal_data_written_bytes": 0,
        "full_extraction_enabled": False,
    }
    _write_json(summary, args.summary_output)
    return summary


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Seçilmiş on kaydı, pencere satırlarını bellekte tutmadan işler."""
    config = load_config(args.config)
    settings = config["feature_extraction"]
    windowing = config["windowing"]
    regions = load_channel_regions(args.regions)
    eligible = load_eligible_window_records(args.manifest, args.qc)
    selected_pairs, records = select_balanced_benchmark_records(eligible)
    expected_by_record = {
        record["recording_key"]: sum(
            1 for _ in iter_window_metadata(record, int(record["n_times"]), windowing)
        )
        for record in records
    }
    expected_total = sum(expected_by_record.values())
    outputs = BenchmarkCsvOutputs(
        args.benchmark_features_output,
        args.benchmark_invalid_output,
        feature_names(),
    )
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    record_timings: list[dict[str, Any]] = []
    started = perf_counter()
    try:
        for record in records:
            record_started = perf_counter()
            raw = mne.io.read_raw_bdf(
                _safe_bdf_path(record, args.raw_root), preload=False, verbose="ERROR"
            )
            try:
                if int(raw.n_times) != int(record["n_times"]):
                    raise ValueError(
                        f"QC/BDF n_times uyuşmuyor: {record['recording_key']}"
                    )
                picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
                channel_names = [raw.ch_names[index] for index in picks]
                for metadata in iter_window_metadata(record, int(raw.n_times), windowing):
                    window = read_referenced_window(
                        raw,
                        int(metadata["start_sample"]),
                        int(metadata["stop_sample"]),
                        picks,
                        expected_channels=int(windowing["expected_channels"]),
                        expected_samples=int(windowing["window_length_samples"]),
                        reference_mode=str(windowing["reference_mode"]),
                    )
                    result = extract_regional_features(
                        window,
                        channel_names,
                        regions,
                        float(windowing["sampling_rate"]),
                        settings,
                        config["frequency_bands"],
                    )
                    benchmark_metadata = {
                        column: metadata[column] for column in WINDOW_METADATA_COLUMNS
                    }
                    benchmark_metadata["reference_mode"] = str(windowing["reference_mode"])
                    benchmark_metadata["feature_schema_version"] = int(
                        settings["feature_schema_version"]
                    )
                    if result.valid:
                        outputs.write_valid(benchmark_metadata, result.features)
                    else:
                        outputs.write_invalid(benchmark_metadata, result.invalid_reason)
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    del window, result
            finally:
                raw.close()
            record_timings.append(
                {
                    "recording_key": record["recording_key"],
                    "seconds": perf_counter() - record_started,
                    "expected_windows": expected_by_record[record["recording_key"]],
                }
            )
        outputs.finalize(expected_total)
    except BaseException:
        outputs.abort()
        raise

    elapsed = perf_counter() - started
    produced = outputs.valid_count + outputs.invalid_count
    csv_bytes = Path(args.benchmark_features_output).stat().st_size
    bytes_per_row = csv_bytes / outputs.valid_count if outputs.valid_count else 0.0
    target_windows = 81_532
    seconds_per_window = elapsed / produced if produced else 0.0
    summary = {
        "selected_pair_count": len(selected_pairs),
        "selected_record_count": len(records),
        "selected_pairs": selected_pairs,
        "selected_recording_keys": [record["recording_key"] for record in records],
        "records_by_experiment_condition": experiment_condition_distribution(records),
        "expected_window_count": expected_total,
        "produced_window_count": produced,
        "valid_window_count": outputs.valid_count,
        "invalid_window_count": outputs.invalid_count,
        "record_processing_seconds": record_timings,
        "total_processing_seconds": elapsed,
        "windows_per_second": produced / elapsed if elapsed else 0.0,
        "approximate_peak_rss_bytes": peak_rss,
        "feature_csv_bytes": csv_bytes,
        "feature_csv_bytes_per_row": bytes_per_row,
        "estimated_full_81532_processing_seconds": seconds_per_window * target_windows,
        "estimated_full_feature_csv_bytes": bytes_per_row * target_windows,
        "normalized_feature_csv_sha256": normalized_csv_sha256(
            args.benchmark_features_output
        ),
        "feature_count": len(feature_names()),
        "feature_schema_version": int(settings["feature_schema_version"]),
        "window_signal_data_written_bytes": 0,
        "full_extraction_enabled": False,
    }
    write_atomic_json(summary, args.benchmark_summary_output)
    return summary


def _full_metadata(
    metadata: dict[str, Any], windowing: dict[str, Any], settings: dict[str, Any]
) -> dict[str, Any]:
    row = {column: metadata[column] for column in WINDOW_METADATA_COLUMNS}
    row["reference_mode"] = str(windowing["reference_mode"])
    row["feature_schema_version"] = int(settings["feature_schema_version"])
    return row


def _validate_full_plan(records: list[dict[str, Any]], windowing: dict[str, Any]) -> None:
    summary, _ = build_window_plan_summary(records, windowing)
    experiment_counts = {
        experiment: sum(conditions.values())
        for experiment, conditions in summary["windows_by_experiment_condition"].items()
    }
    if len(records) != FULL_EXPECTATIONS["record_count"]:
        raise ValueError(f"Tam çıkarım kayıt sayısı geçersiz: {len(records)}")
    if summary["total_planned_windows"] != FULL_EXPECTATIONS["row_count"]:
        raise ValueError("Tam çıkarım pencere planı 81.532 değil.")
    if summary["window_level_class_distribution"] != FULL_EXPECTATIONS["class_counts"]:
        raise ValueError("Tam çıkarım sınıf pencere dağılımı beklenenle uyuşmuyor.")
    if experiment_counts != FULL_EXPECTATIONS["experiment_counts"]:
        raise ValueError("Tam çıkarım deney pencere dağılımı beklenenle uyuşmuyor.")
    if summary["stop_boundary_violations"] != 0:
        raise ValueError("Tam çıkarım pencere planında sınır ihlali var.")


def run_full(args: argparse.Namespace) -> dict[str, Any]:
    """588 uygun kaydın tamamını checkpoint korumasıyla artımlı işler."""
    config = load_config(args.config)
    settings = config["feature_extraction"]
    windowing = config["windowing"]
    configured_exclusions = config["window_exclusions"]
    if args.exclusions != configured_exclusions["manifest"]:
        raise ValueError("CLI dışlama manifesti config'teki onaylı manifestle uyuşmuyor.")
    regions = load_channel_regions(args.regions)
    input_hashes = build_input_hashes(args.config, args.manifest, args.qc, args.regions)
    exclusions = load_window_exclusions(args.exclusions)
    exclusion_hash = file_sha256(args.exclusions)
    input_hashes["exclusion_manifest_sha256"] = exclusion_hash
    input_hashes["exclusion_policy"] = configured_exclusions["policy"]

    # Dışlama sonrasında üretilmiş geçerli final varsa BDF sinyali okumadan dön.
    existing = None
    if Path(args.full_output).exists() or Path(args.full_completion_output).exists():
        marker_preview = read_checkpoint(args.full_completion_output)
        checkpoint = read_checkpoint(args.full_checkpoint_output)
        current_inputs = build_input_hashes(args.config, args.manifest, args.qc, args.regions)
        checkpoint_inputs = checkpoint.get("input_hashes", {})
        partial_path = Path(args.full_output).with_suffix(".csv.partial")
        completion_hashes = {
            "partial_sha256": (
                file_sha256(partial_path)
                if partial_path.is_file()
                else marker_preview["partial_sha256"]
            ),
            "checkpoint_sha256": file_sha256(args.full_checkpoint_output),
            "invalid_details_sha256": (
                file_sha256(args.invalid_details)
                if Path(args.invalid_details).is_file()
                else marker_preview["invalid_details_sha256"]
            ),
            "exclusion_manifest_sha256": exclusion_hash,
            "manifest_hash": current_inputs["manifest_hash"],
            "qc_hash": current_inputs["qc_hash"],
            "config_hash": current_inputs["config_hash"],
            "partial_extraction_config_hash": checkpoint_inputs.get(
                "config_hash", marker_preview["partial_extraction_config_hash"]
            ),
            "channel_regions_hash": current_inputs["channel_regions_hash"],
            "feature_schema_hash": current_inputs["feature_schema_hash"],
        }
        existing = verify_exclusion_completed_output(
            args.full_output,
            args.full_completion_output,
            completion_hashes,
            settings,
            str(windowing["reference_mode"]),
        )
    if existing is not None:
        if not Path(args.full_invalid_output).is_file():
            raise FileNotFoundError("VERIFIED_EXISTS için invalid pencere günlüğü eksik.")
        return {
            "status": "VERIFIED_EXISTS",
            "features_csv_sha256": existing["final_features_sha256"],
            "row_count": existing["row_count"],
            "invalid_window_count": existing["invalid_source_count"],
            "processed_record_count": 0,
        }
    if Path(args.full_invalid_output).exists():
        raise FileExistsError("Marker olmadan nihai invalid günlüğünün üzerine yazılamaz.")

    records = load_eligible_window_records(args.manifest, args.qc)
    _validate_full_plan(records, windowing)
    plan = build_full_window_plan(records, windowing)
    plan_ids = {str(row["window_id"]) for row in plan}
    excluded_ids = {str(row["window_id"]) for row in exclusions}
    source_invalid_ids = {
        str(row["window_id"])
        for row in exclusions
        if row["is_source_invalid"] == "true"
    }
    if not excluded_ids <= plan_ids:
        raise ValueError("Dışlama manifestinde tam pencere planı dışında ID var.")
    if len(plan_ids - excluded_ids) != FINAL_EXPECTATIONS["row_count"]:
        raise ValueError("Politika sonrası beklenen final pencere sayısı 81.152 değil.")
    outputs = ResumableFeatureOutputs(
        args.full_output,
        args.full_invalid_output,
        args.full_checkpoint_output,
        input_hashes,
        resume=bool(args.resume),
    )
    ordered_keys = [record["recording_key"] for record in records]
    completed = list(outputs.completed_recording_keys)
    if completed != ordered_keys[:len(completed)]:
        outputs.close()
        raise ValueError("Checkpoint tamamlanan kayıtları deterministik manifest prefix'i değil.")

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    previous_elapsed = outputs.cumulative_processing_seconds
    started = perf_counter()
    processed_now = 0
    try:
        for record in records[len(completed):]:
            raw = mne.io.read_raw_bdf(
                _safe_bdf_path(record, args.raw_root), preload=False, verbose="ERROR"
            )
            try:
                if int(raw.n_times) != int(record["n_times"]):
                    raise ValueError(f"QC/BDF n_times uyuşmuyor: {record['recording_key']}")
                picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
                channel_names = [raw.ch_names[index] for index in picks]
                for metadata in iter_window_metadata(record, int(raw.n_times), windowing):
                    window_id = str(metadata["window_id"])
                    if window_id in source_invalid_ids:
                        outputs.write_invalid(
                            _full_metadata(metadata, windowing, settings),
                            "near_zero_before_car",
                        )
                        continue
                    if window_id in excluded_ids:
                        continue
                    window = read_referenced_window(
                        raw,
                        int(metadata["start_sample"]),
                        int(metadata["stop_sample"]),
                        picks,
                        expected_channels=int(windowing["expected_channels"]),
                        expected_samples=int(windowing["window_length_samples"]),
                        reference_mode=str(windowing["reference_mode"]),
                    )
                    result = extract_regional_features(
                        window,
                        channel_names,
                        regions,
                        float(windowing["sampling_rate"]),
                        settings,
                        config["frequency_bands"],
                    )
                    metadata_row = _full_metadata(metadata, windowing, settings)
                    if result.valid:
                        outputs.write_valid(metadata_row, result.features)
                    else:
                        outputs.write_invalid(metadata_row, result.invalid_reason)
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    del window, result
            finally:
                raw.close()
            completed.append(record["recording_key"])
            outputs.checkpoint(completed, previous_elapsed + perf_counter() - started)
            processed_now += 1
    except BaseException:
        outputs.close()
        raise
    outputs.close()

    validation = validate_full_feature_csv(
        outputs.partial_path,
        outputs.invalid_partial_path,
        windowing,
        expectations=FINAL_EXPECTATIONS,
        ratio_threshold=float(settings["extreme_ratio_absolute_threshold"]),
    )
    peak_rss = max(peak_rss, process.memory_info().rss)
    elapsed = previous_elapsed + perf_counter() - started
    if (
        validation["invalid_window_count"] != FINAL_EXPECTATIONS["invalid_source_count"]
        or validation["expectation_mismatches"]
    ):
        failure_summary = {
            "status": "FAILED_VALIDATION",
            **validation,
            "partial_csv_size_bytes": outputs.partial_path.stat().st_size,
            "total_processing_seconds": elapsed,
            "valid_windows_per_second": validation["row_count"] / elapsed,
            "approximate_peak_rss_bytes": peak_rss,
            "processed_record_count": processed_now,
            "window_signal_data_written_bytes": 0,
            "final_output_created": False,
        }
        write_full_atomic_json(failure_summary, args.full_summary_output)
        raise ValueError(
            "Tam doğrulama başarısız; invalid pencereler ve beklenen sayım farkları "
            "özet JSON'a yazıldı, partial çıktı nihai ada taşınmadı."
        )
    promote_partial_outputs(
        outputs.partial_path,
        args.full_output,
        outputs.invalid_partial_path,
        args.full_invalid_output,
    )
    feature_hash = file_sha256(args.full_output)
    completed_checkpoint = {
        "status": "complete",
        "input_hashes": input_hashes,
        "completed_recording_keys": completed,
        "completed_record_count": len(completed),
        "valid_window_count": validation["row_count"],
        "invalid_window_count": validation["invalid_window_count"],
        "unique_window_count": validation["unique_window_count"],
        "features_csv_sha256": feature_hash,
        "cumulative_processing_seconds": elapsed,
    }
    write_full_atomic_json(completed_checkpoint, args.full_checkpoint_output)
    marker_hashes = {
        "partial_sha256": feature_hash,
        "checkpoint_sha256": file_sha256(args.full_checkpoint_output),
        "invalid_details_sha256": file_sha256(args.invalid_details),
        "exclusion_manifest_sha256": exclusion_hash,
        "manifest_hash": input_hashes["manifest_hash"],
        "qc_hash": input_hashes["qc_hash"],
        "config_hash": input_hashes["config_hash"],
        "partial_extraction_config_hash": input_hashes["config_hash"],
        "channel_regions_hash": input_hashes["channel_regions_hash"],
        "feature_schema_hash": input_hashes["feature_schema_hash"],
    }
    marker = build_exclusion_completion_marker(
        validation,
        marker_hashes,
        settings,
        str(windowing["reference_mode"]),
        feature_hash,
    )
    write_full_atomic_json(marker, args.full_completion_output)
    summary = {
        "status": "COMPLETED",
        **validation,
        "features_csv_sha256": feature_hash,
        "csv_size_bytes": Path(args.full_output).stat().st_size,
        "total_processing_seconds": elapsed,
        "windows_per_second": validation["row_count"] / elapsed,
        "approximate_peak_rss_bytes": peak_rss,
        "processed_record_count": processed_now,
        "window_signal_data_written_bytes": 0,
    }
    write_full_atomic_json(summary, args.full_summary_output)
    return summary


def _experiment_condition_counts(path: str | Path) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            counts.setdefault(str(row["experiment"]), Counter())[row["condition"]] += 1
    return {
        experiment: dict(sorted(conditions.items()))
        for experiment, conditions in sorted(counts.items())
    }


def run_finalize_with_exclusions(args: argparse.Namespace) -> dict[str, Any]:
    """Mevcut 81.378 satırlık partial'ı onaylı 380 dışlamayla finalleştirir."""
    config = load_config(args.config)
    settings = config["feature_extraction"]
    windowing = config["windowing"]
    configured = config["window_exclusions"]
    if args.exclusions != configured["manifest"]:
        raise ValueError("CLI dışlama manifesti config'teki onaylı manifestle uyuşmuyor.")
    partial_path = Path(args.full_output).with_suffix(".csv.partial")
    checkpoint_path = Path(args.full_checkpoint_output)
    invalid_details_path = Path(args.invalid_details)
    exclusion_path = Path(args.exclusions)
    checkpoint = read_checkpoint(checkpoint_path)
    current_inputs = build_input_hashes(args.config, args.manifest, args.qc, args.regions)
    checkpoint_inputs = checkpoint.get("input_hashes", {})
    for key in ("manifest_hash", "qc_hash", "channel_regions_hash", "feature_schema_hash"):
        if checkpoint_inputs.get(key) != current_inputs[key]:
            raise ValueError(f"Checkpoint girdi hash'i güncel kaynakla uyuşmuyor: {key}")
    hashes = {
        "partial_sha256": file_sha256(partial_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "invalid_details_sha256": file_sha256(invalid_details_path),
        "exclusion_manifest_sha256": file_sha256(exclusion_path),
        "manifest_hash": current_inputs["manifest_hash"],
        "qc_hash": current_inputs["qc_hash"],
        "config_hash": current_inputs["config_hash"],
        "partial_extraction_config_hash": checkpoint_inputs["config_hash"],
        "channel_regions_hash": current_inputs["channel_regions_hash"],
        "feature_schema_hash": current_inputs["feature_schema_hash"],
    }
    existing = verify_exclusion_completed_output(
        args.full_output,
        args.full_completion_output,
        hashes,
        settings,
        str(windowing["reference_mode"]),
    )
    if existing is not None:
        if not Path(args.full_invalid_output).is_file():
            raise FileNotFoundError("VERIFIED_EXISTS için invalid kaynak günlüğü eksik.")
        return {
            "status": "VERIFIED_EXISTS",
            "row_count": existing["row_count"],
            "final_features_sha256": existing["final_features_sha256"],
            "processed_partial_rows": 0,
        }
    if Path(args.full_invalid_output).exists():
        raise FileExistsError("Completion marker olmadan invalid final günlüğü mevcut.")
    finalizing_path = Path(args.full_output).with_suffix(".csv.finalizing")
    invalid_finalizing = Path(args.full_invalid_output).with_suffix(".csv.finalizing")
    if invalid_finalizing.exists():
        raise FileExistsError("Önceki invalid finalizing günlüğü mevcut.")

    records = load_eligible_window_records(args.manifest, args.qc)
    plan = build_full_window_plan(records, windowing)
    if len(plan) != 81_532:
        raise ValueError("Finalizasyon tam planı 81.532 pencere olmalıdır.")
    exclusions = load_window_exclusions(exclusion_path)
    filter_result = filter_partial_with_exclusions(
        partial_path, finalizing_path, plan, exclusions
    )
    write_source_invalid_log(
        exclusions,
        invalid_finalizing,
        reference_mode=str(windowing["reference_mode"]),
        feature_schema_version=int(settings["feature_schema_version"]),
    )
    validation = validate_full_feature_csv(
        finalizing_path,
        invalid_finalizing,
        windowing,
        expectations=FINAL_EXPECTATIONS,
        ratio_threshold=float(settings["extreme_ratio_absolute_threshold"]),
    )
    experiment_conditions = _experiment_condition_counts(finalizing_path)
    if experiment_conditions != FINAL_EXPECTATIONS["experiment_condition_counts"]:
        raise ValueError(f"Final deney/koşul dağılımı geçersiz: {experiment_conditions}")
    if validation["invalid_window_count"] != 154:
        raise ValueError("Final invalid kaynak günlüğü 154 satır olmalıdır.")
    if validation["constant_features"]:
        raise ValueError("Final tabloda sabit özellik bulundu.")
    if validation["nonfinite_feature_count"] != 0:
        raise ValueError("Final tabloda NaN/Inf özellik bulundu.")
    source_hashes_after = {
        "partial_sha256": file_sha256(partial_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "invalid_details_sha256": file_sha256(invalid_details_path),
        "exclusion_manifest_sha256": file_sha256(exclusion_path),
    }
    for key, value in source_hashes_after.items():
        if hashes[key] != value:
            raise RuntimeError(f"Finalizasyon kaynak dosyayı değiştirdi: {key}")
    final_hash = file_sha256(finalizing_path)
    promote_partial_outputs(
        finalizing_path,
        args.full_output,
        invalid_finalizing,
        args.full_invalid_output,
    )
    marker = build_exclusion_completion_marker(
        validation,
        hashes,
        settings,
        str(windowing["reference_mode"]),
        final_hash,
    )
    write_full_atomic_json(marker, args.full_completion_output)
    summary = {
        "status": "FINALIZED_WITH_EXCLUSIONS",
        **validation,
        "experiment_condition_counts": experiment_conditions,
        "filter_validation": filter_result,
        "exclusion_policy": configured["policy"],
        "exclusion_manifest_sha256": hashes["exclusion_manifest_sha256"],
        "total_excluded_window_count": 380,
        "partial_removed_window_count": 226,
        "invalid_source_count": 154,
        "final_features_sha256": final_hash,
        "csv_size_bytes": Path(args.full_output).stat().st_size,
        "source_hashes_before": {
            key: hashes[key] for key in source_hashes_after
        },
        "source_hashes_after": source_hashes_after,
        "source_files_unchanged": True,
        "window_signal_data_written_bytes": 0,
    }
    write_full_atomic_json(summary, args.full_summary_output)
    return summary


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.all and not args.confirm_full_extraction:
        parser.exit(2, "HATA: --all için --confirm-full-extraction gereklidir\n")
    if args.resume and not args.all:
        parser.error("--resume yalnızca --all ile kullanılabilir.")
    if args.pilot_pair and (not args.participant_key or not args.task):
        parser.error("--pilot-pair için --participant-key ve --task gereklidir.")
    try:
        if args.finalize_with_exclusions:
            summary = run_finalize_with_exclusions(args)
        elif args.all:
            summary = run_full(args)
        elif args.benchmark:
            summary = run_benchmark(args)
        else:
            summary = run_pilot(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if args.all or args.finalize_with_exclusions:
        print(f"Tam özellik durumu: {summary['status']}")
        print(f"Tam özellik CSV: {Path(args.full_output).as_posix()}")
        print(f"Completion marker: {Path(args.full_completion_output).as_posix()}")
    elif args.benchmark:
        print(f"Benchmark CSV: {Path(args.benchmark_features_output).as_posix()}")
        print(f"Benchmark özet: {Path(args.benchmark_summary_output).as_posix()}")
        print(f"Invalid kayıtları: {Path(args.benchmark_invalid_output).as_posix()}")
    else:
        print(f"Özellik CSV: {Path(args.features_output).as_posix()}")
        print(f"Özet JSON: {Path(args.summary_output).as_posix()}")
        print(f"PSD grafiği: {Path(args.figure_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
