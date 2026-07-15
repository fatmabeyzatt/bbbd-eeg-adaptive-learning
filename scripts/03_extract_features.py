"""BBBD için yalnızca altı pencerelik eşleştirilmiş Welch özellik pilotu."""

from __future__ import annotations

import argparse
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
from bbbd_eeg.feature_extraction import (
    REGION_ORDER,
    extract_regional_features,
    feature_names,
    load_channel_regions,
)
from bbbd_eeg.windowing import (
    WINDOW_METADATA_COLUMNS,
    calculate_window_bounds,
    iter_window_metadata,
    load_eligible_window_records,
    read_referenced_window,
)


PILOT_METADATA_COLUMNS = WINDOW_METADATA_COLUMNS + ("feature_valid", "invalid_reason")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Altı pencerelik BBBD Welch özellik pilotu.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot-pair", action="store_true")
    modes.add_argument("--all", action="store_true")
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


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.all:
        parser.exit(2, "HATA: full extraction not enabled in pilot stage\n")
    if not args.participant_key or not args.task:
        parser.error("--pilot-pair için --participant-key ve --task gereklidir.")
    try:
        summary = run_pilot(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    print(f"Özellik CSV: {Path(args.features_output).as_posix()}")
    print(f"Özet JSON: {Path(args.summary_output).as_posix()}")
    print(f"PSD grafiği: {Path(args.figure_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
