"""BBBD EEG pencerelemeyi gerçek pilot okuma veya metadata-only plan ile doğrular."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

import mne
import numpy as np

from bbbd_eeg.config import load_config
from bbbd_eeg.windowing import (
    build_window_plan_summary,
    calculate_window_bounds,
    iter_window_metadata,
    load_eligible_window_records,
    read_referenced_window,
    write_json,
    write_window_sample,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BBBD EEG pencereleme politikasını doğrula.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/metadata/eeg_manifest.csv")
    parser.add_argument("--qc", default="data/metadata/eeg_header_qc.csv")
    parser.add_argument("--raw-root", default="data/raw")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--recording-key")
    modes.add_argument("--all-recordings", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--validation-output", default="outputs/metrics/windowing_validation.json"
    )
    parser.add_argument(
        "--plan-output", default="outputs/metrics/window_plan_summary.json"
    )
    parser.add_argument("--sample-output")
    return parser


def _safe_processed_path(record: dict[str, object], raw_root: str | Path) -> Path:
    value = str(record["processed_bdf_relative_path"])
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Güvensiz işlenmiş BDF göreli yolu.")
    return Path(raw_root) / f"experiment{record['experiment']}" / Path(*relative.parts)


def _select_pilot_bounds(bounds: list[tuple[int, int]]) -> list[tuple[str, int, int, int]]:
    if not bounds:
        raise ValueError("Pilot kayıt tam pencere içermiyor.")
    candidates = [
        ("first", 0),
        ("middle", len(bounds) // 2),
        ("last", len(bounds) - 1),
    ]
    selected: list[tuple[str, int, int, int]] = []
    used: set[int] = set()
    for label, index in candidates:
        if index not in used:
            start, stop = bounds[index]
            selected.append((label, index, start, stop))
            used.add(index)
    return selected


def _run_pilot(
    record: dict[str, object], settings: dict[str, object], raw_root: str | Path
) -> dict[str, object]:
    path = _safe_processed_path(record, raw_root)
    raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    try:
        if not np.isclose(raw.info["sfreq"], settings["sampling_rate"], rtol=0.0, atol=1e-9):
            raise ValueError("Pilot BDF örnekleme hızı config ile uyuşmuyor.")
        picks = list(mne.pick_types(raw.info, eeg=True, exclude=[]))
        bounds = calculate_window_bounds(
            int(raw.n_times),
            float(settings["sampling_rate"]),
            float(settings["window_length_seconds"]),
            float(settings["window_step_seconds"]),
            edge_trim_seconds=float(settings["edge_trim_seconds"]),
            allow_partial_windows=bool(settings["allow_partial_windows"]),
        )
        metadata = list(iter_window_metadata(record, int(raw.n_times), settings))
        selected = _select_pilot_bounds(bounds)
        validations: list[dict[str, object]] = []
        for label, index, start, stop in selected:
            window = read_referenced_window(
                raw,
                start,
                stop,
                picks,
                expected_channels=int(settings["expected_channels"]),
                expected_samples=int(settings["window_length_samples"]),
                reference_mode=str(settings["reference_mode"]),
            )
            validations.append(
                {
                    "position": label,
                    "window_id": metadata[index]["window_id"],
                    "window_index": index,
                    "start_sample": start,
                    "stop_sample": stop,
                    "shape": list(window.shape),
                    "all_values_finite": bool(np.isfinite(window).all()),
                    "max_absolute_channel_mean_volts": float(
                        np.max(np.abs(window.mean(axis=0)))
                    ),
                    "unit": "V",
                }
            )
            del window
    finally:
        raw.close()
    return {
        "recording_key": record["recording_key"],
        "participant_key": record["participant_key"],
        "preload": False,
        "reference_mode": settings["reference_mode"],
        "n_times": int(record["n_times"]),
        "total_complete_windows": len(bounds),
        "validated_windows": validations,
        "signal_data_written_bytes": 0,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.all_recordings and not args.plan_only:
        parser.error("--all-recordings yalnızca --plan-only ile kullanılabilir.")
    if args.recording_key and args.plan_only:
        parser.error("Pilot kayıt doğrulamasında --plan-only kullanılamaz.")
    try:
        config = load_config(args.config)
        settings = config["windowing"]
        records = load_eligible_window_records(args.manifest, args.qc)
        if args.all_recordings:
            summary, sample_rows = build_window_plan_summary(records, settings)
            write_json(summary, args.plan_output)
            if args.sample_output:
                write_window_sample(sample_rows, args.sample_output)
            print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
            print(f"Plan özeti: {Path(args.plan_output).as_posix()}")
        else:
            matches = [row for row in records if row["recording_key"] == args.recording_key]
            if len(matches) != 1:
                raise ValueError("İstenen uygun+PASS recording_key tam bir kez bulunamadı.")
            validation = _run_pilot(matches[0], settings, args.raw_root)
            write_json(validation, args.validation_output)
            print(json.dumps(validation, ensure_ascii=False, sort_keys=True))
            print(f"Pilot özeti: {Path(args.validation_output).as_posix()}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"HATA: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
