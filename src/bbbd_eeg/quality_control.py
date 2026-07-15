"""İşlenmiş BBBD BDF kayıtları için preload etmeyen MNE kalite kontrolü."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any

import mne
import numpy as np


QC_COLUMNS = (
    "recording_key",
    "participant_key",
    "experiment",
    "session",
    "condition",
    "task",
    "processed_bdf_relative_path",
    "file_exists",
    "file_size_matches",
    "readable",
    "sfreq",
    "total_channel_count",
    "eeg_channel_count",
    "channel_names",
    "eeg_channel_names",
    "n_times",
    "duration_seconds",
    "channel_signature",
    "modal_channel_signature_matches",
    "sampled_sections",
    "sampled_values_finite",
    "channel_peak_to_peak_volts",
    "flat_channel_count",
    "zero_variance_channel_count",
    "max_absolute_amplitude",
    "header_qc_pass",
    "qc_failure_reasons",
    "qc_warnings",
    "read_error",
)
BOOLEAN_COLUMNS = {
    "file_exists",
    "file_size_matches",
    "readable",
    "modal_channel_signature_matches",
    "sampled_values_finite",
    "header_qc_pass",
}


def load_usable_manifest(path: str | Path, limit: int | None = None) -> list[dict[str, str]]:
    """Manifestten yalnızca ana analize uygun kayıtları deterministik sırada yükler."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"EEG manifesti bulunamadı: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("usable_for_primary_analysis", "").casefold() == "true"
        ]
    rows.sort(
        key=lambda row: (
            int(row["experiment"]),
            row["participant_key"],
            row["task"],
            row["session"],
            row["recording_key"],
        )
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit pozitif olmalıdır.")
        rows = rows[:limit]
    return rows


def channel_signature(channel_names: list[str]) -> str:
    """Kanal adı ve sırasını deterministik SHA-256 imzasına dönüştürür."""
    payload = json.dumps(channel_names, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _safe_relative_path(value: str) -> PurePosixPath:
    """Manifest yolunun mutlak veya üst dizine çıkan bir yol olmadığını doğrular."""
    relative = PurePosixPath(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Güvensiz göreli BDF yolu: {value!r}")
    return relative


def _sample_starts(n_times: int, window_samples: int) -> list[tuple[str, int]]:
    """İlk, orta ve son geçerli pencerenin başlangıç örneklerini hesaplar."""
    last = int(n_times - window_samples)
    return [("first", 0), ("middle", int(last // 2)), ("last", last)]


def _sample_statistics(
    raw: mne.io.BaseRaw,
    eeg_picks: list[int],
    sample_seconds: float,
) -> dict[str, Any]:
    """Preload etmeden üç kısa EEG bölümünün sonluluk ve genlik ölçülerini hesaplar."""
    sfreq = float(raw.info["sfreq"])
    window_samples = int(round(sample_seconds * sfreq))
    if window_samples <= 0 or raw.n_times < window_samples:
        return {
            "sampling_completed": False,
            "sampled_sections": [],
            "sampled_values_finite": False,
            "channel_peak_to_peak_volts": [],
            "flat_channel_count": 0,
            "zero_variance_channel_count": 0,
            "max_absolute_amplitude": 0.0,
        }

    sections: list[dict[str, Any]] = []
    sampled: list[np.ndarray] = []
    for label, start in _sample_starts(raw.n_times, window_samples):
        stop = start + window_samples
        data = raw.get_data(picks=eeg_picks, start=start, stop=stop)
        sampled.append(data)
        sections.append(
            {
                "label": label,
                "start_sample": int(start),
                "stop_sample": int(stop),
                "start_seconds": float(start / sfreq),
            }
        )

    combined = np.concatenate(sampled, axis=1)
    finite = np.isfinite(combined)
    all_finite = bool(finite.all())
    peak_to_peak: list[float | None] = []
    zero_variance_count = 0
    max_absolute = 0.0
    for channel_values, channel_finite in zip(combined, finite, strict=True):
        valid = channel_values[channel_finite]
        if valid.size == 0:
            peak_to_peak.append(None)
            continue
        channel_peak_to_peak = float(valid.max() - valid.min())
        peak_to_peak.append(channel_peak_to_peak)
        if channel_peak_to_peak == 0.0:
            zero_variance_count += 1
        max_absolute = max(max_absolute, float(np.max(np.abs(valid))))
    return {
        "sampling_completed": True,
        "sampled_sections": sections,
        "sampled_values_finite": all_finite,
        "channel_peak_to_peak_volts": peak_to_peak,
        "zero_variance_channel_count": zero_variance_count,
        "max_absolute_amplitude": max_absolute,
    }


def inspect_processed_bdf(
    manifest_row: dict[str, str],
    raw_root: str | Path,
    sample_seconds: float,
    flat_peak_to_peak_threshold_volts: float,
) -> dict[str, Any]:
    """Tek işlenmiş BDF'nin header'ını ve üç kısa bölümünü preload etmeden inceler."""
    relative = _safe_relative_path(manifest_row["processed_bdf_relative_path"])
    path = Path(raw_root) / f"experiment{manifest_row['experiment']}" / Path(*relative.parts)
    exists = path.is_file()
    expected_size = int(manifest_row["processed_size_bytes"])
    metadata: dict[str, Any] = {
        "manifest": manifest_row,
        "file_exists": exists,
        "file_size_matches": exists and path.stat().st_size == expected_size,
        "readable": False,
        "sfreq": 0.0,
        "total_channel_count": 0,
        "eeg_channel_count": 0,
        "channel_names": [],
        "eeg_channel_names": [],
        "n_times": 0,
        "duration_seconds": 0.0,
        "channel_signature": "",
        "sampling_completed": False,
        "sampled_sections": [],
        "sampled_values_finite": False,
        "channel_peak_to_peak_volts": [],
        "flat_channel_count": 0,
        "zero_variance_channel_count": 0,
        "max_absolute_amplitude": 0.0,
        "read_error": "",
    }
    if not exists:
        return metadata

    raw: mne.io.BaseRaw | None = None
    try:
        raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
        channel_types = raw.get_channel_types()
        eeg_picks = [index for index, kind in enumerate(channel_types) if kind == "eeg"]
        eeg_names = [raw.ch_names[index] for index in eeg_picks]
        metadata.update(
            {
                "readable": True,
                "sfreq": float(raw.info["sfreq"]),
                "total_channel_count": len(raw.ch_names),
                "eeg_channel_count": len(eeg_picks),
                "channel_names": list(raw.ch_names),
                "eeg_channel_names": eeg_names,
                "n_times": int(raw.n_times),
                "duration_seconds": float(raw.n_times / raw.info["sfreq"]),
                "channel_signature": channel_signature(eeg_names),
            }
        )
        sample_metrics = _sample_statistics(raw, eeg_picks, sample_seconds)
        peak_to_peak = sample_metrics["channel_peak_to_peak_volts"]
        sample_metrics["flat_channel_count"] = sum(
            value is not None and value <= flat_peak_to_peak_threshold_volts
            for value in peak_to_peak
        )
        metadata.update(sample_metrics)
    except Exception as error:  # MNE/EDF okuyucu farklı hata türleri üretebilir.
        metadata["readable"] = False
        message = str(error).replace(str(path), path.name)
        metadata["read_error"] = f"{type(error).__name__}: {message}"
    finally:
        if raw is not None:
            raw.close()
    return metadata


def determine_modal_channel_signature(
    metadata_rows: list[dict[str, Any]], expected_eeg_channels: int
) -> tuple[str, dict[str, int]]:
    """Beklenen kanal sayısındaki okunabilir kayıtların modal kanal adı+sıra imzasını bulur."""
    counts = Counter(
        row["channel_signature"]
        for row in metadata_rows
        if row["readable"]
        and row["eeg_channel_count"] == expected_eeg_channels
        and row["channel_signature"]
    )
    if not counts:
        return "", {}
    modal = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return modal, dict(sorted(counts.items()))


def evaluate_qc_metadata(
    metadata: dict[str, Any],
    modal_channel_signature: str,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Header FAIL ölçütlerini genlik/düz kanal uyarılarından ayrı değerlendirir."""
    manifest = metadata["manifest"]
    expected_sfreq = float(thresholds["expected_sfreq"])
    expected_eeg_channels = int(thresholds["expected_eeg_channels"])
    minimum_duration = float(thresholds["minimum_duration_seconds"])
    amplitude_threshold = float(thresholds["amplitude_warning_threshold_volts"])

    signature_matches = bool(
        modal_channel_signature
        and metadata["channel_signature"] == modal_channel_signature
    )
    failures: list[str] = []
    if not metadata["file_exists"]:
        failures.append("missing_file")
    elif not metadata["readable"]:
        failures.append("unreadable")
    else:
        if not np.isclose(metadata["sfreq"], expected_sfreq, rtol=0.0, atol=1e-9):
            failures.append("unexpected_sfreq")
        if metadata["eeg_channel_count"] != expected_eeg_channels:
            failures.append("unexpected_eeg_channel_count")
        if metadata["duration_seconds"] < minimum_duration:
            failures.append("recording_too_short")
        if metadata["sampling_completed"] and not metadata["sampled_values_finite"]:
            failures.append("non_finite_samples")
        if not signature_matches:
            failures.append("channel_signature_mismatch")

    warnings: list[str] = []
    if metadata["file_exists"] and not metadata["file_size_matches"]:
        warnings.append("file_size_mismatch")
    if metadata["readable"] and metadata["total_channel_count"] != expected_eeg_channels:
        warnings.append("unexpected_total_channel_count")
    if metadata["flat_channel_count"]:
        warnings.append(f"flat_channels:{metadata['flat_channel_count']}")
    if metadata["zero_variance_channel_count"]:
        warnings.append(
            f"zero_variance_channels:{metadata['zero_variance_channel_count']}"
        )
    if metadata["max_absolute_amplitude"] > amplitude_threshold:
        warnings.append("amplitude_above_provisional_threshold")

    return {
        "recording_key": manifest["recording_key"],
        "participant_key": manifest["participant_key"],
        "experiment": int(manifest["experiment"]),
        "session": manifest["session"],
        "condition": manifest["condition"],
        "task": manifest["task"],
        "processed_bdf_relative_path": manifest["processed_bdf_relative_path"],
        "file_exists": bool(metadata["file_exists"]),
        "file_size_matches": bool(metadata["file_size_matches"]),
        "readable": bool(metadata["readable"]),
        "sfreq": float(metadata["sfreq"]),
        "total_channel_count": int(metadata["total_channel_count"]),
        "eeg_channel_count": int(metadata["eeg_channel_count"]),
        "channel_names": metadata["channel_names"],
        "eeg_channel_names": metadata["eeg_channel_names"],
        "n_times": int(metadata["n_times"]),
        "duration_seconds": float(metadata["duration_seconds"]),
        "channel_signature": metadata["channel_signature"],
        "modal_channel_signature_matches": signature_matches,
        "sampled_sections": metadata["sampled_sections"],
        "sampled_values_finite": bool(metadata["sampled_values_finite"]),
        "channel_peak_to_peak_volts": metadata["channel_peak_to_peak_volts"],
        "flat_channel_count": int(metadata["flat_channel_count"]),
        "zero_variance_channel_count": int(metadata["zero_variance_channel_count"]),
        "max_absolute_amplitude": float(metadata["max_absolute_amplitude"]),
        "header_qc_pass": not failures,
        "qc_failure_reasons": ";".join(failures),
        "qc_warnings": ";".join(warnings),
        "read_error": metadata["read_error"],
    }


def run_header_qc(
    manifest_path: str | Path,
    raw_root: str | Path,
    thresholds: dict[str, Any],
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """Kullanılabilir manifest kayıtlarını inceler ve modal kanal imzasıyla değerlendirir."""
    manifest_rows = load_usable_manifest(manifest_path, limit=limit)
    metadata_rows = [
        inspect_processed_bdf(
            row,
            raw_root,
            sample_seconds=float(thresholds["sample_duration_seconds"]),
            flat_peak_to_peak_threshold_volts=float(
                thresholds["flat_peak_to_peak_threshold_volts"]
            ),
        )
        for row in manifest_rows
    ]
    modal, signature_distribution = determine_modal_channel_signature(
        metadata_rows, int(thresholds["expected_eeg_channels"])
    )
    rows = [
        evaluate_qc_metadata(metadata, modal, thresholds) for metadata in metadata_rows
    ]
    return rows, modal, signature_distribution


def _distribution(values: list[float | int]) -> dict[str, int]:
    """Sayısal değerleri kararlı metin anahtarlarıyla dağılıma dönüştürür."""
    counts = Counter(values)
    return {
        (str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)): count
        for value, count in sorted(counts.items(), key=lambda item: float(item[0]))
    }


def build_qc_summary(
    rows: list[dict[str, Any]],
    modal_signature: str,
    signature_distribution: dict[str, int],
    runtime_seconds: float,
) -> dict[str, Any]:
    """QC sonuçlarını deney/koşul, header, süre ve uyarı düzeyinde özetler."""
    breakdown: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"PASS": 0, "FAIL": 0})
    )
    for row in rows:
        status = "PASS" if row["header_qc_pass"] else "FAIL"
        breakdown[str(row["experiment"])][row["condition"]][status] += 1
    durations = [row["duration_seconds"] for row in rows if row["readable"]]
    passed = [row for row in rows if row["header_qc_pass"]]
    nonmodal_count = sum(
        row["readable"] and not row["modal_channel_signature_matches"] for row in rows
    )
    return {
        "checked_records": len(rows),
        "pass_records": len(passed),
        "fail_records": len(rows) - len(passed),
        "pass_fail_by_experiment_condition": {
            experiment: dict(sorted(conditions.items()))
            for experiment, conditions in sorted(breakdown.items())
        },
        "sfreq_distribution": _distribution(
            [row["sfreq"] for row in rows if row["readable"]]
        ),
        "total_channel_count_distribution": _distribution(
            [row["total_channel_count"] for row in rows if row["readable"]]
        ),
        "eeg_channel_count_distribution": _distribution(
            [row["eeg_channel_count"] for row in rows if row["readable"]]
        ),
        "modal_channel_signature": modal_signature,
        "channel_signature_distribution": signature_distribution,
        "distinct_channel_signature_count": len(signature_distribution),
        "nonmodal_channel_signature_records": nonmodal_count,
        "duration_seconds": {
            "minimum": min(durations) if durations else None,
            "median": median(durations) if durations else None,
            "maximum": max(durations) if durations else None,
        },
        "unreadable_recording_keys": [
            row["recording_key"] for row in rows if not row["readable"]
        ],
        "non_finite_recording_keys": [
            row["recording_key"]
            for row in rows
            if "non_finite_samples" in row["qc_failure_reasons"].split(";")
        ],
        "flat_channel_warning_recording_keys": [
            row["recording_key"] for row in rows if row["flat_channel_count"] > 0
        ],
        "amplitude_warning_recording_keys": [
            row["recording_key"]
            for row in rows
            if "amplitude_above_provisional_threshold" in row["qc_warnings"].split(";")
        ],
        "full_control_duration_seconds": round(runtime_seconds, 6),
        "remaining_usable_records": len(passed),
        "remaining_usable_participant_keys": len(
            {row["participant_key"] for row in passed}
        ),
    }


def write_qc_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """QC kayıtlarını mutlak yol içermeyen deterministik CSV biçiminde yazar."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=QC_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for column in BOOLEAN_COLUMNS:
                serialized[column] = "true" if row[column] else "false"
            for column in (
                "channel_names",
                "eeg_channel_names",
                "sampled_sections",
                "channel_peak_to_peak_volts",
            ):
                serialized[column] = json.dumps(
                    row[column], ensure_ascii=False, separators=(",", ":")
                )
            writer.writerow({column: serialized[column] for column in QC_COLUMNS})
    temporary.replace(output_path)


def write_qc_summary(summary: dict[str, Any], path: str | Path) -> None:
    """QC özetini çalışma süresi dışında kararlı sıralı JSON olarak yazar."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(output_path)


def assess_recording(recording: Any) -> dict[str, Any]:
    """Eski belirsiz arayüz yerine manifest ve eşiklerle QC çalıştırılmasını zorunlu kılar."""
    raise NotImplementedError(
        "Kayıt QC'si run_header_qc ile manifest metadata'sı üzerinden çalıştırılmalıdır."
    )
