"""Bellek verimli, deterministik EEG pencere planlama ve tek-pencere okuma araçları."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any

import numpy as np

from bbbd_eeg.preprocessing import apply_reference


WINDOW_METADATA_COLUMNS = (
    "window_id",
    "recording_key",
    "participant_key",
    "experiment",
    "subject_id",
    "session",
    "condition",
    "task",
    "window_index",
    "start_sample",
    "stop_sample",
    "start_seconds",
    "stop_seconds",
)


def seconds_to_samples(seconds: float, sampling_rate: float, *, allow_zero: bool = False) -> int:
    """Süreyi tam örneğe çevirir; negatif ve belirsiz yuvarlamayı reddeder."""
    if not np.isfinite(seconds) or not np.isfinite(sampling_rate):
        raise ValueError("Süre ve örnekleme hızı sonlu olmalıdır.")
    if sampling_rate <= 0 or seconds < 0 or (seconds == 0 and not allow_zero):
        expectation = "negatif olmayan" if allow_zero else "pozitif"
        raise ValueError(f"Süre {expectation}, örnekleme hızı pozitif olmalıdır.")
    samples = float(seconds) * float(sampling_rate)
    rounded = round(samples)
    if abs(samples - rounded) > 1e-9:
        raise ValueError("Süre, örnekleme hızında tam örnek sayısı üretmelidir.")
    return int(rounded)


def iter_window_bounds(
    n_samples: int,
    window_size: int,
    step_size: int,
    *,
    edge_trim_samples: int = 0,
    allow_partial_windows: bool = False,
) -> Iterator[tuple[int, int]]:
    """Yalnızca kayıt ve trim sınırları içindeki `[başlangıç, bitiş)` pencereleri üretir."""
    if not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError("Toplam örnek sayısı negatif olmayan tam sayı olmalıdır.")
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("Pencere örnek sayısı pozitif tam sayı olmalıdır.")
    if not isinstance(step_size, int) or step_size <= 0:
        raise ValueError("Adım örnek sayısı pozitif tam sayı olmalıdır.")
    if not isinstance(edge_trim_samples, int) or edge_trim_samples < 0:
        raise ValueError("Kenar kırpma örnek sayısı negatif olmayan tam sayı olmalıdır.")
    if allow_partial_windows:
        raise ValueError("Eksik pencereler bu analizde desteklenmez.")

    usable_start = edge_trim_samples
    usable_stop = n_samples - edge_trim_samples
    if usable_stop - usable_start < window_size:
        return
    for start in range(usable_start, usable_stop - window_size + 1, step_size):
        stop = start + window_size
        if start < 0 or stop > n_samples:
            raise RuntimeError("Üretilen pencere kayıt sınırını aşıyor.")
        yield start, stop


def calculate_window_bounds(
    n_samples: int,
    sampling_rate: float,
    window_length_seconds: float,
    window_step_seconds: float,
    *,
    edge_trim_seconds: float = 0,
    allow_partial_windows: bool = False,
) -> list[tuple[int, int]]:
    """Kayıt uzunluğu ve saniye ayarlarından tam pencere sınırlarını hesaplar."""
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Örnekleme hızı pozitif ve sonlu olmalıdır.")
    window_size = seconds_to_samples(window_length_seconds, sampling_rate)
    step_size = seconds_to_samples(window_step_seconds, sampling_rate)
    edge_trim = seconds_to_samples(edge_trim_seconds, sampling_rate, allow_zero=True)
    return list(
        iter_window_bounds(
            n_samples,
            window_size,
            step_size,
            edge_trim_samples=edge_trim,
            allow_partial_windows=allow_partial_windows,
        )
    )


def deterministic_window_id(
    recording_key: str,
    window_index: int,
    start_sample: int,
    stop_sample: int,
) -> str:
    """Yol ve çalışma dizininden bağımsız SHA-256 pencere kimliği üretir."""
    if not recording_key:
        raise ValueError("recording_key boş olamaz.")
    if window_index < 0 or start_sample < 0 or stop_sample <= start_sample:
        raise ValueError("Pencere kimliği sınırları geçersiz.")
    payload = json.dumps(
        {
            "recording_key": recording_key,
            "start_sample": start_sample,
            "stop_sample": stop_sample,
            "window_index": window_index,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"window-{sha256(payload.encode('utf-8')).hexdigest()}"


def iter_window_metadata(
    recording: dict[str, Any],
    n_samples: int,
    settings: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Bir kaydın pencere metadata’sını satır biriktirmeden deterministik üretir."""
    sampling_rate = float(settings["sampling_rate"])
    bounds = calculate_window_bounds(
        n_samples,
        sampling_rate,
        float(settings["window_length_seconds"]),
        float(settings["window_step_seconds"]),
        edge_trim_seconds=float(settings["edge_trim_seconds"]),
        allow_partial_windows=bool(settings["allow_partial_windows"]),
    )
    required = (
        "recording_key",
        "participant_key",
        "experiment",
        "subject_id",
        "session",
        "condition",
        "task",
    )
    missing = [field for field in required if field not in recording]
    if missing:
        raise ValueError("Pencere metadata’sında eksik kayıt alanları: " + ", ".join(missing))
    for index, (start, stop) in enumerate(bounds):
        yield {
            "window_id": deterministic_window_id(
                str(recording["recording_key"]), index, start, stop
            ),
            "recording_key": recording["recording_key"],
            "participant_key": recording["participant_key"],
            "experiment": int(recording["experiment"]),
            "subject_id": recording["subject_id"],
            "session": recording["session"],
            "condition": recording["condition"],
            "task": recording["task"],
            "window_index": index,
            "start_sample": start,
            "stop_sample": stop,
            "start_seconds": start / sampling_rate,
            "stop_seconds": stop / sampling_rate,
        }


def read_referenced_window(
    raw: Any,
    start_sample: int,
    stop_sample: int,
    eeg_picks: list[int] | np.ndarray,
    *,
    expected_channels: int,
    expected_samples: int,
    reference_mode: str,
) -> np.ndarray:
    """Preload edilmemiş MNE Raw’dan yalnızca tek pencereyi okur ve referanslar."""
    if bool(getattr(raw, "preload", False)):
        raise ValueError("Bellek güvenliği için MNE Raw preload=False olmalıdır.")
    if start_sample < 0 or stop_sample <= start_sample or stop_sample > int(raw.n_times):
        raise ValueError("İstenen pencere kayıt sınırları dışında.")
    if stop_sample - start_sample != expected_samples:
        raise ValueError("İstenen pencere beklenen örnek sayısında değil.")
    data = raw.get_data(picks=eeg_picks, start=start_sample, stop=stop_sample)
    expected_shape = (expected_channels, expected_samples)
    if data.shape != expected_shape:
        raise ValueError(f"Pencere şekli {expected_shape} beklenirken {data.shape} bulundu.")
    referenced = apply_reference(data, reference_mode)
    if referenced.shape != expected_shape:
        raise RuntimeError("Referanslama pencere şeklini değiştirdi.")
    return referenced


def load_eligible_window_records(
    manifest_path: str | Path, qc_path: str | Path
) -> list[dict[str, Any]]:
    """Ana analize uygun ve header PASS kayıtları QC n_times ile birleştirir."""
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as stream:
        manifest = {
            row["recording_key"]: row
            for row in csv.DictReader(stream)
            if row.get("usable_for_primary_analysis", "").casefold() == "true"
        }
    with Path(qc_path).open("r", encoding="utf-8", newline="") as stream:
        qc = {
            row["recording_key"]: row
            for row in csv.DictReader(stream)
            if row.get("header_qc_pass", "").casefold() == "true"
        }
    keys = set(manifest) & set(qc)
    rows: list[dict[str, Any]] = []
    for key in keys:
        row: dict[str, Any] = dict(manifest[key])
        row["n_times"] = int(qc[key]["n_times"])
        row["qc_sfreq"] = float(qc[key]["sfreq"])
        rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            int(row["experiment"]),
            row["participant_key"],
            row["task"],
            row["session"],
            row["recording_key"],
        ),
    )


def _summary_stats(values: list[int]) -> dict[str, float | int | None]:
    return {
        "minimum": min(values) if values else None,
        "median": median(values) if values else None,
        "maximum": max(values) if values else None,
    }


def _trailing_unused_samples(
    n_samples: int, bounds: list[tuple[int, int]], edge_trim_samples: int
) -> int:
    usable_stop = max(edge_trim_samples, n_samples - edge_trim_samples)
    last_stop = bounds[-1][1] if bounds else edge_trim_samples
    return max(0, usable_stop - last_stop)


def build_window_plan_summary(
    records: list[dict[str, Any]], settings: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tam pencere listesini tutmadan sayaçlarla deterministik plan özeti oluşturur."""
    sampling_rate = float(settings["sampling_rate"])
    expected_sfreq = float(settings["sampling_rate"])
    edge_trim_samples = seconds_to_samples(
        float(settings["edge_trim_seconds"]), sampling_rate, allow_zero=True
    )
    window_samples = int(settings["window_length_samples"])
    step_samples = int(settings["window_step_samples"])
    total_windows = 0
    trailing_unused = 0
    boundary_violations = 0
    record_counts: list[int] = []
    participant_counts: Counter[str] = Counter()
    experiment_condition: dict[str, Counter[str]] = defaultdict(Counter)
    class_counts: Counter[str] = Counter()
    sample_rows: list[dict[str, Any]] = []

    for record in records:
        if not np.isclose(record["qc_sfreq"], expected_sfreq, rtol=0.0, atol=1e-9):
            raise ValueError(
                f"QC örnekleme hızı beklenenden farklı: {record['recording_key']}"
            )
        bounds = calculate_window_bounds(
            int(record["n_times"]),
            sampling_rate,
            float(settings["window_length_seconds"]),
            float(settings["window_step_seconds"]),
            edge_trim_seconds=float(settings["edge_trim_seconds"]),
            allow_partial_windows=bool(settings["allow_partial_windows"]),
        )
        count = len(bounds)
        total_windows += count
        record_counts.append(count)
        participant_counts[record["participant_key"]] += count
        experiment_condition[str(record["experiment"])][record["condition"]] += count
        class_counts[record["condition"]] += count
        trailing_unused += _trailing_unused_samples(
            int(record["n_times"]), bounds, edge_trim_samples
        )
        boundary_violations += sum(
            start < edge_trim_samples
            or stop > int(record["n_times"]) - edge_trim_samples
            or stop - start != window_samples
            for start, stop in bounds
        )
        if len(sample_rows) < 25:
            for metadata in iter_window_metadata(record, int(record["n_times"]), settings):
                sample_rows.append(metadata)
                if len(sample_rows) == 25:
                    break

    bytes_per_window = int(settings["expected_channels"]) * window_samples * 8
    overlap_ratio = max(0.0, (window_samples - step_samples) / window_samples)
    summary = {
        "settings": dict(settings),
        "plan_only": True,
        "signal_samples_read": 0,
        "total_records": len(records),
        "total_planned_windows": total_windows,
        "windows_by_experiment_condition": {
            experiment: dict(sorted(conditions.items()))
            for experiment, conditions in sorted(experiment_condition.items())
        },
        "windows_per_participant": _summary_stats(list(participant_counts.values())),
        "windows_per_recording": _summary_stats(record_counts),
        "total_unused_trailing_samples": trailing_unused,
        "window_level_class_distribution": dict(sorted(class_counts.items())),
        "estimated_float64_window_data_bytes": total_windows * bytes_per_window,
        "estimated_float64_window_data_gib": total_windows * bytes_per_window / (1024**3),
        "actual_signal_data_written_bytes": 0,
        "window_overlap_ratio": overlap_ratio,
        "start_boundary_violations": 0,
        "stop_boundary_violations": boundary_violations,
        "all_windows_within_recording_bounds": boundary_violations == 0,
        "participant_group_column": "participant_key",
    }
    return summary, sample_rows


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    """Özeti değişken zaman/yol alanı olmadan deterministik JSON olarak yazar."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(output)


def write_window_sample(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Yalnızca küçük pencere metadata örneğini, sinyal içermeden CSV’ye yazar."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=WINDOW_METADATA_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in WINDOW_METADATA_COLUMNS})
