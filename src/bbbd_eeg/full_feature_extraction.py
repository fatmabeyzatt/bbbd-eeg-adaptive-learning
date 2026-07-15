"""Güvenli, devam ettirilebilir ve doğrulanabilir tam EEG özellik çıkarımı."""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import time
from typing import Any

import numpy as np

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS, INVALID_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


FULL_EXPECTATIONS = {
    "record_count": 588,
    "row_count": 81_532,
    "column_count": 80,
    "feature_count": 65,
    "metadata_count": 15,
    "class_counts": {"attentive": 40_766, "distracted_dual_task": 40_766},
    "experiment_counts": {"2": 33_946, "3": 47_586},
    "participant_count": 58,
}
WELCH_KEYS = (
    "method", "nperseg", "noverlap", "nfft", "window", "detrend", "scaling", "average"
)
WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def feature_schema_sha256(schema: list[str] | None = None) -> str:
    names = schema or feature_names()
    payload = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def build_input_hashes(
    config_path: str | Path,
    manifest_path: str | Path,
    qc_path: str | Path,
    regions_path: str | Path,
) -> dict[str, str]:
    return {
        "config_hash": file_sha256(config_path),
        "manifest_hash": file_sha256(manifest_path),
        "qc_hash": file_sha256(qc_path),
        "channel_regions_hash": file_sha256(regions_path),
        "feature_schema_hash": feature_schema_sha256(),
    }


def write_atomic_json(payload: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(20):
        try:
            os.replace(temporary, output)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))
    legacy_temporary = output.with_suffix(output.suffix + ".tmp")
    if legacy_temporary.exists() and legacy_temporary != temporary:
        legacy_temporary.unlink()


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint JSON nesnesi olmalıdır.")
    return payload


def validate_checkpoint_hashes(
    checkpoint: dict[str, Any], expected_hashes: dict[str, str]
) -> None:
    actual = checkpoint.get("input_hashes")
    if actual != expected_hashes:
        mismatched = sorted(
            key for key, value in expected_hashes.items()
            if not isinstance(actual, dict) or actual.get(key) != value
        )
        raise ValueError("Resume girdi hash uyuşmazlığı: " + ", ".join(mismatched))


def _assert_portable_row(row: dict[str, Any]) -> None:
    for value in row.values():
        if not isinstance(value, str):
            continue
        if value.startswith("/") or WINDOWS_ABSOLUTE_PATH.match(value):
            raise ValueError("Tam özellik çıktısına mutlak yol yazılamaz.")


class ResumableFeatureOutputs:
    """CSV satırlarını partial dosyalara artımlı yazıp kayıt sınırında checkpoint alır."""

    def __init__(
        self,
        final_path: str | Path,
        invalid_path: str | Path,
        checkpoint_path: str | Path,
        input_hashes: dict[str, str],
        *,
        resume: bool = False,
    ) -> None:
        self.final_path = Path(final_path)
        self.partial_path = self.final_path.with_suffix(self.final_path.suffix + ".partial")
        self.invalid_final_path = Path(invalid_path)
        self.invalid_partial_path = self.invalid_final_path.with_suffix(
            self.invalid_final_path.suffix + ".partial"
        )
        self.checkpoint_path = Path(checkpoint_path)
        self.feature_columns = BENCHMARK_METADATA_COLUMNS + tuple(feature_names())
        self.invalid_columns = INVALID_COLUMNS
        self.input_hashes = dict(input_hashes)
        self.seen_window_ids: set[str] = set()
        self.valid_count = 0
        self.invalid_count = 0
        self.completed_recording_keys: list[str] = []
        self.cumulative_processing_seconds = 0.0
        for path in (self.final_path, self.invalid_final_path, self.checkpoint_path):
            path.parent.mkdir(parents=True, exist_ok=True)

        if resume:
            self._open_resume()
        else:
            self._open_fresh()

    def _open_fresh(self) -> None:
        stale = [
            path for path in (self.partial_path, self.invalid_partial_path, self.checkpoint_path)
            if path.exists()
        ]
        if stale:
            raise FileExistsError("Yarım çıktı mevcut; devam etmek için --resume kullanın.")
        self._feature_stream = self.partial_path.open("x", encoding="utf-8", newline="")
        self._invalid_stream = self.invalid_partial_path.open("x", encoding="utf-8", newline="")
        self._feature_writer = self._make_writer(self._feature_stream, self.feature_columns)
        self._invalid_writer = self._make_writer(self._invalid_stream, self.invalid_columns)
        self._feature_writer.writeheader()
        self._invalid_writer.writeheader()

    def _open_resume(self) -> None:
        if not all(
            path.is_file()
            for path in (self.partial_path, self.invalid_partial_path, self.checkpoint_path)
        ):
            raise FileNotFoundError("Resume için partial özellik, partial invalid ve checkpoint gerekir.")
        checkpoint = read_checkpoint(self.checkpoint_path)
        validate_checkpoint_hashes(checkpoint, self.input_hashes)
        feature_bytes = int(checkpoint["feature_partial_bytes"])
        invalid_bytes = int(checkpoint["invalid_partial_bytes"])
        self._truncate(self.partial_path, feature_bytes)
        self._truncate(self.invalid_partial_path, invalid_bytes)
        self.valid_count = self._scan_existing(self.partial_path, self.feature_columns)
        self.invalid_count = self._scan_existing(self.invalid_partial_path, self.invalid_columns)
        if self.valid_count != int(checkpoint["valid_window_count"]):
            raise ValueError("Checkpoint valid satır sayısı partial CSV ile uyuşmuyor.")
        if self.invalid_count != int(checkpoint["invalid_window_count"]):
            raise ValueError("Checkpoint invalid satır sayısı partial CSV ile uyuşmuyor.")
        self.completed_recording_keys = list(checkpoint["completed_recording_keys"])
        self.cumulative_processing_seconds = float(
            checkpoint.get("cumulative_processing_seconds", 0.0)
        )
        self._feature_stream = self.partial_path.open("a", encoding="utf-8", newline="")
        self._invalid_stream = self.invalid_partial_path.open("a", encoding="utf-8", newline="")
        self._feature_writer = self._make_writer(self._feature_stream, self.feature_columns)
        self._invalid_writer = self._make_writer(self._invalid_stream, self.invalid_columns)

    @staticmethod
    def _make_writer(stream: Any, columns: tuple[str, ...]) -> csv.DictWriter:
        return csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")

    @staticmethod
    def _truncate(path: Path, byte_count: int) -> None:
        if byte_count <= 0 or byte_count > path.stat().st_size:
            raise ValueError("Checkpoint partial byte ofseti geçersiz.")
        with path.open("r+b") as stream:
            stream.truncate(byte_count)

    def _scan_existing(self, path: Path, columns: tuple[str, ...]) -> int:
        count = 0
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != columns:
                raise ValueError("Resume partial CSV sütun şeması uyuşmuyor.")
            for row in reader:
                window_id = row["window_id"]
                if window_id in self.seen_window_ids:
                    raise ValueError(f"Duplicate window_id reddedildi: {window_id}")
                self.seen_window_ids.add(window_id)
                count += 1
        return count

    def _claim(self, metadata: dict[str, Any]) -> None:
        window_id = str(metadata.get("window_id", ""))
        if not window_id:
            raise ValueError("window_id eksik.")
        if window_id in self.seen_window_ids:
            raise ValueError(f"Duplicate window_id reddedildi: {window_id}")
        self.seen_window_ids.add(window_id)

    def write_valid(self, metadata: dict[str, Any], features: dict[str, float]) -> None:
        schema = feature_names()
        if list(features) != schema or len(schema) != 65:
            raise ValueError("Tam özellik satırı doğrulanmış 65 özellik şemasıyla uyuşmuyor.")
        if not np.isfinite(np.asarray(list(features.values()), dtype=float)).all():
            raise ValueError("Tam özellik satırındaki bütün özellikler sonlu olmalıdır.")
        self._claim(metadata)
        row = {column: metadata[column] for column in BENCHMARK_METADATA_COLUMNS}
        row.update(features)
        _assert_portable_row(row)
        self._feature_writer.writerow(row)
        self.valid_count += 1

    def write_invalid(self, metadata: dict[str, Any], reason: str) -> None:
        if not reason:
            raise ValueError("Invalid pencere nedeni boş olamaz.")
        self._claim(metadata)
        row = {column: metadata[column] for column in BENCHMARK_METADATA_COLUMNS}
        row["invalid_reason"] = reason
        _assert_portable_row(row)
        self._invalid_writer.writerow(row)
        self.invalid_count += 1

    def checkpoint(
        self,
        completed_recording_keys: list[str],
        cumulative_processing_seconds: float | None = None,
    ) -> dict[str, Any]:
        if len(completed_recording_keys) != len(set(completed_recording_keys)):
            raise ValueError("Checkpoint tamamlanan kayıt listesi duplicate içeriyor.")
        self._flush()
        self.completed_recording_keys = list(completed_recording_keys)
        if cumulative_processing_seconds is not None:
            self.cumulative_processing_seconds = float(cumulative_processing_seconds)
        payload = {
            "status": "in_progress",
            "input_hashes": self.input_hashes,
            "completed_recording_keys": self.completed_recording_keys,
            "completed_record_count": len(self.completed_recording_keys),
            "valid_window_count": self.valid_count,
            "invalid_window_count": self.invalid_count,
            "unique_window_count": len(self.seen_window_ids),
            "cumulative_processing_seconds": self.cumulative_processing_seconds,
            "feature_partial_bytes": self.partial_path.stat().st_size,
            "invalid_partial_bytes": self.invalid_partial_path.stat().st_size,
        }
        write_atomic_json(payload, self.checkpoint_path)
        return payload

    def _flush(self) -> None:
        for stream in (self._feature_stream, self._invalid_stream):
            stream.flush()
            os.fsync(stream.fileno())

    def close(self) -> None:
        for stream in (self._feature_stream, self._invalid_stream):
            if not stream.closed:
                stream.flush()
                stream.close()


def count_invalid_windows(path: str | Path) -> tuple[int, dict[str, int]]:
    reasons: Counter[str] = Counter()
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != INVALID_COLUMNS:
            raise ValueError("Invalid pencere CSV şeması uyuşmuyor.")
        for row in reader:
            reasons[row["invalid_reason"]] += 1
    return sum(reasons.values()), dict(sorted(reasons.items()))


def validate_full_feature_csv(
    path: str | Path,
    invalid_path: str | Path,
    windowing: dict[str, Any],
    *,
    expectations: dict[str, Any] | None = None,
    ratio_threshold: float = 100.0,
    strict_expectations: bool = True,
) -> dict[str, Any]:
    """CSV'yi satır satır okuyup şema, plan, sayım ve özellik kalitesini doğrular."""
    expected = expectations or FULL_EXPECTATIONS
    schema = feature_names()
    columns = BENCHMARK_METADATA_COLUMNS + tuple(schema)
    values = np.empty((int(expected["row_count"]), len(schema)), dtype=np.float64)
    seen: set[str] = set()
    classes: Counter[str] = Counter()
    experiments: Counter[str] = Counter()
    participants: Counter[str] = Counter()
    row_count = 0
    absolute_path_count = 0
    boundary_mismatch_count = 0
    step = int(windowing["window_step_samples"])
    length = int(windowing["window_length_samples"])
    sfreq = float(windowing["sampling_rate"])
    edge = round(float(windowing["edge_trim_seconds"]) * sfreq)
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError("Tam özellik CSV sütun sırası doğrulanmış 80 sütunla uyuşmuyor.")
        for row in reader:
            if row_count >= values.shape[0]:
                raise ValueError("Tam özellik CSV beklenenden fazla satır içeriyor.")
            window_id = row["window_id"]
            if window_id in seen:
                raise ValueError(f"Duplicate window_id reddedildi: {window_id}")
            seen.add(window_id)
            absolute_path_count += any(
                value.startswith("/") or bool(WINDOWS_ABSOLUTE_PATH.match(value))
                for value in row.values()
            )
            index = int(row["window_index"])
            start = int(row["start_sample"])
            stop = int(row["stop_sample"])
            expected_start = edge + index * step
            boundary_mismatch_count += (
                start != expected_start
                or stop != start + length
                or not np.isclose(float(row["start_seconds"]), start / sfreq)
                or not np.isclose(float(row["stop_seconds"]), stop / sfreq)
            )
            feature_values = np.asarray([float(row[name]) for name in schema], dtype=float)
            values[row_count] = feature_values
            classes[row["condition"]] += 1
            experiments[str(row["experiment"])] += 1
            participants[row["participant_key"]] += 1
            row_count += 1
    expectation_mismatches: dict[str, Any] = {}
    if row_count != int(expected["row_count"]):
        expectation_mismatches["row_count"] = {
            "expected": int(expected["row_count"]), "actual": row_count
        }
    if len(seen) != row_count:
        raise ValueError("Tam özellik CSV benzersiz window_id sayısı uyuşmuyor.")
    actual_classes = dict(sorted(classes.items()))
    actual_experiments = dict(sorted(experiments.items()))
    if actual_classes != expected["class_counts"]:
        expectation_mismatches["class_counts"] = {
            "expected": expected["class_counts"], "actual": actual_classes
        }
    if actual_experiments != expected["experiment_counts"]:
        expectation_mismatches["experiment_counts"] = {
            "expected": expected["experiment_counts"], "actual": actual_experiments
        }
    if len(participants) != int(expected["participant_count"]):
        raise ValueError(f"participant_key sayısı geçersiz: {len(participants)}")
    if absolute_path_count or boundary_mismatch_count:
        raise ValueError(
            f"Metadata doğrulaması başarısız: absolute={absolute_path_count}, "
            f"boundary={boundary_mismatch_count}"
        )
    values = values[:row_count]
    finite = np.isfinite(values)
    nonfinite_count = int(values.size - np.count_nonzero(finite))
    if nonfinite_count:
        raise ValueError(f"Özelliklerde NaN/Inf bulundu: {nonfinite_count}")
    quantiles = np.quantile(values, [0.01, 0.5, 0.99], axis=0)
    minima = values.min(axis=0)
    maxima = values.max(axis=0)
    means = values.mean(axis=0)
    deviations = values.std(axis=0)
    stats = {
        name: {
            "min": float(minima[index]),
            "q01": float(quantiles[0, index]),
            "median": float(quantiles[1, index]),
            "q99": float(quantiles[2, index]),
            "max": float(maxima[index]),
            "mean": float(means[index]),
            "standard_deviation": float(deviations[index]),
        }
        for index, name in enumerate(schema)
    }
    constant = [name for index, name in enumerate(schema) if minima[index] == maxima[index]]
    ratio_indices = [index for index, name in enumerate(schema) if name.endswith("_ratio")]
    ratio_counts = {
        schema[index]: int(np.count_nonzero(np.abs(values[:, index]) > ratio_threshold))
        for index in ratio_indices
    }
    invalid_count, invalid_reasons = count_invalid_windows(invalid_path)
    participant_values = list(participants.values())
    result = {
        "row_count": row_count,
        "column_count": len(columns),
        "metadata_count": len(BENCHMARK_METADATA_COLUMNS),
        "feature_count": len(schema),
        "unique_window_count": len(seen),
        "duplicate_window_count": row_count - len(seen),
        "class_counts": dict(sorted(classes.items())),
        "experiment_counts": dict(sorted(experiments.items())),
        "participant_count": len(participants),
        "windows_per_participant": {
            "minimum": min(participant_values),
            "median": float(median(participant_values)),
            "maximum": max(participant_values),
        },
        "nonfinite_feature_count": nonfinite_count,
        "constant_features": constant,
        "absolute_path_count": absolute_path_count,
        "window_plan_mismatch_count": boundary_mismatch_count,
        "invalid_window_count": invalid_count,
        "invalid_reason_counts": invalid_reasons,
        "feature_statistics": stats,
        "extreme_ratio_summary": {
            "absolute_threshold": ratio_threshold,
            "counts_by_feature": ratio_counts,
            "total_count": sum(ratio_counts.values()),
        },
        "expectation_mismatches": expectation_mismatches,
    }
    if strict_expectations and expectation_mismatches:
        raise ValueError(
            "Tam özellik beklenen sayımları uyuşmuyor: "
            + ", ".join(sorted(expectation_mismatches))
        )
    return result


def build_completion_marker(
    validation: dict[str, Any],
    input_hashes: dict[str, str],
    feature_csv_hash: str,
    settings: dict[str, Any],
    reference_mode: str,
) -> dict[str, Any]:
    return {
        "feature_schema_version": int(settings["feature_schema_version"]),
        "feature_count": validation["feature_count"],
        "metadata_count": validation["metadata_count"],
        "row_count": validation["row_count"],
        "unique_window_count": validation["unique_window_count"],
        "class_counts": validation["class_counts"],
        "experiment_counts": validation["experiment_counts"],
        "participant_count": validation["participant_count"],
        "reference_mode": reference_mode,
        "welch_settings": {key: settings[key] for key in WELCH_KEYS},
        **input_hashes,
        "features_csv_sha256": feature_csv_hash,
        "invalid_window_count": validation["invalid_window_count"],
    }


def promote_partial_outputs(
    feature_partial: str | Path,
    feature_final: str | Path,
    invalid_partial: str | Path,
    invalid_final: str | Path,
) -> None:
    """Doğrulanmış partial dosyaları, mevcut nihai çıktıya dokunmadan atomik taşır."""
    source_feature = Path(feature_partial)
    target_feature = Path(feature_final)
    source_invalid = Path(invalid_partial)
    target_invalid = Path(invalid_final)
    if target_feature.exists() or target_invalid.exists():
        raise FileExistsError("Nihai çıktının üzerine yazma reddedildi.")
    if not source_feature.is_file() or not source_invalid.is_file():
        raise FileNotFoundError("Nihai taşıma için iki partial çıktı da gereklidir.")
    source_invalid.rename(target_invalid)
    source_feature.rename(target_feature)


def verify_completed_output(
    final_path: str | Path,
    marker_path: str | Path,
    input_hashes: dict[str, str],
    settings: dict[str, Any],
    reference_mode: str,
) -> dict[str, Any] | None:
    final = Path(final_path)
    marker_file = Path(marker_path)
    if not final.exists() and not marker_file.exists():
        return None
    if not final.is_file() or not marker_file.is_file():
        raise FileExistsError("Nihai özellik CSV/marker çifti eksik; otomatik üzerine yazma reddedildi.")
    marker = read_checkpoint(marker_file)
    expected_fields = {
        "feature_schema_version": int(settings["feature_schema_version"]),
        "feature_count": FULL_EXPECTATIONS["feature_count"],
        "metadata_count": FULL_EXPECTATIONS["metadata_count"],
        "row_count": FULL_EXPECTATIONS["row_count"],
        "unique_window_count": FULL_EXPECTATIONS["row_count"],
        "class_counts": FULL_EXPECTATIONS["class_counts"],
        "experiment_counts": FULL_EXPECTATIONS["experiment_counts"],
        "participant_count": FULL_EXPECTATIONS["participant_count"],
        "reference_mode": reference_mode,
        "welch_settings": {key: settings[key] for key in WELCH_KEYS},
        "invalid_window_count": 0,
        **input_hashes,
    }
    mismatched = [key for key, value in expected_fields.items() if marker.get(key) != value]
    if mismatched:
        raise ValueError("Completion marker doğrulaması başarısız: " + ", ".join(mismatched))
    if marker.get("features_csv_sha256") != file_sha256(final):
        raise ValueError("Nihai features.csv SHA-256 marker ile uyuşmuyor.")
    return marker
