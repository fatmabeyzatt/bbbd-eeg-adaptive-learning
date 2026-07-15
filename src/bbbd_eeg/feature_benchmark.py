"""Dengeli özellik benchmark seçimi ve atomic artımlı CSV güvenlikleri."""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.windowing import WINDOW_METADATA_COLUMNS


BENCHMARK_METADATA_COLUMNS = WINDOW_METADATA_COLUMNS + (
    "reference_mode",
    "feature_schema_version",
)
INVALID_COLUMNS = BENCHMARK_METADATA_COLUMNS + ("invalid_reason",)
CONDITION_ORDER = ("attentive", "distracted_dual_task")
ABSOLUTE_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def select_balanced_benchmark_records(
    records: list[dict[str, Any]],
    pair_counts: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deney 2'den ilk 3, Deney 3'ten ilk 2 tam koşul çiftini deterministik seçer."""
    requested = pair_counts or {2: 3, 3: 2}
    grouped: dict[tuple[int, str, str, str], dict[str, dict[str, Any]]] = {}
    for record in records:
        experiment = int(record["experiment"])
        if experiment not in requested or record["condition"] not in CONDITION_ORDER:
            continue
        key = (experiment, record["subject_id"], record["task"], record["participant_key"])
        condition_rows = grouped.setdefault(key, {})
        condition = record["condition"]
        if condition in condition_rows:
            raise ValueError(f"Benchmark seçiminde duplicate koşul kaydı: {record['recording_key']}")
        condition_rows[condition] = record

    pairs: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for experiment in sorted(requested):
        complete_keys = sorted(
            key for key, conditions in grouped.items()
            if key[0] == experiment and all(name in conditions for name in CONDITION_ORDER)
        )
        needed = requested[experiment]
        if len(complete_keys) < needed:
            raise ValueError(
                f"Deney {experiment} için {needed} tam çift gerekir; bulunan={len(complete_keys)}"
            )
        for key in complete_keys[:needed]:
            _, subject_id, task, participant_key = key
            pairs.append(
                {
                    "experiment": experiment,
                    "subject_id": subject_id,
                    "participant_key": participant_key,
                    "task": task,
                    "pair_key": f"experiment-{experiment}|{subject_id}|task-{task}",
                }
            )
            selected.extend(grouped[key][condition] for condition in CONDITION_ORDER)
    return pairs, selected


def normalized_csv_sha256(path: str | Path) -> str:
    """Platform satır sonlarından bağımsız CSV SHA-256 üretir."""
    text = Path(path).read_text(encoding="utf-8")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return sha256(normalized.encode("utf-8")).hexdigest()


def _assert_no_absolute_paths(row: dict[str, Any]) -> None:
    for value in row.values():
        if not isinstance(value, str):
            continue
        if value.startswith("/") or ABSOLUTE_WINDOWS_PATH.match(value):
            raise ValueError("Benchmark çıktısına mutlak yol yazılamaz.")


class _AtomicIncrementalCsv:
    """Satırları `.partial` dosyaya yazar ve doğrulama sonrası atomic taşır."""

    def __init__(self, final_path: str | Path, columns: tuple[str, ...]) -> None:
        self.final_path = Path(final_path)
        self.partial_path = self.final_path.with_suffix(self.final_path.suffix + ".partial")
        self.columns = columns
        self.row_count = 0
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        if self.partial_path.exists():
            self.partial_path.unlink()
        self._stream = self.partial_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(
            self._stream, fieldnames=self.columns, lineterminator="\n", extrasaction="raise"
        )
        self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        if tuple(row) != self.columns:
            raise ValueError("Benchmark CSV satır şeması veya sütun sırası geçersiz.")
        _assert_no_absolute_paths(row)
        self._writer.writerow(row)
        self.row_count += 1

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self._stream.close()

    def commit(self) -> None:
        self.close()
        self.partial_path.replace(self.final_path)

    def abort(self) -> None:
        self.close()


class BenchmarkCsvOutputs:
    """Valid/invalid pencereleri ayıran, duplicate ve toplam satır korumalı yazıcı."""

    def __init__(
        self,
        feature_path: str | Path,
        invalid_path: str | Path,
        feature_schema: list[str] | None = None,
    ) -> None:
        self.feature_schema = feature_schema or feature_names()
        if len(self.feature_schema) != 65 or len(set(self.feature_schema)) != 65:
            raise ValueError("Benchmark özellik şeması 65 benzersiz sütun içermelidir.")
        self.feature_columns = BENCHMARK_METADATA_COLUMNS + tuple(self.feature_schema)
        self.feature_writer = _AtomicIncrementalCsv(feature_path, self.feature_columns)
        self.invalid_writer = _AtomicIncrementalCsv(invalid_path, INVALID_COLUMNS)
        self.seen_window_ids: set[str] = set()

    def _claim_window_id(self, metadata: dict[str, Any]) -> None:
        window_id = str(metadata.get("window_id", ""))
        if not window_id:
            raise ValueError("Benchmark satırında window_id eksik.")
        if window_id in self.seen_window_ids:
            raise ValueError(f"Duplicate window_id reddedildi: {window_id}")
        self.seen_window_ids.add(window_id)

    def write_valid(self, metadata: dict[str, Any], features: dict[str, float]) -> None:
        if list(features) != self.feature_schema:
            raise ValueError("Özellik şeması/sırası doğrulanmış 65 sütunla uyuşmuyor.")
        values = np.asarray(list(features.values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Benchmark özelliklerinin tamamı sonlu olmalıdır.")
        self._claim_window_id(metadata)
        row = {column: metadata[column] for column in BENCHMARK_METADATA_COLUMNS}
        row.update(features)
        self.feature_writer.write(row)

    def write_invalid(self, metadata: dict[str, Any], reason: str) -> None:
        if not reason:
            raise ValueError("Invalid pencere için açıklayıcı neden gereklidir.")
        self._claim_window_id(metadata)
        row = {column: metadata[column] for column in BENCHMARK_METADATA_COLUMNS}
        row["invalid_reason"] = reason
        self.invalid_writer.write(row)

    @property
    def valid_count(self) -> int:
        return self.feature_writer.row_count

    @property
    def invalid_count(self) -> int:
        return self.invalid_writer.row_count

    def finalize(self, expected_window_count: int) -> None:
        actual = self.valid_count + self.invalid_count
        if actual != expected_window_count or len(self.seen_window_ids) != expected_window_count:
            self.abort()
            raise ValueError(
                f"Beklenen/gerçek benchmark satırı uyuşmuyor: "
                f"expected={expected_window_count}, actual={actual}"
            )
        self.feature_writer.close()
        self.invalid_writer.close()
        self.feature_writer.partial_path.replace(self.feature_writer.final_path)
        self.invalid_writer.partial_path.replace(self.invalid_writer.final_path)

    def abort(self) -> None:
        self.feature_writer.abort()
        self.invalid_writer.abort()


def experiment_condition_distribution(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for record in records:
        experiment = str(record["experiment"])
        counts.setdefault(experiment, Counter())[record["condition"]] += 1
    return {
        experiment: dict(sorted(conditions.items()))
        for experiment, conditions in sorted(counts.items())
    }


def write_atomic_json(payload: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(output)
