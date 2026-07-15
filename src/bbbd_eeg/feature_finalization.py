"""Onaylı pencere dışlamalarıyla partial özellik CSV'sini atomik finalleştirme."""

from __future__ import annotations

from collections import Counter
import csv
import os
from pathlib import Path
from typing import Any

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS, INVALID_COLUMNS
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.full_feature_extraction import WELCH_KEYS, file_sha256, read_checkpoint
from bbbd_eeg.invalid_window_diagnostics import assert_portable_payload
from bbbd_eeg.window_exclusions import EXCLUSION_COLUMNS, POLICY_NAME


FINAL_EXPECTATIONS = {
    "row_count": 81_152,
    "column_count": 80,
    "metadata_count": 15,
    "feature_count": 65,
    "class_counts": {"attentive": 40_576, "distracted_dual_task": 40_576},
    "experiment_counts": {"2": 33_946, "3": 47_206},
    "experiment_condition_counts": {
        "2": {"attentive": 16_973, "distracted_dual_task": 16_973},
        "3": {"attentive": 23_603, "distracted_dual_task": 23_603},
    },
    "participant_count": 58,
    "invalid_source_count": 154,
    "total_excluded_window_count": 380,
    "partial_exclusion_count": 226,
}


def load_window_exclusions(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != EXCLUSION_COLUMNS:
            raise ValueError("Pencere dışlama manifesti sütun şeması geçersiz.")
        rows = list(reader)
    if len(rows) != FINAL_EXPECTATIONS["total_excluded_window_count"]:
        raise ValueError("Dışlama manifesti 380 satır içermelidir.")
    if len({row["window_id"] for row in rows}) != len(rows):
        raise ValueError("Dışlama manifesti duplicate window_id içeriyor.")
    for row in rows:
        if row["exclusion_policy"] != POLICY_NAME:
            raise ValueError("Beklenmeyen pencere dışlama politikası.")
        for field in ("is_source_invalid", "overlaps_source_invalid", "is_paired_counterpart"):
            if row[field] not in {"true", "false"}:
                raise ValueError(f"Dışlama boolean alanı geçersiz: {field}")
    assert_portable_payload(rows)
    return rows


def filter_partial_with_exclusions(
    partial_path: str | Path,
    finalizing_path: str | Path,
    plan: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    *,
    expected_partial_rows: int = 81_378,
    expectations: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Partial'ı satır satır filtreler ve plan/dışlama kümelerini tam doğrular."""
    expected = expectations or FINAL_EXPECTATIONS
    partial = Path(partial_path)
    finalizing = Path(finalizing_path)
    if finalizing.exists():
        raise FileExistsError("Önceki features.csv.finalizing mevcut; üzerine yazılmadı.")
    columns = BENCHMARK_METADATA_COLUMNS + tuple(feature_names())
    plan_ids = {str(row["window_id"]) for row in plan}
    if len(plan_ids) != len(plan):
        raise ValueError("Tam pencere planı duplicate window_id içeriyor.")
    excluded_ids = {row["window_id"] for row in exclusions}
    source_ids = {
        row["window_id"] for row in exclusions if row["is_source_invalid"] == "true"
    }
    if len(source_ids) != expected["invalid_source_count"]:
        raise ValueError("Dışlama manifestinde 154 kaynak invalid bulunmalıdır.")
    if not excluded_ids <= plan_ids:
        raise ValueError("Dışlama manifestinde plan dışında ID var.")
    expected_partial_ids = plan_ids - source_ids
    expected_final_ids = plan_ids - excluded_ids
    seen_partial: set[str] = set()
    written_ids: set[str] = set()
    exclusion_occurrences: Counter[str] = Counter()
    finalizing.parent.mkdir(parents=True, exist_ok=True)
    try:
        with partial.open("r", encoding="utf-8", newline="") as source, finalizing.open(
            "x", encoding="utf-8", newline=""
        ) as target:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != columns:
                raise ValueError("Partial özellik CSV sütun sırası geçersiz.")
            writer = csv.DictWriter(target, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                window_id = row["window_id"]
                if window_id in seen_partial:
                    raise ValueError(f"Partial duplicate window_id içeriyor: {window_id}")
                seen_partial.add(window_id)
                if window_id in excluded_ids:
                    exclusion_occurrences[window_id] += 1
                    continue
                writer.writerow(row)
                written_ids.add(window_id)
            target.flush()
            os.fsync(target.fileno())
    except BaseException:
        if finalizing.exists():
            finalizing.unlink()
        raise
    if len(seen_partial) != expected_partial_rows:
        raise ValueError(f"Partial satır sayısı geçersiz: {len(seen_partial)}")
    if seen_partial != expected_partial_ids:
        missing = len(expected_partial_ids - seen_partial)
        unexpected = len(seen_partial - expected_partial_ids)
        raise ValueError(f"Partial plan-source kümesiyle uyuşmuyor: missing={missing}, unexpected={unexpected}")
    source_occurrences = sum(exclusion_occurrences[window_id] for window_id in source_ids)
    if source_occurrences != 0:
        raise ValueError("154 kaynak invalid ID partial içinde bulunmamalıdır.")
    present_exclusion_ids = excluded_ids - source_ids
    wrong_occurrences = [
        window_id for window_id in present_exclusion_ids
        if exclusion_occurrences[window_id] != 1
    ]
    if len(present_exclusion_ids) != expected["partial_exclusion_count"]:
        raise ValueError("Partial'dan çıkarılacak dışlama ID sayısı 226 değil.")
    if wrong_occurrences:
        raise ValueError(
            f"Partial dışlama ID'leri tam birer kez bulunmadı: {len(wrong_occurrences)}"
        )
    if written_ids != expected_final_ids:
        raise ValueError("Finalizing ID kümesi plan eksi dışlama kümesiyle uyuşmuyor.")
    if len(written_ids) != expected["row_count"]:
        raise ValueError(f"Finalizing satır sayısı geçersiz: {len(written_ids)}")
    return {
        "partial_row_count": len(seen_partial),
        "source_invalid_absent_count": len(source_ids),
        "partial_removed_window_count": sum(exclusion_occurrences.values()),
        "finalizing_row_count": len(written_ids),
        "finalizing_unique_window_count": len(written_ids),
        "excluded_ids_remaining_in_finalizing": len(written_ids & excluded_ids),
        "plan_minus_exclusions_match": written_ids == expected_final_ids,
    }


def write_source_invalid_log(
    exclusions: list[dict[str, Any]],
    path: str | Path,
    *,
    reference_mode: str,
    feature_schema_version: int,
) -> int:
    sources = [row for row in exclusions if row["is_source_invalid"] == "true"]
    if len(sources) != FINAL_EXPECTATIONS["invalid_source_count"]:
        raise ValueError("Invalid günlük için 154 kaynak pencere gerekir.")
    output = Path(path)
    if output.exists():
        raise FileExistsError("Invalid finalizing günlük zaten mevcut.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=INVALID_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in sources:
            payload = {column: row[column] for column in BENCHMARK_METADATA_COLUMNS[:13]}
            payload["reference_mode"] = reference_mode
            payload["feature_schema_version"] = feature_schema_version
            payload["invalid_reason"] = "near_zero_before_car"
            writer.writerow(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return len(sources)


def build_exclusion_completion_marker(
    validation: dict[str, Any],
    hashes: dict[str, str],
    settings: dict[str, Any],
    reference_mode: str,
    final_features_hash: str,
) -> dict[str, Any]:
    marker = {
        "row_count": validation["row_count"],
        "column_count": validation["column_count"],
        "metadata_count": validation["metadata_count"],
        "feature_count": validation["feature_count"],
        "unique_window_count": validation["unique_window_count"],
        "class_counts": validation["class_counts"],
        "experiment_counts": validation["experiment_counts"],
        "participant_count": validation["participant_count"],
        "invalid_source_count": FINAL_EXPECTATIONS["invalid_source_count"],
        "exclusion_policy": POLICY_NAME,
        "exclusion_manifest_sha256": hashes["exclusion_manifest_sha256"],
        "total_excluded_window_count": FINAL_EXPECTATIONS["total_excluded_window_count"],
        "overlap_safe_exclusion_count": FINAL_EXPECTATIONS["partial_exclusion_count"],
        "final_features_sha256": final_features_hash,
        "partial_sha256": hashes["partial_sha256"],
        "checkpoint_sha256": hashes["checkpoint_sha256"],
        "invalid_details_sha256": hashes["invalid_details_sha256"],
        "manifest_hash": hashes["manifest_hash"],
        "qc_hash": hashes["qc_hash"],
        "config_hash": hashes["config_hash"],
        "partial_extraction_config_hash": hashes["partial_extraction_config_hash"],
        "channel_regions_hash": hashes["channel_regions_hash"],
        "feature_schema_hash": hashes["feature_schema_hash"],
        "reference_mode": reference_mode,
        "welch_settings": {key: settings[key] for key in WELCH_KEYS},
        "feature_schema_version": int(settings["feature_schema_version"]),
    }
    assert_portable_payload(marker)
    return marker


def verify_exclusion_completed_output(
    final_path: str | Path,
    marker_path: str | Path,
    expected_hashes: dict[str, str],
    settings: dict[str, Any],
    reference_mode: str,
) -> dict[str, Any] | None:
    final = Path(final_path)
    marker_file = Path(marker_path)
    if not final.exists() and not marker_file.exists():
        return None
    if not final.is_file() or not marker_file.is_file():
        raise FileExistsError("Final CSV/marker çifti eksik; üzerine yazma reddedildi.")
    marker = read_checkpoint(marker_file)
    expected = {
        "row_count": FINAL_EXPECTATIONS["row_count"],
        "column_count": FINAL_EXPECTATIONS["column_count"],
        "metadata_count": FINAL_EXPECTATIONS["metadata_count"],
        "feature_count": FINAL_EXPECTATIONS["feature_count"],
        "unique_window_count": FINAL_EXPECTATIONS["row_count"],
        "class_counts": FINAL_EXPECTATIONS["class_counts"],
        "experiment_counts": FINAL_EXPECTATIONS["experiment_counts"],
        "participant_count": FINAL_EXPECTATIONS["participant_count"],
        "invalid_source_count": FINAL_EXPECTATIONS["invalid_source_count"],
        "exclusion_policy": POLICY_NAME,
        "total_excluded_window_count": FINAL_EXPECTATIONS["total_excluded_window_count"],
        "overlap_safe_exclusion_count": FINAL_EXPECTATIONS["partial_exclusion_count"],
        "reference_mode": reference_mode,
        "welch_settings": {key: settings[key] for key in WELCH_KEYS},
        "feature_schema_version": int(settings["feature_schema_version"]),
        **expected_hashes,
    }
    mismatched = [key for key, value in expected.items() if marker.get(key) != value]
    if mismatched:
        raise ValueError("Dışlamalı completion marker uyuşmuyor: " + ", ".join(mismatched))
    if marker.get("final_features_sha256") != file_sha256(final):
        raise ValueError("Final features.csv SHA-256 marker ile uyuşmuyor.")
    return marker
