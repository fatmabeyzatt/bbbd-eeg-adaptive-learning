"""Near-zero işlenmiş EEG artefaktları için eşli, örtüşme güvenli manifest üret."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

from bbbd_eeg.config import load_config
from bbbd_eeg.full_feature_extraction import file_sha256, write_atomic_json
from bbbd_eeg.invalid_window_diagnostics import assert_portable_payload
from bbbd_eeg.window_exclusions import (
    POLICY_NAME,
    build_full_window_plan,
    build_paired_overlap_safe_exclusions,
    enrich_exclusion_summary,
    exclusion_csv_bytes,
    write_exclusion_manifest,
)
from bbbd_eeg.windowing import load_eligible_window_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=POLICY_NAME)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/metadata/eeg_manifest.csv")
    parser.add_argument("--qc", default="data/metadata/eeg_header_qc.csv")
    parser.add_argument(
        "--invalid-details", default="outputs/metrics/invalid_window_details.csv"
    )
    parser.add_argument("--partial", default="outputs/features/features.csv.partial")
    parser.add_argument("--checkpoint", default="outputs/features/features_checkpoint.json")
    parser.add_argument("--output", default="data/metadata/window_exclusions.csv")
    parser.add_argument(
        "--summary-output", default="outputs/metrics/window_exclusion_summary.json"
    )
    return parser


def _load_sources(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 154:
        raise ValueError(f"154 teşhis satırı beklenirken {len(rows)} bulundu.")
    if any(row["diagnosis"] != "near_zero_before_car" for row in rows):
        raise ValueError("Kaynak teşhislerin tamamı near_zero_before_car değil.")
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    protected = [Path(args.partial), Path(args.checkpoint), Path(args.invalid_details)]
    before = {path.name: file_sha256(path) for path in protected}
    config_hash_before = file_sha256(args.config)
    config = load_config(args.config)
    epsilon_before = float(config["feature_extraction"]["epsilon"])
    if epsilon_before != 1.0e-30:
        raise ValueError("Dışlama manifesti doğrulanmış epsilon=1e-30 politikasını gerektirir.")
    records = load_eligible_window_records(args.manifest, args.qc)
    if len(records) != 588:
        raise ValueError(f"588 uygun kayıt beklenirken {len(records)} bulundu.")
    plan = build_full_window_plan(records, config["windowing"])
    if len(plan) != 81_532:
        raise ValueError(f"81.532 pencere beklenirken {len(plan)} bulundu.")
    original_classes = Counter(row["condition"] for row in plan)
    expected_classes = {"attentive": 40_766, "distracted_dual_task": 40_766}
    if dict(sorted(original_classes.items())) != expected_classes:
        raise ValueError(f"Tam plan sınıf dağılımı geçersiz: {dict(original_classes)}")

    sources = _load_sources(args.invalid_details)
    exclusions, base = build_paired_overlap_safe_exclusions(plan, sources)
    summary = enrich_exclusion_summary(base, plan, exclusions)
    first_bytes = exclusion_csv_bytes(exclusions)
    regenerated, regenerated_base = build_paired_overlap_safe_exclusions(
        list(reversed(plan)), list(reversed(sources))
    )
    regenerated_summary = enrich_exclusion_summary(regenerated_base, plan, regenerated)
    second_bytes = exclusion_csv_bytes(regenerated)
    if first_bytes != second_bytes or summary != regenerated_summary:
        raise RuntimeError("Dışlama manifesti deterministik yeniden üretilemedi.")
    manifest_hash = write_exclusion_manifest(exclusions, args.output)
    if manifest_hash != file_sha256(args.output):
        raise RuntimeError("Yazılan dışlama manifesti SHA-256 doğrulaması başarısız.")

    after = {path.name: file_sha256(path) for path in protected}
    config_hash_after = file_sha256(args.config)
    if before != after:
        raise RuntimeError("Partial/checkpoint/invalid detay dosyası değişti.")
    if config_hash_before != config_hash_after:
        raise RuntimeError("Config veya epsilon dışlama üretiminde değişti.")
    reason_counts = Counter(
        reason
        for row in exclusions
        for reason in str(row["exclusion_reasons"]).split(";")
    )
    summary.update(
        {
            "manifest_sha256": manifest_hash,
            "deterministic_second_sha256": file_sha256(args.output),
            "deterministic_hash_match": True,
            "reason_membership_counts": dict(sorted(reason_counts.items())),
            "source_invalid_manifest_count": sum(
                row["is_source_invalid"] for row in exclusions
            ),
            "overlaps_source_invalid_manifest_count": sum(
                row["overlaps_source_invalid"] for row in exclusions
            ),
            "paired_counterpart_manifest_count": sum(
                row["is_paired_counterpart"] for row in exclusions
            ),
            "protected_input_hashes_before": before,
            "protected_input_hashes_after": after,
            "protected_inputs_unchanged": True,
            "config_hash_before": config_hash_before,
            "config_hash_after": config_hash_after,
            "epsilon": epsilon_before,
            "epsilon_unchanged": True,
            "features_final_created": False,
            "completion_marker_created": False,
        }
    )
    assert_portable_payload(summary)
    write_atomic_json(summary, args.summary_output)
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
    print(f"Dışlama manifesti: {Path(args.output).as_posix()}")
    print(f"Özet JSON: {Path(args.summary_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
