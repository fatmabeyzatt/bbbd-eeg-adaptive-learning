"""BBBD ZIP arşivlerini ve güvenle çıkarılmış veri klasörlerini inceleyen araç."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bbbd_eeg.config import load_config, load_local_config, resolve_archive_definitions
from bbbd_eeg.data_loading import (
    ExtractionVerificationError,
    compare_extracted_to_archive,
    inspect_archive,
    inspect_raw_dataset,
)


ARCHIVE_OUTPUT_PATH = Path("outputs/metrics/archive_inventory.json")
EXTRACTED_OUTPUT_PATH = Path("outputs/metrics/extracted_inventory.json")


def _print_archive_summary(report: dict[str, Any]) -> None:
    """Büyük dosya envanterini basmadan arşiv doğrulama özetini gösterir."""
    sessions = report["session_directory_counts"]
    print(f"Deney {report['experiment']}: {report['archive_name']}")
    print(f"  Boyut: {report['size_bytes']} byte ({report['size_gb']:.6f} GB)")
    print(
        f"  MD5: {report['calculated_md5']} "
        f"(beklenen {report['expected_md5']}) [{report['md5_status']}]"
    )
    print(
        f"  ZIP: okunabilir={report['zip_readable']}, "
        f"güvenlik={report['zip_security_status']}"
    )
    print(
        "  Tahmini açılmış boyut: "
        f"{report['total_uncompressed_bytes']} byte "
        f"({report['estimated_uncompressed_gb']:.6f} GB)"
    )
    print(
        f"  Katılımcı={report['participant_count']}, "
        f"ses-01={sessions['ses-01']}, ses-02={sessions['ses-02']}"
    )
    print(
        f"  BDF: ham={report['raw_bdf_count']}, "
        f"derivatives={report['derivative_bdf_count']}"
    )
    missing = report["bids_components"]["missing"]
    print(f"  Eksik temel BIDS bileşenleri: {', '.join(missing) if missing else 'yok'}")


def _print_extracted_summary(report: dict[str, Any]) -> None:
    """Çıkarılmış deney klasörünün arşiv karşılaştırmalı özetini gösterir."""
    extracted = report["extracted"]
    sessions = extracted["session_directory_counts"]
    print(f"Deney {report['experiment']}: {extracted['dataset_name']}")
    print(
        f"  Dosya={extracted['inventory']['file_count']}, "
        f"boyut={extracted['total_file_bytes']} byte"
    )
    print(
        f"  Katılımcı={extracted['participant_count']}, "
        f"ses-01={sessions['ses-01']}, ses-02={sessions['ses-02']}"
    )
    print(
        f"  BDF: ham={extracted['raw_bdf_count']}, "
        f"derivatives={extracted['derivative_bdf_count']}"
    )
    missing = extracted["bids_components"]["missing"]
    print(f"  Eksik temel BIDS bileşenleri: {', '.join(missing) if missing else 'yok'}")
    print(
        "  Arşiv envanteri eşleşmesi: "
        f"{'MATCH' if report['comparison']['matches'] else 'MISMATCH'}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Komut satırı seçeneklerini tanımlar."""
    parser = argparse.ArgumentParser(
        description="BBBD ZIP arşivlerini veya çıkarılmış klasörleri incele."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--local-config", default="configs/local.yaml")
    parser.add_argument("--experiments", nargs="+", type=int)
    parser.add_argument("--raw-root", default="data/raw")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--inspect-archives",
        action="store_true",
        help="Yapılandırılmış ZIP arşivlerini doğrular.",
    )
    mode.add_argument(
        "--inspect-extracted",
        action="store_true",
        help="Çıkarılmış klasörleri arşiv envanteriyle karşılaştırır.",
    )
    parser.add_argument("--output")
    return parser


def main() -> int:
    """Seçilen kaynağı inceler ve mutlak yol içermeyen JSON raporu yazar."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()

    try:
        project_config = load_config(args.config)
        local_config = load_local_config(args.local_config)
        definitions = resolve_archive_definitions(
            project_config, local_config, experiments=args.experiments
        )
        archive_reports = [
            inspect_archive(
                definition["path"],
                definition["expected_md5"],
                definition["experiment"],
            )
            for definition in definitions
        ]

        if args.inspect_archives:
            payload: dict[str, Any] = {"archives": archive_reports}
            output_path = Path(args.output) if args.output else ARCHIVE_OUTPUT_PATH
            summaries = archive_reports
        else:
            extracted_reports: list[dict[str, Any]] = []
            for definition, archive_report in zip(definitions, archive_reports, strict=True):
                extracted = inspect_raw_dataset(Path(args.raw_root) / definition["name"])
                comparison = compare_extracted_to_archive(extracted, archive_report)
                if not comparison["matches"]:
                    raise ExtractionVerificationError(
                        f"Deney {definition['experiment']} çıkarımı arşivle eşleşmiyor."
                    )
                extracted_reports.append(
                    {
                        "experiment": definition["experiment"],
                        "archive_name": archive_report["archive_name"],
                        "archive_md5": archive_report["calculated_md5"],
                        "extracted": extracted,
                        "comparison": comparison,
                    }
                )
            payload = {"extracted_datasets": extracted_reports}
            output_path = Path(args.output) if args.output else EXTRACTED_OUTPUT_PATH
            summaries = extracted_reports
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"HATA: {error}\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    for report in summaries:
        if args.inspect_archives:
            _print_archive_summary(report)
        else:
            _print_extracted_summary(report)
    print(f"Envanter yazıldı: {output_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
