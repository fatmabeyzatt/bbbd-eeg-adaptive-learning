"""Doğrulanmış BBBD ZIP arşivlerini güvenli ve yeniden çalıştırılabilir biçimde çıkarır."""

from __future__ import annotations

import argparse
import sys

from bbbd_eeg.config import load_config, load_local_config, resolve_archive_definitions
from bbbd_eeg.data_loading import extract_archives


def build_parser() -> argparse.ArgumentParser:
    """Güvenli arşiv çıkarma komutunun seçeneklerini tanımlar."""
    parser = argparse.ArgumentParser(
        description="BBBD ZIP arşivlerini MD5 ve disk alanı kontrolüyle güvenli çıkar."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--local-config", default="configs/local.yaml")
    parser.add_argument("--experiments", nargs="+", type=int, required=True)
    parser.add_argument("--raw-root", default="data/raw")
    return parser


def _print_result(result: dict[str, object]) -> None:
    """Tek deneyin çıkarma ve envanter eşleşme özetini gösterir."""
    extracted = result["extracted"]
    sessions = extracted["session_directory_counts"]
    print(f"Deney {result['experiment']}: {result['status']}")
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
    print(
        "  Arşiv envanteri eşleşmesi: "
        f"{'MATCH' if result['comparison']['matches'] else 'MISMATCH'}"
    )


def main() -> int:
    """Tüm ön kontrollerden sonra seçili arşivleri aynı diskte atomik olarak çıkarır."""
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
        report = extract_archives(definitions, args.raw_root)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        for experiment in args.experiments:
            print(f"Deney {experiment}: FAILED", file=sys.stderr)
        print(f"HATA: {error}", file=sys.stderr)
        return 1

    print(f"Çıkarma öncesi boş alan: {report['free_space_bytes']} byte")
    print(f"Gerekli güvenli alan: {report['required_safe_space_bytes']} byte")
    for result in report["results"]:
        _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
