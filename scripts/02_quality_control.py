"""Manifestte uygun işlenmiş BBBD BDF kayıtlarında MNE header QC çalıştırır."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

from bbbd_eeg.config import load_config
from bbbd_eeg.quality_control import (
    build_qc_summary,
    run_header_qc,
    write_qc_csv,
    write_qc_summary,
)


DEFAULT_MANIFEST_PATH = Path("data/metadata/eeg_manifest.csv")
DEFAULT_QC_PATH = Path("data/metadata/eeg_header_qc.csv")
DEFAULT_SUMMARY_PATH = Path("outputs/metrics/eeg_header_qc_summary.json")


def build_parser() -> argparse.ArgumentParser:
    """MNE header kalite kontrol komutunun seçeneklerini tanımlar."""
    parser = argparse.ArgumentParser(
        description="İşlenmiş BDF header ve üç kısa bölümünü preload etmeden denetle."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--output", default=str(DEFAULT_QC_PATH))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_PATH))
    parser.add_argument("--limit", type=int)
    return parser


def _print_summary(summary: dict[str, object], limit: int | None) -> None:
    """QC sonuçlarını terminalde kısa ve denetlenebilir biçimde raporlar."""
    mode = f"pilot limit={limit}" if limit is not None else "tam kontrol"
    print(f"QC modu: {mode}")
    print(
        f"Kayıt={summary['checked_records']}, PASS={summary['pass_records']}, "
        f"FAIL={summary['fail_records']}"
    )
    print(f"Deney/koşul dağılımı={summary['pass_fail_by_experiment_condition']}")
    print(f"Örnekleme frekansı={summary['sfreq_distribution']}")
    print(f"Toplam kanal sayısı={summary['total_channel_count_distribution']}")
    print(f"EEG kanal sayısı={summary['eeg_channel_count_distribution']}")
    print(
        f"Kanal imzası: farklı={summary['distinct_channel_signature_count']}, "
        f"modal dışı kayıt={summary['nonmodal_channel_signature_records']}"
    )
    print(f"Süre özeti={summary['duration_seconds']}")
    print(f"Okunamayan={len(summary['unreadable_recording_keys'])}")
    print(f"NaN/Inf={len(summary['non_finite_recording_keys'])}")
    print(f"Düz kanal uyarısı={len(summary['flat_channel_warning_recording_keys'])}")
    print(f"Genlik uyarısı={len(summary['amplitude_warning_recording_keys'])}")
    print(
        f"QC sonrası kayıt={summary['remaining_usable_records']}, "
        f"participant_key={summary['remaining_usable_participant_keys']}"
    )
    print(f"Çalışma süresi={summary['full_control_duration_seconds']:.6f} saniye")


def main() -> int:
    """QC'yi çalıştırır; deterministik CSV ile çalışma süreli JSON özetini yazar."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        started = perf_counter()
        rows, modal_signature, signature_distribution = run_header_qc(
            args.manifest,
            args.raw_root,
            config["quality_control"],
            limit=args.limit,
        )
        runtime_seconds = perf_counter() - started
        summary = build_qc_summary(
            rows, modal_signature, signature_distribution, runtime_seconds
        )
        write_qc_csv(rows, args.output)
        write_qc_summary(summary, args.summary_output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"HATA: {error}\n")

    _print_summary(summary, args.limit)
    print(f"QC CSV yazıldı: {Path(args.output).as_posix()}")
    print(f"QC özeti yazıldı: {Path(args.summary_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
