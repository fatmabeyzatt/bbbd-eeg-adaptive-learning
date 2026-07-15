"""BBBD kanal, elektrot ve BIDS EEG yan dosya metadata'sını inceler."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from bbbd_eeg.config import load_config
from bbbd_eeg.channel_metadata import (
    inspect_channel_metadata,
    plot_electrode_layout,
    write_channel_regions,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Uygun/PASS BBBD kayıtlarının BDF kanal ve BIDS yan dosyalarını incele."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/metadata/eeg_manifest.csv")
    parser.add_argument("--qc", default="data/metadata/eeg_header_qc.csv")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument(
        "--report-output", default="outputs/metrics/channel_metadata_report.json"
    )
    parser.add_argument(
        "--figure-output", default="outputs/figures/electrode_layout.png"
    )
    parser.add_argument(
        "--regions-output", default="configs/channel_regions.yaml"
    )
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        load_config(args.config)
        report, regions, positions = inspect_channel_metadata(
            args.manifest, args.qc, args.raw_root
        )
        if not report["region_mapping_usable"]:
            raise ValueError("Bölge eşleme adayı kullanılamıyor; config üretilmedi.")
        write_report(report, args.report_output)
        write_channel_regions(regions, report["matching_mne_montage"], args.regions_output)
        plot_electrode_layout(positions, regions, args.figure_output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"HATA: {error}\n")

    print(f"Uygun + header PASS kayıt: {report['eligible_header_qc_pass_records']}")
    print(f"Kanal/sıra tutarlı: {report['channel_order_consistent']}")
    print(f"64 kanal: {', '.join(report['ordered_channel_names'])}")
    print(f"MNE montajı: {report['matching_mne_montage']}")
    print(f"Standart 3B koordinat: {report['standard_montage_coordinate_channel_count']}/64")
    print(f"Bölgeler: {report['region_counts']}")
    print(f"EEG referansı: {report['eeg_reference']}")
    print(f"BDF birimleri: {report['bdf_original_unit_distribution']}")
    print(f"MNE iç birimi: {report['mne_internal_unit_distribution']}")
    print(
        f"Bad kanal: kayıt={report['bad_channel_record_count']}, "
        f"kanal oluşumu={report['bad_channel_occurrence_count']}"
    )
    print(f"Eksik yan dosyalar: {report['missing_sidecar_counts']}")
    print(f"Metadata farklılıkları: {report['metadata_differences']}")
    print(f"Rapor: {Path(args.report_output).as_posix()}")
    print(f"Grafik: {Path(args.figure_output).as_posix()}")
    print(f"Bölge config: {Path(args.regions_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
