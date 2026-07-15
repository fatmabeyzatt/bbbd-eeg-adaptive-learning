"""Çıkarılmış BBBD Deney 2 ve 3 BDF dosyalarından kayıt manifesti oluşturur."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from bbbd_eeg.config import load_config
from bbbd_eeg.manifest import (
    build_eeg_manifest,
    discover_subject_ids,
    summarize_manifest,
    write_manifest_csv,
    write_manifest_summary,
)


DEFAULT_MANIFEST_PATH = Path("data/metadata/eeg_manifest.csv")
DEFAULT_SUMMARY_PATH = Path("outputs/metrics/eeg_manifest_summary.json")


def build_parser() -> argparse.ArgumentParser:
    """Manifest komutunun yapılandırma ve çıktı seçeneklerini tanımlar."""
    parser = argparse.ArgumentParser(
        description="BBBD ham ve derivatives BDF kayıtlarını deterministik eşleştir."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--manifest-output", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_PATH))
    return parser


def _experiment_roots(config: dict[str, object], raw_root: Path) -> dict[int, Path]:
    """Takip edilen arşiv adlarından çıkarılmış deney klasörlerini çözümler."""
    archives = config.get("dataset_archives")
    selected_experiments = {int(value) for value in config["experiments"]}
    if not isinstance(archives, dict):
        raise ValueError("dataset_archives yapılandırması bulunamadı.")
    roots: dict[int, Path] = {}
    for name, metadata in archives.items():
        if not isinstance(metadata, dict) or "experiment" not in metadata:
            raise ValueError(f"Geçersiz arşiv metadata'sı: {name}")
        experiment = int(metadata["experiment"])
        if experiment in selected_experiments:
            roots[experiment] = raw_root / str(name)
    if set(roots) != selected_experiments:
        missing = ", ".join(str(value) for value in sorted(selected_experiments - set(roots)))
        raise ValueError(f"Deney klasör eşlemesi eksik: {missing}")
    return roots


def _print_summary(summary: dict[str, object]) -> None:
    """Deney özetlerini ve Deney 3 eksik işlenmiş kayıt anahtarlarını gösterir."""
    for experiment, values in summary["experiments"].items():
        print(f"Deney {experiment}")
        print(
            f"  Benzersiz={values['total_unique_records']}, "
            f"ham={values['raw_records']}, işlenmiş={values['processed_records']}"
        )
        print(
            f"  Ham→işlenmiş eksik={values['raw_without_processed']}, "
            f"işlenmiş→ham eksik={values['processed_without_raw']}"
        )
        print(f"  Oturumlar={values['records_by_session']}")
        print(
            f"  Tam işlenmiş çift={values['complete_processed_condition_pair_count']}, "
            f"kullanılabilir kayıt={values['usable_records']}"
        )
        print(
            f"  Kullanılabilir katılımcı={values['usable_participants']}, "
            f"kullanılamayan katılımcı={values['unusable_participants']}"
        )
        print(
            f"  participant_key: toplam={values['total_unique_participant_keys']}, "
            f"kullanılabilir={values['usable_unique_participant_keys']}"
        )
        for excluded in values["fully_excluded_participant_details"]:
            print(
                f"  Tamamen dışlanan {excluded['participant_key']}: "
                f"{', '.join(excluded['exclusion_reasons'])}"
            )
        print(f"  Dışlama nedenleri={values['exclusion_reason_distribution']}")

    experiment3 = summary["experiments"].get("3", {})
    missing = experiment3.get("missing_processed_records", [])
    print(f"Deney 3 işlenmiş karşılığı eksik kayıtlar ({len(missing)}):")
    for record in missing:
        print(
            f"  {record['subject_id']} | task-{record['task']} | "
            f"{record['session']} | {record['recording_key']}"
        )
    overall = summary["overall"]
    print(
        f"Toplam kullanılabilir kayıt={overall['usable_records']}, "
        f"participant_key={overall['usable_unique_participant_keys']} / "
        f"{overall['total_unique_participant_keys']}"
    )


def main() -> int:
    """BDF içeriğini açmadan manifest ve özet dosyalarını üretir."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        roots = _experiment_roots(config, Path(args.raw_root))
        rows = build_eeg_manifest(
            roots,
            attentive_session=str(config["attentive_session"]),
            distracted_session=str(config["distracted_session"]),
        )
        participant_universe = {
            experiment: discover_subject_ids(root) for experiment, root in roots.items()
        }
        summary = summarize_manifest(rows, participant_universe=participant_universe)
        write_manifest_csv(rows, args.manifest_output)
        write_manifest_summary(summary, args.summary_output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"HATA: {error}\n")

    _print_summary(summary)
    print(f"Manifest yazıldı: {Path(args.manifest_output).as_posix()}")
    print(f"Özet yazıldı: {Path(args.summary_output).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
