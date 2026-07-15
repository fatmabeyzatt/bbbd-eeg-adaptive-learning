"""BBBD ZIP arşivlerini çıkarmadan doğrulayan komut satırı aracı."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from bbbd_eeg.config import load_config
from bbbd_eeg.data_loading import inspect_archive


DEFAULT_OUTPUT_PATH = Path("outputs/metrics/archive_inventory.json")


def _load_local_config(path: str | Path) -> dict[str, Any]:
    """Git dışında tutulan bilgisayara özel YAML ayarlarını yükler."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Yerel yapılandırma bulunamadı: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Yerel yapılandırmanın kök değeri bir eşleme olmalıdır.")
    return config


def _archive_definitions(
    project_config: dict[str, Any], local_config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Takip edilen metadata ile yerel ZIP yollarını arşiv tanımlarında birleştirir."""
    project_archives = project_config.get("dataset_archives")
    local_archives = local_config.get("dataset_archives")
    if not isinstance(project_archives, dict) or not isinstance(local_archives, dict):
        raise ValueError("Her iki yapılandırmada dataset_archives eşlemesi bulunmalıdır.")

    definitions: list[dict[str, Any]] = []
    for name, metadata in project_archives.items():
        local_metadata = local_archives.get(name)
        if not isinstance(metadata, dict) or not isinstance(local_metadata, dict):
            raise ValueError(f"Eksik veya geçersiz arşiv yapılandırması: {name}")
        if "path" not in local_metadata:
            raise ValueError(f"Yerel arşiv yolu eksik: {name}")
        definitions.append(
            {
                "name": name,
                "experiment": int(metadata["experiment"]),
                "expected_md5": str(metadata["expected_md5"]),
                "path": Path(local_metadata["path"]),
            }
        )
    return sorted(definitions, key=lambda item: item["experiment"])


def _print_summary(report: dict[str, Any]) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    """Komut satırı seçeneklerini tanımlar."""
    parser = argparse.ArgumentParser(
        description="BBBD ZIP arşivlerini çıkarmadan doğrula ve envanterle."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--local-config", default="configs/local.yaml")
    parser.add_argument(
        "--inspect-archives",
        action="store_true",
        help="Yapılandırılmış ZIP arşivlerini doğrular.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    return parser


def main() -> int:
    """Yapılandırılmış arşivleri doğrular ve mutlak yol içermeyen JSON yazar."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if not args.inspect_archives:
        parser.error("Bu aşamada --inspect-archives seçeneği gereklidir.")

    try:
        project_config = load_config(args.config)
        local_config = _load_local_config(args.local_config)
        definitions = _archive_definitions(project_config, local_config)
        reports = [
            inspect_archive(
                definition["path"],
                definition["expected_md5"],
                definition["experiment"],
            )
            for definition in definitions
        ]
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"HATA: {error}\n")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"archives": reports}
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    for report in reports:
        _print_summary(report)
    print(f"Envanter yazıldı: {output_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
