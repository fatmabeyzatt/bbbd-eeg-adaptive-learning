"""YAML proje yapılandırmasını yükleme ve temel tutarlılık kontrolleri."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """YAML yapılandırmasını yükler ve zorunlu başlangıç alanlarını doğrular."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ValueError("Yapılandırmanın kök değeri bir eşleme olmalıdır.")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Başlangıç yapılandırmasının kritik bilimsel korumalarını doğrular."""
    required = {
        "random_seed",
        "sampling_rate",
        "experiments",
        "attentive_session",
        "distracted_session",
        "window_length_seconds",
        "window_step_seconds",
        "frequency_bands",
        "evaluation",
        "decision_support",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Eksik yapılandırma alanları: {', '.join(missing)}")

    if config["sampling_rate"] <= 0:
        raise ValueError("sampling_rate pozitif olmalıdır.")
    if config["window_length_seconds"] <= 0 or config["window_step_seconds"] <= 0:
        raise ValueError("Pencere uzunluğu ve adımı pozitif olmalıdır.")
    if config["window_step_seconds"] > config["window_length_seconds"]:
        raise ValueError("Pencere adımı pencere uzunluğunu aşmamalıdır.")
    if config["evaluation"].get("group_column") != "subject_id":
        raise ValueError("Denek bazlı ayrım için group_column 'subject_id' olmalıdır.")
    if config["decision_support"].get("thresholds_provisional") is not True:
        raise ValueError("Doğrulanmamış karar eşikleri geçici olarak işaretlenmelidir.")

    nyquist = config["sampling_rate"] / 2
    for name, limits in config["frequency_bands"].items():
        if not isinstance(limits, list) or len(limits) != 2:
            raise ValueError(f"{name} bandı [alt, üst] biçiminde olmalıdır.")
        low, high = limits
        if not 0 < low < high < nyquist:
            raise ValueError(f"{name} bandı Nyquist sınırları içinde değildir.")

