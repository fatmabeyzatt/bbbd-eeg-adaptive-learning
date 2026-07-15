"""Theta, alfa ve beta bant özellikleri için gelecekteki çıkarım arayüzü."""

from typing import Any


def extract_band_features(window: Any, sampling_rate: int, bands: dict[str, list[float]]) -> Any:
    """Bir EEG penceresinden bant özellikleri çıkarmayı planlayan arayüzdür."""
    raise NotImplementedError(
        "PSD yöntemi ve özellik tanımları önceden kaydedildikten sonra uygulanacaktır."
    )

