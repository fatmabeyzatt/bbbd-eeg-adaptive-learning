"""EEG sinyali için deterministik örtüşen pencere sınırlarını hesaplama."""

from __future__ import annotations

from collections.abc import Iterator


def seconds_to_samples(seconds: float, sampling_rate: int) -> int:
    """Süreyi tam sayı örnek sayısına çevirir; belirsiz yuvarlamayı reddeder."""
    if seconds <= 0 or sampling_rate <= 0:
        raise ValueError("Süre ve örnekleme hızı pozitif olmalıdır.")
    samples = seconds * sampling_rate
    rounded = round(samples)
    if abs(samples - rounded) > 1e-9:
        raise ValueError("Süre, örnekleme hızında tam örnek sayısı üretmelidir.")
    return int(rounded)


def iter_window_bounds(
    n_samples: int,
    window_size: int,
    step_size: int,
) -> Iterator[tuple[int, int]]:
    """Yalnızca tam pencereler için `[başlangıç, bitiş)` sınırları üretir."""
    if n_samples < 0:
        raise ValueError("Toplam örnek sayısı negatif olamaz.")
    if window_size <= 0 or step_size <= 0:
        raise ValueError("Pencere ve adım örnek sayıları pozitif olmalıdır.")
    for start in range(0, max(0, n_samples - window_size + 1), step_size):
        yield start, start + window_size

