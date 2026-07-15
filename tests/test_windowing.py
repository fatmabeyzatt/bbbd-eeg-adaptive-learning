"""Pencere sınırı hesaplarının birim testleri."""

from bbbd_eeg.windowing import iter_window_bounds, seconds_to_samples


def test_project_window_sizes_at_128_hz() -> None:
    """Dört saniye ve iki saniyenin hedef örnek sayılarını doğrular."""
    assert seconds_to_samples(4, 128) == 512
    assert seconds_to_samples(2, 128) == 256


def test_only_complete_windows_are_returned() -> None:
    """Eksik son pencerenin üretilmediğini doğrular."""
    assert list(iter_window_bounds(1000, 512, 256)) == [(0, 512), (256, 768)]

