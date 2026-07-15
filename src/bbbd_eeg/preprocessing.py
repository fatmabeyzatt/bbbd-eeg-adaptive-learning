"""EEG referanslama için yan etkisiz, saf NumPy dönüşümleri."""

from __future__ import annotations

import numpy as np


COMMON_AVERAGE_REFERENCE = "common_average_reference"
NO_REREFERENCE = "none"


def _validate_eeg_array(data: np.ndarray) -> np.ndarray:
    """channels × samples EEG dizisinin boyut, tür ve sonluluk koşullarını doğrular."""
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(
            "EEG verisi channels × samples biçiminde iki boyutlu olmalıdır; "
            f"bulunan boyut={array.ndim}."
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("EEG verisinin kanal ve örnek boyutları boş olamaz.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("EEG verisi sayısal bir NumPy dizisi olmalıdır.")
    if not np.isfinite(array).all():
        raise ValueError("EEG verisi NaN veya Inf içeremez.")
    return array


def apply_common_average_reference(data: np.ndarray) -> np.ndarray:
    """Her zaman noktasında kanal ortalamasını çıkararak CAR uygular."""
    array = _validate_eeg_array(data)
    working = np.array(
        array,
        dtype=np.result_type(array.dtype, np.float64),
        copy=True,
    )
    return working - working.mean(axis=0, keepdims=True)


def apply_reference(data: np.ndarray, mode: str) -> np.ndarray:
    """Seçilen referans politikasını uygular ve her durumda yeni bir dizi döndürür."""
    array = _validate_eeg_array(data)
    if mode == COMMON_AVERAGE_REFERENCE:
        return apply_common_average_reference(array)
    if mode == NO_REREFERENCE:
        return np.array(array, copy=True)
    raise ValueError(
        f"Bilinmeyen reference_mode={mode!r}; desteklenen değerler: "
        f"{COMMON_AVERAGE_REFERENCE!r}, {NO_REREFERENCE!r}."
    )
