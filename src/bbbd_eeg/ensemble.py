"""Soft Voting ve sızıntısız Stacking ensemble yöntemleri için iskelet."""

from typing import Any


def build_soft_voting(calibrated_models: dict[str, Any]) -> Any:
    """Kalibre edilmiş temel modellerden Soft Voting kurmayı planlar."""
    raise NotImplementedError("Temel model ve kalibrasyon aşaması henüz uygulanmamıştır.")


def build_safe_stacking(base_models: dict[str, Any]) -> Any:
    """Yalnızca grup korumalı out-of-fold tahminlerle Stacking kurmayı planlar."""
    raise NotImplementedError("İç içe grup doğrulama tasarımı tamamlanmadan Stacking kurulmaz.")

