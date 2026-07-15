"""Olasılık kalibrasyonunu yalnızca eğitim katlarında uygulama sözleşmesi."""

from typing import Any


def calibrate_estimator(estimator: Any, x_train: Any, y_train: Any, groups: Any) -> Any:
    """Grup korumalı iç doğrulamayla kalibrasyon yapmayı planlayan arayüzdür."""
    raise NotImplementedError("Kalibrasyon yöntemi ve iç kat tasarımı henüz belirlenmemiştir.")

