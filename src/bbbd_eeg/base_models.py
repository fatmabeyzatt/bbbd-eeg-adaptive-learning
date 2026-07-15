"""Temel sınıflandırıcıların sızıntısız pipeline tanımları için iskelet."""

from typing import Any


def build_base_models(random_seed: int) -> dict[str, Any]:
    """Logistic Regression, SVM ve Random Forest yapılarını daha sonra kurar."""
    raise NotImplementedError(
        "Hiperparametre uzayı ve iç grup doğrulama tasarımı kesinleşmeden model kurulmaz."
    )

