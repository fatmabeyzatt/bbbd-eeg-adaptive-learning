"""Katılımcı sızıntısını önleyen grup bazlı bölme yardımcıları."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Hashable


def assert_disjoint_groups(
    train_groups: Iterable[Hashable], test_groups: Iterable[Hashable]
) -> None:
    """Eğitim ve test grupları kesişiyorsa veri sızıntısı hatası verir."""
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        raise ValueError(f"Katılımcı sızıntısı algılandı: {sorted(map(str, overlap))}")


def validate_subject_ids(subject_ids: Iterable[Hashable]) -> tuple[Hashable, ...]:
    """En az iki farklı, boş olmayan katılımcı kimliği bulunduğunu doğrular."""
    values = tuple(subject_ids)
    if not values or any(value is None or value == "" for value in values):
        raise ValueError("Tüm örneklerde geçerli subject_id bulunmalıdır.")
    if len(set(values)) < 2:
        raise ValueError("Denek bazlı değerlendirme için en az iki katılımcı gerekir.")
    return values

