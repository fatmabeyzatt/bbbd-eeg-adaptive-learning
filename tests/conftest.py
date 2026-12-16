"""Ortak pytest ayarları.

Bazı entegrasyon testleri, pipeline'ın ürettiği ve repoya dahil olmayan
`outputs/` dosyalarını (doğrulanmış tahminler, checkpoint'ler, özellik tablosu)
okur. Bu testler `@pytest.mark.requires_outputs(...)` ile işaretlenir ve gerekli
dosyalardan biri yoksa açık bir nedenle atlanır. Böylece CI veri gerektirmeyen
testleri çalıştırır; tam paket, veri ve pipeline çıktıları olan yerel ortamda
çalışır.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_outputs(*paths): test, repoda bulunmayan pipeline çıktılarını gerektirir; "
        "dosyalar yoksa atlanır.",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    root = Path(item.config.rootpath)
    for marker in item.iter_markers(name="requires_outputs"):
        missing = [path for path in marker.args if not (root / path).is_file()]
        if missing:
            pytest.skip(
                "Pipeline çıktısı bulunamadı (repoya dahil değil, BBBD verisi ve "
                f"pipeline gerektirir): {', '.join(missing)}"
            )
