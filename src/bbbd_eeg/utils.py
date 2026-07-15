"""Proje genelinde kullanılacak küçük, yan etkisiz yardımcılar."""

from pathlib import Path


def ensure_directory(path: str | Path) -> Path:
    """Çıktı klasörünü oluşturur ve çözülmüş yolunu döndürür."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory

