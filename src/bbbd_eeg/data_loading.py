"""BBBD EEG dosyalarını değişiklik yapmadan keşfetme ve yükleme sözleşmeleri."""

from pathlib import Path
from typing import Any


def inspect_raw_dataset(raw_dir: str | Path) -> dict[str, Any]:
    """Ham veri şemasını inceleyecek gelecekteki uygulamanın giriş noktasıdır."""
    raise NotImplementedError(
        "BBBD dosya şeması ve lisansı doğrulandıktan sonra veri inceleme uygulanacaktır."
    )


def load_recording(path: str | Path) -> Any:
    """Bir EEG kaydını salt okunur kaynak olarak yüklemeyi planlayan arayüzdür."""
    raise NotImplementedError("EEG biçimi doğrulanmadan kayıt yükleme uygulanmamıştır.")

