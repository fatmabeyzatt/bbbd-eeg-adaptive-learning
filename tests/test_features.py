"""Özellik çıkarımının sahte sonuç vermediğini doğrulayan iskelet testi."""

import pytest

from bbbd_eeg.feature_extraction import extract_band_features


def test_feature_extraction_is_explicitly_unimplemented() -> None:
    """Bilimsel yöntem belirlenmeden özellik üretilmesini engeller."""
    with pytest.raises(NotImplementedError):
        extract_band_features([], 128, {"theta": [4, 8]})

