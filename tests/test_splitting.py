"""Katılımcı bazlı ayrım korumalarının birim testleri."""

import pytest

from bbbd_eeg.splitting import assert_disjoint_groups, validate_subject_ids


def test_disjoint_subjects_are_accepted() -> None:
    """Ayrık eğitim ve test katılımcılarının kabul edildiğini doğrular."""
    assert_disjoint_groups(["s01", "s02"], ["s03"])


def test_subject_leakage_is_rejected() -> None:
    """Aynı katılımcının iki kümede bulunmasını engeller."""
    with pytest.raises(ValueError, match="sızıntısı"):
        assert_disjoint_groups(["s01", "s02"], ["s02"])


def test_at_least_two_subjects_are_required() -> None:
    """LOSO için yetersiz katılımcı sayısını reddeder."""
    with pytest.raises(ValueError, match="en az iki"):
        validate_subject_ids(["s01", "s01"])

