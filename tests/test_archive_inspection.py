"""ZIP arşivi doğrulamasını küçük ve ağsız test arşivleriyle sınar."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from bbbd_eeg.data_loading import (
    ArchiveSecurityError,
    ArchiveValidationError,
    ChecksumMismatchError,
    calculate_md5,
    inspect_archive,
)


def _write_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    """Test için verilen üyeleri içeren küçük bir ZIP arşivi oluşturur."""
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def _inspect(path: Path, experiment: int = 2) -> dict[str, object]:
    """Test arşivini kendi doğru MD5 değeriyle inceler."""
    return inspect_archive(path, calculate_md5(path), experiment)


def test_correct_checksum_is_accepted(tmp_path: Path) -> None:
    """Akışla hesaplanan doğru checksum değerinin MATCH ürettiğini doğrular."""
    archive = _write_zip(tmp_path / "valid.zip", {"README": "test"})
    report = _inspect(archive)
    assert report["md5_status"] == "MATCH"
    assert report["archive_name"] == "valid.zip"
    assert report["zip_readable"] is True


def test_wrong_checksum_stops_inspection(tmp_path: Path) -> None:
    """Yanlış checksum ile ZIP incelemesine devam edilmesini engeller."""
    archive = _write_zip(tmp_path / "mismatch.zip", {"README": "test"})
    with pytest.raises(ChecksumMismatchError, match="MD5 uyuşmazlığı"):
        inspect_archive(archive, "0" * 32, 2)


def test_corrupt_zip_is_rejected_after_checksum(tmp_path: Path) -> None:
    """Checksum eşleşse bile okunamayan ZIP merkez dizinini reddeder."""
    archive = tmp_path / "corrupt.zip"
    archive.write_bytes(b"bu bir zip degildir")
    with pytest.raises(ArchiveValidationError, match="merkez dizini"):
        _inspect(archive)


def test_path_traversal_member_is_rejected(tmp_path: Path) -> None:
    """Üst dizine çıkan ZIP üye yolunun güvenlik hatası vermesini doğrular."""
    archive = _write_zip(tmp_path / "unsafe.zip", {"../outside.txt": "risk"})
    with pytest.raises(ArchiveSecurityError, match="path traversal"):
        _inspect(archive)


def test_required_bids_components_are_detected(tmp_path: Path) -> None:
    """Temel BIDS dosyaları ve phenotype içeriği varsa eksik raporlanmamasını sınar."""
    archive = _write_zip(
        tmp_path / "complete.zip",
        {
            "dataset/dataset_description.json": "{}",
            "dataset/README.md": "açıklama",
            "dataset/participants.tsv": "participant_id\nsub-01\n",
            "dataset/participants.json": "{}",
            "dataset/phenotype/measure.tsv": "participant_id\nsub-01\n",
        },
    )
    report = _inspect(archive)
    assert report["bids_components"]["missing"] == []


def test_missing_bids_components_are_reported(tmp_path: Path) -> None:
    """Bulunmayan temel BIDS bileşenlerinin adlarını eksik listesine ekler."""
    archive = _write_zip(tmp_path / "minimal.zip", {"dataset/README": "açıklama"})
    report = _inspect(archive)
    assert set(report["bids_components"]["missing"]) == {
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "phenotype",
    }


def test_subject_session_and_bdf_counts_are_separated(tmp_path: Path) -> None:
    """Ham ve derivatives BDF dosyalarını katılımcı ve oturum bazında ayırır."""
    archive = _write_zip(
        tmp_path / "counts.zip",
        {
            "dataset/sub-999_task-summary.tsv": b"not-a-subject-directory",
            "dataset/ses-01_notes.txt": b"not-a-session-directory",
            "dataset/sub-01/ses-01/eeg/a.bdf": b"raw-a",
            "dataset/sub-01/ses-02/eeg/b.bdf": b"raw-b",
            "dataset/sub-02/ses-01/eeg/c.BDF": b"raw-c",
            "dataset/derivatives/prep/sub-01/ses-01/eeg/a.bdf": b"processed-a",
            "dataset/derivatives/prep/sub-02/ses-02/eeg/b.bdf": b"processed-b",
        },
    )
    report = _inspect(archive, experiment=3)
    assert report["participant_count"] == 2
    assert report["session_directory_counts"] == {"ses-01": 2, "ses-02": 1}
    assert report["raw_bdf_count"] == 3
    assert report["raw_bdf_by_session"] == {"ses-01": 2, "ses-02": 1}
    assert report["derivative_bdf_count"] == 2
    assert report["derivative_bdf_by_session"] == {"ses-01": 1, "ses-02": 1}
