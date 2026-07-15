"""BBBD ZIP arşivlerinin güvenli ve yeniden çalıştırılabilir çıkarma testleri."""

from __future__ import annotations

from hashlib import md5
import json
from pathlib import Path
from stat import S_IFLNK
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

from bbbd_eeg.data_loading import (
    ArchiveSecurityError,
    InsufficientDiskSpaceError,
    PartialDirectoryError,
    extract_archives,
)


def _write_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    """Test için küçük ve geçerli bir BIDS benzeri ZIP oluşturur."""
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def _valid_zip(path: Path) -> Path:
    """Çıkarma sonrası envanter karşılaştırmasına uygun örnek arşiv üretir."""
    return _write_zip(
        path,
        {
            "dataset_description.json": "{}",
            "README.md": "test",
            "participants.tsv": "participant_id\nsub-01\n",
            "participants.json": "{}",
            "phenotype/measure.tsv": "participant_id\nsub-01\n",
            "sub-01/ses-01/eeg/sub-01_ses-01_task-test.bdf": b"raw-eeg",
            "derivatives/sub-01/ses-01/eeg/sub-01_ses-01_desc-clean.bdf": b"clean",
        },
    )


def _definition(archive: Path) -> list[dict[str, object]]:
    """Tek deneyli çıkarma tanımı oluşturur."""
    digest = md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    return [
        {
            "name": "experiment2",
            "experiment": 2,
            "expected_md5": digest,
            "path": archive,
        }
    ]


def test_small_valid_zip_is_extracted_atomically(tmp_path: Path) -> None:
    """Geçerli ZIP'in geçici dizinden nihai hedefe başarıyla taşındığını doğrular."""
    archive = _valid_zip(tmp_path / "valid.zip")
    raw_root = tmp_path / "raw"
    report = extract_archives(_definition(archive), raw_root, free_space_bytes=10**9)
    assert report["results"][0]["status"] == "EXTRACTED"
    assert (raw_root / "experiment2" / "dataset_description.json").is_file()
    assert not (raw_root / ".extracting_experiment2").exists()


def test_path_traversal_is_rejected_without_extraction(tmp_path: Path) -> None:
    """Üst dizine çıkan üyenin hedef veya dış dosya oluşturmadan reddedildiğini sınar."""
    archive = _write_zip(tmp_path / "unsafe.zip", {"../outside.txt": "risk"})
    raw_root = tmp_path / "raw"
    with pytest.raises(ArchiveSecurityError):
        extract_archives(_definition(archive), raw_root, free_space_bytes=10**9)
    assert not (tmp_path / "outside.txt").exists()
    assert not (raw_root / "experiment2").exists()


def test_symbolic_link_member_is_rejected(tmp_path: Path) -> None:
    """Unix sembolik bağlantısı olarak işaretlenen ZIP üyesini reddeder."""
    archive_path = tmp_path / "symlink.zip"
    with ZipFile(archive_path, "w") as archive:
        info = ZipInfo("unsafe-link")
        info.create_system = 3
        info.external_attr = (S_IFLNK | 0o777) << 16
        archive.writestr(info, "target.txt")
    with pytest.raises(ArchiveSecurityError):
        extract_archives(_definition(archive_path), tmp_path / "raw", free_space_bytes=10**9)


def test_existing_temporary_file_is_not_overwritten(tmp_path: Path) -> None:
    """Önceden var olan geçici klasör ve dosyaya dokunulmasını engeller."""
    archive = _valid_zip(tmp_path / "valid.zip")
    temporary = tmp_path / "raw" / ".extracting_experiment2"
    temporary.mkdir(parents=True)
    sentinel = temporary / "sentinel.txt"
    sentinel.write_text("koru", encoding="utf-8")
    with pytest.raises(PartialDirectoryError, match="PARTIAL_DIRECTORY"):
        extract_archives(_definition(archive), tmp_path / "raw", free_space_bytes=10**9)
    assert sentinel.read_text(encoding="utf-8") == "koru"


def test_partial_target_directory_is_rejected(tmp_path: Path) -> None:
    """Marker bulunmayan mevcut nihai hedefi yarım çıkarım olarak reddeder."""
    archive = _valid_zip(tmp_path / "valid.zip")
    target = tmp_path / "raw" / "experiment2"
    target.mkdir(parents=True)
    (target / "existing.txt").write_text("koru", encoding="utf-8")
    with pytest.raises(PartialDirectoryError, match="PARTIAL_DIRECTORY"):
        extract_archives(_definition(archive), tmp_path / "raw", free_space_bytes=10**9)
    assert (target / "existing.txt").read_text(encoding="utf-8") == "koru"


def test_completed_target_is_skipped_on_second_run(tmp_path: Path) -> None:
    """Geçerli marker taşıyan tamamlanmış hedefin yeniden çıkarılmadığını doğrular."""
    archive = _valid_zip(tmp_path / "valid.zip")
    raw_root = tmp_path / "raw"
    first = extract_archives(_definition(archive), raw_root, free_space_bytes=10**9)
    marker_path = raw_root / "experiment2" / ".extraction_complete.json"
    marker_before = marker_path.read_bytes()
    second = extract_archives(_definition(archive), raw_root, free_space_bytes=0)
    assert first["results"][0]["status"] == "EXTRACTED"
    assert second["results"][0]["status"] == "SKIPPED"
    assert marker_path.read_bytes() == marker_before


def test_insufficient_disk_space_creates_no_extraction_directory(tmp_path: Path) -> None:
    """Güvenli alan yetersizse hedef ve geçici çıkarma klasörleri oluşturmaz."""
    archive = _valid_zip(tmp_path / "valid.zip")
    raw_root = tmp_path / "raw"
    with pytest.raises(InsufficientDiskSpaceError, match="Yetersiz disk alanı"):
        extract_archives(_definition(archive), raw_root, free_space_bytes=0)
    assert not (raw_root / "experiment2").exists()
    assert not (raw_root / ".extracting_experiment2").exists()


def test_completion_marker_contains_only_portable_archive_metadata(tmp_path: Path) -> None:
    """Marker alanlarını, sayımları ve mutlak kullanıcı yolu içermediğini doğrular."""
    archive = _valid_zip(tmp_path / "valid.zip")
    raw_root = tmp_path / "raw"
    report = extract_archives(_definition(archive), raw_root, free_space_bytes=10**9)
    marker_path = raw_root / "experiment2" / ".extraction_complete.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert set(marker) == {
        "archive_name",
        "archive_md5",
        "extraction_time",
        "file_count",
        "total_uncompressed_bytes",
    }
    assert marker["archive_name"] == "valid.zip"
    assert marker["file_count"] == report["results"][0]["extracted"]["inventory"]["file_count"]
    assert marker["total_uncompressed_bytes"] == report["results"][0]["extracted"]["total_file_bytes"]
    assert str(tmp_path) not in marker_path.read_text(encoding="utf-8")


def test_fully_verified_temporary_directory_can_be_finalized(tmp_path: Path) -> None:
    """Tam envanterli geçici klasörü dosyaları yeniden yazmadan sonlandırır."""
    archive = _valid_zip(tmp_path / "valid.zip")
    raw_root = tmp_path / "raw"
    extract_archives(_definition(archive), raw_root, free_space_bytes=10**9)
    target = raw_root / "experiment2"
    temporary = raw_root / ".extracting_experiment2"
    (target / ".extraction_complete.json").unlink()
    target.rename(temporary)

    report = extract_archives(_definition(archive), raw_root, free_space_bytes=0)

    assert report["results"][0]["status"] == "EXTRACTED"
    assert target.is_dir()
    assert not temporary.exists()
    assert (target / ".extraction_complete.json").is_file()
