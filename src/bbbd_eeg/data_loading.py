"""BBBD ZIP arşivlerini çıkarmadan doğrulama ve envanterleme araçları."""

from __future__ import annotations

from collections import Counter
from hashlib import md5
from pathlib import Path, PurePosixPath, PureWindowsPath
from stat import S_IFMT, S_IFLNK
from typing import Any
from zipfile import BadZipFile, ZipFile, ZipInfo


MD5_CHUNK_SIZE = 8 * 1024 * 1024
REQUIRED_BIDS_COMPONENTS = (
    "dataset_description.json",
    "README",
    "participants.tsv",
    "participants.json",
    "phenotype",
)


class ChecksumMismatchError(ValueError):
    """Arşivin hesaplanan MD5 değeri beklenen değerle uyuşmadığında oluşur."""


class ArchiveSecurityError(ValueError):
    """ZIP üye yolları güvenli olmadığında oluşur."""


class ArchiveValidationError(ValueError):
    """ZIP merkez dizini okunamadığında oluşur."""


def calculate_md5(path: str | Path, chunk_size: int = MD5_CHUNK_SIZE) -> str:
    """Dosyanın MD5 değerini tamamını belleğe almadan parçalar hâlinde hesaplar."""
    archive_path = Path(path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Arşiv dosyası bulunamadı: {archive_path}")
    if chunk_size <= 0:
        raise ValueError("MD5 parça boyutu pozitif olmalıdır.")

    digest = md5(usedforsecurity=False)
    with archive_path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_member_parts(name: str) -> tuple[str, ...]:
    """ZIP üye adını güvenlik kontrolüne uygun, platformdan bağımsız parçalara ayırır."""
    normalized = name.replace("\\", "/")
    return tuple(part for part in PurePosixPath(normalized).parts if part not in ("", "."))


def _is_symlink(info: ZipInfo) -> bool:
    """Unix öznitelikleri taşıyan ZIP üyesinin sembolik bağlantı olup olmadığını söyler."""
    mode = info.external_attr >> 16
    return S_IFMT(mode) == S_IFLNK


def validate_member_paths(members: list[ZipInfo]) -> None:
    """Mutlak, üst dizine çıkan veya sembolik bağlantı olan ZIP üyelerini reddeder."""
    unsafe: list[str] = []
    for info in members:
        name = info.filename
        normalized = name.replace("\\", "/")
        windows_path = PureWindowsPath(name)
        parts = _normalized_member_parts(name)
        if (
            not name
            or "\x00" in name
            or normalized.startswith("/")
            or bool(windows_path.drive)
            or ".." in parts
            or _is_symlink(info)
        ):
            unsafe.append(name)

    if unsafe:
        preview = ", ".join(repr(name) for name in unsafe[:5])
        suffix = " ..." if len(unsafe) > 5 else ""
        raise ArchiveSecurityError(
            f"ZIP Slip/path traversal riski taşıyan {len(unsafe)} üye bulundu: "
            f"{preview}{suffix}"
        )


def _has_component(paths: list[tuple[str, ...]], component: str) -> bool:
    """Temel BIDS bileşeninin arşiv yollarında bulunup bulunmadığını denetler."""
    target = component.casefold()
    if component == "README":
        return any(parts and parts[-1].casefold().startswith("readme") for parts in paths)
    if component == "phenotype":
        return any("phenotype" in (part.casefold() for part in parts) for parts in paths)
    return any(parts and parts[-1].casefold() == target for parts in paths)


def _inventory_members(members: list[ZipInfo]) -> dict[str, Any]:
    """Güvenli ZIP üyelerinden BIDS, oturum ve BDF envanteri üretir."""
    file_infos = [info for info in members if not info.is_dir()]
    explicit_directories = {info.filename.rstrip("/") for info in members if info.is_dir()}
    inferred_directories: set[str] = set(explicit_directories)
    normalized_paths: list[tuple[str, ...]] = []

    for info in members:
        parts = _normalized_member_parts(info.filename)
        if parts:
            normalized_paths.append(parts)
        upper_bound = len(parts) if info.is_dir() else len(parts) - 1
        for index in range(1, upper_bound + 1):
            inferred_directories.add("/".join(parts[:index]))

    raw_subjects: set[str] = set()
    session_directories = {"ses-01": set(), "ses-02": set()}
    raw_bdf_by_session: Counter[str] = Counter()
    derivative_bdf_by_session: Counter[str] = Counter()
    extension_counts: Counter[str] = Counter()

    directory_names = sorted(inferred_directories)
    for directory in directory_names:
        parts = _normalized_member_parts(directory)
        folded = tuple(part.casefold() for part in parts)
        if not parts or "derivatives" in folded:
            continue
        final_part = parts[-1].casefold()
        if final_part.startswith("sub-"):
            raw_subjects.add(parts[-1])
        if final_part in session_directories:
            session_directories[final_part].add(directory)

    for info in file_infos:
        parts = _normalized_member_parts(info.filename)
        folded = tuple(part.casefold() for part in parts)
        is_derivative = "derivatives" in folded
        session = next(
            (part.casefold() for part in parts if part.casefold() in session_directories),
            "no_session",
        )

        extension = PurePosixPath(parts[-1]).suffix.casefold() if parts else ""
        extension_counts[extension or "[no_extension]"] += 1

        if extension == ".bdf":
            target = derivative_bdf_by_session if is_derivative else raw_bdf_by_session
            target[session] += 1

    present = {
        component: _has_component(normalized_paths, component)
        for component in REQUIRED_BIDS_COMPONENTS
    }
    file_names = [info.filename for info in file_infos]

    return {
        "inventory": {
            "file_count": len(file_names),
            "directory_count": len(directory_names),
            "files": file_names,
            "directories": directory_names,
            "files_by_extension": dict(sorted(extension_counts.items())),
        },
        "bids_components": {
            "present": present,
            "missing": [name for name, exists in present.items() if not exists],
        },
        "participant_count": len(raw_subjects),
        "participants": sorted(raw_subjects),
        "session_directory_counts": {
            name: len(paths) for name, paths in session_directories.items()
        },
        "raw_bdf_count": sum(raw_bdf_by_session.values()),
        "raw_bdf_by_session": dict(sorted(raw_bdf_by_session.items())),
        "derivative_bdf_count": sum(derivative_bdf_by_session.values()),
        "derivative_bdf_by_session": dict(sorted(derivative_bdf_by_session.items())),
    }


def inspect_archive(
    path: str | Path,
    expected_md5: str,
    experiment: int,
) -> dict[str, Any]:
    """Tek BBBD ZIP arşivini çıkarmadan doğrular ve JSON uyumlu envanter döndürür."""
    archive_path = Path(path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Arşiv dosyası bulunamadı: {archive_path}")

    expected = expected_md5.strip().casefold()
    if len(expected) != 32 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("Beklenen MD5 değeri 32 karakterlik onaltılık metin olmalıdır.")

    size_bytes = archive_path.stat().st_size
    calculated = calculate_md5(archive_path)
    if calculated != expected:
        raise ChecksumMismatchError(
            f"MD5 uyuşmazlığı: {archive_path.name}; beklenen={expected}, "
            f"hesaplanan={calculated}"
        )

    try:
        with ZipFile(archive_path, "r") as archive:
            members = archive.infolist()
    except (BadZipFile, OSError, ValueError) as error:
        raise ArchiveValidationError(
            f"ZIP merkez dizini okunamadı: {archive_path.name}: {error}"
        ) from error

    validate_member_paths(members)
    total_compressed = sum(info.compress_size for info in members if not info.is_dir())
    total_uncompressed = sum(info.file_size for info in members if not info.is_dir())
    report: dict[str, Any] = {
        "experiment": experiment,
        "archive_name": archive_path.name,
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / 1_000_000_000, 6),
        "expected_md5": expected,
        "calculated_md5": calculated,
        "md5_status": "MATCH",
        "zip_readable": True,
        "zip_security_status": "SAFE",
        "total_compressed_bytes": total_compressed,
        "total_uncompressed_bytes": total_uncompressed,
        "estimated_uncompressed_gb": round(total_uncompressed / 1_000_000_000, 6),
    }
    report.update(_inventory_members(members))
    return report


def inspect_raw_dataset(raw_dir: str | Path) -> dict[str, Any]:
    """Çıkarılmış ham veri incelemesini kapsam dışında tutan eski arayüzü korur."""
    raise NotImplementedError(
        "Bu aşamada yalnızca ZIP arşivleri çıkarmadan incelenmektedir."
    )


def load_recording(path: str | Path) -> Any:
    """EEG kaydı yüklemeyi sonraki bilimsel işleme aşamasına bırakır."""
    raise NotImplementedError("EEG kaydı yükleme henüz uygulanmamıştır.")
