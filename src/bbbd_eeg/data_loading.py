"""BBBD ZIP arşivlerini doğrulama, güvenli çıkarma ve envanterleme araçları."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import md5
import json
from math import ceil
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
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


class PartialDirectoryError(RuntimeError):
    """Hedef veya geçici dizin güvenli biçimde devam edilemeyecek durumda olduğunda oluşur."""


class InsufficientDiskSpaceError(RuntimeError):
    """Güvenli çıkarma payı için boş disk alanı yetersiz olduğunda oluşur."""


class ExtractionVerificationError(RuntimeError):
    """Çıkarılmış dosyalar arşiv envanteriyle eşleşmediğinde oluşur."""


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


def _inventory_paths(
    file_names: list[str], explicit_directories: set[str]
) -> dict[str, Any]:
    """Göreli dosya ve klasör yollarından ortak BIDS/EEG envanteri üretir."""
    inferred_directories: set[str] = set(explicit_directories)
    normalized_paths: list[tuple[str, ...]] = []

    for name in [*file_names, *explicit_directories]:
        parts = _normalized_member_parts(name)
        if parts:
            normalized_paths.append(parts)
        upper_bound = len(parts) if name in explicit_directories else len(parts) - 1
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

    for name in file_names:
        parts = _normalized_member_parts(name)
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


def _inventory_members(members: list[ZipInfo]) -> dict[str, Any]:
    """Güvenli ZIP üyelerinden BIDS, oturum ve BDF envanteri üretir."""
    file_names = [info.filename for info in members if not info.is_dir()]
    explicit_directories = {
        info.filename.rstrip("/") for info in members if info.is_dir()
    }
    return _inventory_paths(file_names, explicit_directories)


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
    """Çıkarılmış BBBD klasörünü değiştirmeden tarar ve arşivle aynı envanteri üretir."""
    dataset_path = Path(raw_dir)
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Çıkarılmış veri klasörü bulunamadı: {dataset_path}")

    file_names: list[str] = []
    directory_names: set[str] = set()
    total_file_bytes = 0
    for entry in dataset_path.rglob("*"):
        if entry.is_symlink():
            raise ArchiveSecurityError(
                f"Çıkarılmış veri içinde sembolik bağlantı bulundu: {entry.name}"
            )
        relative = entry.relative_to(dataset_path).as_posix()
        if entry.is_dir():
            directory_names.add(relative)
        elif entry.is_file() and entry.name != ".extraction_complete.json":
            file_names.append(relative)
            total_file_bytes += entry.stat().st_size

    report: dict[str, Any] = {
        "dataset_name": dataset_path.name,
        "total_file_bytes": total_file_bytes,
        "estimated_size_gb": round(total_file_bytes / 1_000_000_000, 6),
    }
    report.update(_inventory_paths(sorted(file_names), directory_names))
    return report


def compare_extracted_to_archive(
    extracted: dict[str, Any], archive: dict[str, Any]
) -> dict[str, Any]:
    """Çıkarılmış klasör sayımlarının doğrulanmış arşiv envanteriyle eşleşmesini ölçer."""
    checks = {
        "file_count": (
            extracted["inventory"]["file_count"] == archive["inventory"]["file_count"]
        ),
        "file_paths": (
            set(extracted["inventory"]["files"]) == set(archive["inventory"]["files"])
        ),
        "total_uncompressed_bytes": (
            extracted["total_file_bytes"] == archive["total_uncompressed_bytes"]
        ),
        "participant_count": (
            extracted["participant_count"] == archive["participant_count"]
        ),
        "session_directory_counts": (
            extracted["session_directory_counts"]
            == archive["session_directory_counts"]
        ),
        "raw_bdf_count": extracted["raw_bdf_count"] == archive["raw_bdf_count"],
        "derivative_bdf_count": (
            extracted["derivative_bdf_count"] == archive["derivative_bdf_count"]
        ),
        "bids_components": (
            extracted["bids_components"] == archive["bids_components"]
        ),
    }
    return {"matches": all(checks.values()), "checks": checks}


def _valid_completion_marker(
    target: Path, archive_report: dict[str, Any]
) -> dict[str, Any]:
    """Tamamlanma işaretini biçim, arşiv kimliği ve temel sayımlar açısından doğrular."""
    marker_path = target / ".extraction_complete.json"
    if not marker_path.is_file():
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: tamamlanma işareti bulunmuyor: {target}"
        )
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: tamamlanma işareti okunamadı: {target}"
        ) from error

    required = {
        "archive_name",
        "archive_md5",
        "extraction_time",
        "file_count",
        "total_uncompressed_bytes",
    }
    if not isinstance(marker, dict) or not required.issubset(marker):
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: tamamlanma işareti geçersiz: {target}"
        )
    try:
        datetime.fromisoformat(str(marker["extraction_time"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: extraction_time geçersiz: {target}"
        ) from error

    expected_values = {
        "archive_name": archive_report["archive_name"],
        "archive_md5": archive_report["calculated_md5"],
        "file_count": archive_report["inventory"]["file_count"],
        "total_uncompressed_bytes": archive_report["total_uncompressed_bytes"],
    }
    if any(marker.get(key) != value for key, value in expected_values.items()):
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: tamamlanma işareti arşivle eşleşmiyor: {target}"
        )
    return marker


def _extract_to_temporary(
    archive_path: Path,
    temporary: Path,
    target: Path,
    archive_report: dict[str, Any],
) -> dict[str, Any]:
    """Doğrulanmış ZIP'i yeni geçici dizine güvenli biçimde çıkarıp atomik taşır."""
    if temporary.exists() or target.exists():
        raise PartialDirectoryError(
            f"PARTIAL_DIRECTORY: hedef veya geçici klasör zaten mevcut: {target}"
        )
    temporary.mkdir(parents=False, exist_ok=False)
    temporary_root = temporary.resolve()

    with ZipFile(archive_path, "r") as archive:
        members = archive.infolist()
        validate_member_paths(members)
        for info in members:
            parts = _normalized_member_parts(info.filename)
            destination = temporary.joinpath(*parts)
            resolved_destination = destination.resolve()
            if not resolved_destination.is_relative_to(temporary_root):
                raise ArchiveSecurityError(
                    f"ZIP Slip/path traversal riski: {info.filename!r}"
                )
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=MD5_CHUNK_SIZE)

    extracted = inspect_raw_dataset(temporary)
    comparison = compare_extracted_to_archive(extracted, archive_report)
    if not comparison["matches"]:
        failed = ", ".join(
            name for name, passed in comparison["checks"].items() if not passed
        )
        raise ExtractionVerificationError(
            f"Çıkarma sonrası arşiv envanteri eşleşmedi: {failed}"
        )

    return _finalize_temporary(
        temporary, target, archive_report, extracted, comparison
    )


def _finalize_temporary(
    temporary: Path,
    target: Path,
    archive_report: dict[str, Any],
    extracted: dict[str, Any],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Tam doğrulanmış geçici klasöre marker yazıp nihai hedefe atomik taşır."""
    if target.exists():
        raise PartialDirectoryError(f"PARTIAL_DIRECTORY: hedef zaten mevcut: {target}")

    marker = {
        "archive_name": archive_report["archive_name"],
        "archive_md5": archive_report["calculated_md5"],
        "extraction_time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "file_count": archive_report["inventory"]["file_count"],
        "total_uncompressed_bytes": archive_report["total_uncompressed_bytes"],
    }
    marker_path = temporary / ".extraction_complete.json"
    if marker_path.exists():
        marker = _valid_completion_marker(temporary, archive_report)
    else:
        with marker_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(marker, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    try:
        temporary.rename(target)
    except OSError:
        marker_path.unlink(missing_ok=True)
        raise
    return {
        "status": "EXTRACTED",
        "target_name": target.name,
        "marker": marker,
        "extracted": extracted,
        "comparison": comparison,
    }


def extract_archives(
    definitions: list[dict[str, Any]],
    raw_root: str | Path,
    safety_multiplier: float = 1.20,
    free_space_bytes: int | None = None,
) -> dict[str, Any]:
    """Arşivlerin tümünü önceden doğrulayıp yeterli alan varsa güvenli biçimde çıkarır."""
    if safety_multiplier < 1:
        raise ValueError("Güvenli disk alanı çarpanı en az 1 olmalıdır.")
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)

    plans: list[dict[str, Any]] = []
    for definition in definitions:
        archive_report = inspect_archive(
            definition["path"],
            definition["expected_md5"],
            definition["experiment"],
        )
        target = root / definition["name"]
        temporary = root / f".extracting_{definition['name']}"
        if target.exists():
            if not target.is_dir():
                raise PartialDirectoryError(
                    f"PARTIAL_DIRECTORY: hedef klasör değil: {target}"
                )
            marker = _valid_completion_marker(target, archive_report)
            state = "SKIPPED"
        else:
            if temporary.exists():
                recovered = inspect_raw_dataset(temporary)
                recovery_comparison = compare_extracted_to_archive(
                    recovered, archive_report
                )
                if not recovery_comparison["matches"]:
                    raise PartialDirectoryError(
                        "PARTIAL_DIRECTORY: geçici klasör arşivle tam eşleşmiyor: "
                        f"{temporary}"
                    )
                marker = None
                state = "RECOVERABLE"
            else:
                marker = None
                recovered = None
                recovery_comparison = None
                state = "PENDING"
        plans.append(
            {
                "definition": definition,
                "archive": archive_report,
                "target": target,
                "temporary": temporary,
                "state": state,
                "marker": marker,
                "recovered": recovered if state == "RECOVERABLE" else None,
                "recovery_comparison": (
                    recovery_comparison if state == "RECOVERABLE" else None
                ),
            }
        )

    pending_bytes = sum(
        plan["archive"]["total_uncompressed_bytes"]
        for plan in plans
        if plan["state"] == "PENDING"
    )
    required_safe_space = ceil(pending_bytes * safety_multiplier)
    measured_free_space = (
        shutil.disk_usage(root).free if free_space_bytes is None else free_space_bytes
    )
    if measured_free_space < required_safe_space:
        raise InsufficientDiskSpaceError(
            "Yetersiz disk alanı: "
            f"boş={measured_free_space}, gerekli={required_safe_space} byte"
        )

    results: list[dict[str, Any]] = []
    for plan in plans:
        if plan["state"] == "SKIPPED":
            extracted = inspect_raw_dataset(plan["target"])
            comparison = compare_extracted_to_archive(extracted, plan["archive"])
            if not comparison["matches"]:
                raise ExtractionVerificationError(
                    f"Tamamlanmış hedef arşivle eşleşmiyor: {plan['target'].name}"
                )
            result = {
                "status": "SKIPPED",
                "target_name": plan["target"].name,
                "marker": plan["marker"],
                "extracted": extracted,
                "comparison": comparison,
            }
        elif plan["state"] == "RECOVERABLE":
            result = _finalize_temporary(
                plan["temporary"],
                plan["target"],
                plan["archive"],
                plan["recovered"],
                plan["recovery_comparison"],
            )
        else:
            result = _extract_to_temporary(
                Path(plan["definition"]["path"]),
                plan["temporary"],
                plan["target"],
                plan["archive"],
            )
        result["experiment"] = plan["definition"]["experiment"]
        result["archive"] = plan["archive"]
        results.append(result)

    return {
        "free_space_bytes": measured_free_space,
        "pending_uncompressed_bytes": pending_bytes,
        "required_safe_space_bytes": required_safe_space,
        "safety_multiplier": safety_multiplier,
        "results": results,
    }


def load_recording(path: str | Path) -> Any:
    """EEG kaydı yüklemeyi sonraki bilimsel işleme aşamasına bırakır."""
    raise NotImplementedError("EEG kaydı yükleme henüz uygulanmamıştır.")
