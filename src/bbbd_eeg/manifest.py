"""Çıkarılmış BBBD BDF dosyalarından deterministik kayıt manifesti üretir."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any


MANIFEST_COLUMNS = (
    "experiment",
    "subject_id",
    "participant_key",
    "session",
    "condition",
    "task",
    "recording_key",
    "raw_bdf_relative_path",
    "processed_bdf_relative_path",
    "has_raw",
    "has_processed",
    "raw_size_bytes",
    "processed_size_bytes",
    "has_processed_condition_pair",
    "usable_for_primary_analysis",
    "exclusion_reason",
)
DERIVATIVE_ONLY_ENTITIES = {
    "desc",
    "den",
    "from",
    "hemi",
    "label",
    "mode",
    "proc",
    "res",
    "space",
    "to",
}
ENTITY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9]+$")


class DuplicateRecordingError(ValueError):
    """Aynı manifest anahtarında birden fazla ham veya işlenmiş BDF bulunduğunda oluşur."""


def parse_bids_entities(path: str | Path) -> dict[str, str]:
    """BIDS varlıklarını BDF dosya adından, token sırasına güvenmeden ayrıştırır."""
    name = PurePosixPath(str(path).replace("\\", "/")).name
    if not name.casefold().endswith(".bdf"):
        raise ValueError(f"BDF uzantısı bekleniyordu: {name}")
    stem = name[:-4]
    entities: dict[str, str] = {}
    for token in stem.split("_"):
        if "-" not in token:
            continue
        key, value = token.split("-", 1)
        key = key.casefold()
        if not ENTITY_KEY_PATTERN.fullmatch(key) or not value:
            raise ValueError(f"Geçersiz BIDS varlığı: {token!r}")
        if key in entities:
            raise ValueError(f"Dosya adında yinelenen BIDS varlığı: {key}")
        entities[key] = value
    return entities


def _recording_identity(
    experiment: int, entities: dict[str, str]
) -> tuple[int, str, str, str, tuple[tuple[str, str], ...]]:
    """Ham ve türev kayıtları eşleştiren, türeve özgü varlıklardan arındırılmış anahtarı kurar."""
    subject_id = f"sub-{entities['sub']}" if entities.get("sub") else ""
    session = f"ses-{entities['ses']}" if entities.get("ses") else ""
    task = entities.get("task", "")
    extras = tuple(
        sorted(
            (key, value)
            for key, value in entities.items()
            if key not in {"sub", "ses", "task"} | DERIVATIVE_ONLY_ENTITIES
        )
    )
    return experiment, subject_id, task, session, extras


def _format_recording_key(
    identity: tuple[int, str, str, str, tuple[tuple[str, str], ...]]
) -> str:
    """Kayıt kimliğini taşınabilir ve okunabilir metne dönüştürür."""
    experiment, subject_id, task, session, extras = identity
    parts = [
        f"experiment-{experiment}",
        subject_id or "sub-unknown",
        f"task-{task}" if task else "task-unknown",
        session or "ses-unknown",
    ]
    parts.extend(f"{key}-{value}" for key, value in extras)
    return "|".join(parts)


def _discover_bdf_records(
    experiment_roots: dict[int, Path],
) -> dict[
    tuple[int, str, str, str, tuple[tuple[str, str], ...]],
    dict[str, dict[str, Any]],
]:
    """BDF dosya metadata'sını sinyal içeriğini açmadan ham/işlenmiş anahtarlara toplar."""
    discovered: dict[
        tuple[int, str, str, str, tuple[tuple[str, str], ...]],
        dict[str, dict[str, Any]],
    ] = {}
    for experiment, root in sorted(experiment_roots.items()):
        if not root.is_dir():
            raise FileNotFoundError(f"Deney klasörü bulunamadı: {root}")
        paths = sorted(
            (
                path
                for path in root.rglob("*")
                if path.is_file() and path.suffix.casefold() == ".bdf"
            ),
            key=lambda path: path.relative_to(root).as_posix(),
        )
        for path in paths:
            relative = path.relative_to(root).as_posix()
            entities = parse_bids_entities(relative)
            identity = _recording_identity(experiment, entities)
            side = (
                "processed"
                if "derivatives" in (part.casefold() for part in PurePosixPath(relative).parts)
                else "raw"
            )
            sides = discovered.setdefault(identity, {})
            if side in sides:
                raise DuplicateRecordingError(
                    "Duplicate kayıt anahtarı: "
                    f"{_format_recording_key(identity)}; {sides[side]['relative_path']!r} "
                    f"ve {relative!r}"
                )
            sides[side] = {
                "relative_path": relative,
                "size_bytes": path.stat().st_size,
                "entities": entities,
            }
    return discovered


def build_eeg_manifest(
    experiment_roots: dict[int, Path],
    attentive_session: str = "ses-01",
    distracted_session: str = "ses-02",
) -> list[dict[str, Any]]:
    """Ham ve işlenmiş BDF metadata'sını birleştirip ana analiz uygunluğunu belirler."""
    discovered = _discover_bdf_records(experiment_roots)
    known_conditions = {
        attentive_session: "attentive",
        distracted_session: "distracted_dual_task",
    }

    processed_sessions: dict[tuple[int, str, str], set[str]] = defaultdict(set)
    for identity, sides in discovered.items():
        experiment, subject_id, task, session, _ = identity
        if "processed" in sides:
            processed_sessions[(experiment, subject_id, task)].add(session)

    complete_pair_groups = {
        group
        for group, sessions in processed_sessions.items()
        if attentive_session in sessions and distracted_session in sessions
    }
    rows: list[dict[str, Any]] = []
    for identity, sides in discovered.items():
        experiment, subject_id, task, session, _ = identity
        raw = sides.get("raw")
        processed = sides.get("processed")
        condition = known_conditions.get(session, "")
        has_pair = (experiment, subject_id, task) in complete_pair_groups

        reasons: list[str] = []
        if raw is None:
            reasons.append("missing_raw")
        if processed is None:
            reasons.append("missing_processed")
        if not subject_id:
            reasons.append("missing_subject_id")
        if not task:
            reasons.append("missing_task")
        if not condition:
            reasons.append("unknown_session")
        if not has_pair:
            reasons.append("missing_condition_pair")

        rows.append(
            {
                "experiment": experiment,
                "subject_id": subject_id,
                "participant_key": f"exp{experiment}_{subject_id}",
                "session": session,
                "condition": condition,
                "task": task,
                "recording_key": _format_recording_key(identity),
                "raw_bdf_relative_path": raw["relative_path"] if raw else "",
                "processed_bdf_relative_path": (
                    processed["relative_path"] if processed else ""
                ),
                "has_raw": raw is not None,
                "has_processed": processed is not None,
                "raw_size_bytes": raw["size_bytes"] if raw else 0,
                "processed_size_bytes": processed["size_bytes"] if processed else 0,
                "has_processed_condition_pair": has_pair,
                "usable_for_primary_analysis": not reasons,
                "exclusion_reason": ";".join(reasons),
            }
        )

    return sorted(
        rows,
        key=lambda row: (
            row["experiment"],
            row["subject_id"],
            row["task"],
            row["session"],
            row["recording_key"],
        ),
    )


def discover_subject_ids(root: str | Path) -> set[str]:
    """Deney kökündeki BIDS katılımcı klasör adlarını demografik dosya okumadan bulur."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Deney klasörü bulunamadı: {dataset_root}")
    return {
        entry.name
        for entry in dataset_root.iterdir()
        if entry.is_dir()
        and not entry.is_symlink()
        and re.fullmatch(r"sub-[A-Za-z0-9]+", entry.name)
    }


def summarize_manifest(
    rows: list[dict[str, Any]],
    participant_universe: dict[int, set[str]] | None = None,
) -> dict[str, Any]:
    """Manifest kayıtlarını deney bazında sayar ve eksik işlenmiş anahtarları listeler."""
    experiments: dict[str, Any] = {}
    all_participant_keys: set[str] = set()
    all_usable_participant_keys: set[str] = set()
    all_fully_excluded_details: list[dict[str, Any]] = []
    for experiment in sorted({int(row["experiment"]) for row in rows}):
        experiment_rows = [row for row in rows if row["experiment"] == experiment]
        manifest_subjects = {
            row["subject_id"] for row in experiment_rows if row["subject_id"]
        }
        subjects = manifest_subjects | (
            set(participant_universe.get(experiment, set()))
            if participant_universe is not None
            else set()
        )
        participant_keys = {
            f"exp{experiment}_{subject_id}" for subject_id in subjects
        }
        usable_participant_keys = {
            row["participant_key"]
            for row in experiment_rows
            if row["usable_for_primary_analysis"] and row["participant_key"]
        }
        fully_excluded_keys = sorted(participant_keys - usable_participant_keys)
        participant_reason_counts: dict[str, Counter[str]] = defaultdict(Counter)
        exclusion_counts: Counter[str] = Counter()
        for row in experiment_rows:
            if row["exclusion_reason"]:
                reasons = row["exclusion_reason"].split(";")
                exclusion_counts.update(reasons)
                participant_reason_counts[row["participant_key"]].update(reasons)
        fully_excluded_details = [
            {
                "participant_key": participant_key,
                "exclusion_reasons": (
                    sorted(participant_reason_counts[participant_key])
                    if participant_reason_counts[participant_key]
                    else ["no_eeg_recordings"]
                ),
            }
            for participant_key in fully_excluded_keys
        ]
        processed_pair_groups = {
            (row["subject_id"], row["task"])
            for row in experiment_rows
            if row["has_processed_condition_pair"]
        }
        missing_processed = [
            {
                "subject_id": row["subject_id"],
                "task": row["task"],
                "session": row["session"],
                "recording_key": row["recording_key"],
            }
            for row in experiment_rows
            if row["has_raw"] and not row["has_processed"]
        ]
        experiments[str(experiment)] = {
            "total_unique_records": len(experiment_rows),
            "raw_records": sum(bool(row["has_raw"]) for row in experiment_rows),
            "processed_records": sum(
                bool(row["has_processed"]) for row in experiment_rows
            ),
            "raw_without_processed": len(missing_processed),
            "processed_without_raw": sum(
                bool(row["has_processed"] and not row["has_raw"])
                for row in experiment_rows
            ),
            "records_by_session": dict(
                sorted(Counter(row["session"] or "unknown" for row in experiment_rows).items())
            ),
            "complete_processed_condition_pair_count": len(processed_pair_groups),
            "usable_records": sum(
                bool(row["usable_for_primary_analysis"]) for row in experiment_rows
            ),
            "total_participants": len(subjects),
            "usable_participants": len(usable_participant_keys),
            "unusable_participants": len(fully_excluded_keys),
            "total_unique_participant_keys": len(participant_keys),
            "usable_unique_participant_keys": len(usable_participant_keys),
            "fully_excluded_participant_keys": fully_excluded_keys,
            "fully_excluded_participant_details": fully_excluded_details,
            "exclusion_reason_distribution": dict(sorted(exclusion_counts.items())),
            "missing_processed_records": missing_processed,
        }
        all_participant_keys.update(participant_keys)
        all_usable_participant_keys.update(usable_participant_keys)
        all_fully_excluded_details.extend(fully_excluded_details)

    usable_rows = [row for row in rows if row["usable_for_primary_analysis"]]
    return {
        "experiments": experiments,
        "overall": {
            "total_unique_records": len(rows),
            "usable_records": len(usable_rows),
            "usable_participants": len(all_usable_participant_keys),
            "unusable_participants": len(
                all_participant_keys - all_usable_participant_keys
            ),
            "total_unique_participant_keys": len(all_participant_keys),
            "usable_unique_participant_keys": len(all_usable_participant_keys),
            "fully_excluded_participant_keys": sorted(
                all_participant_keys - all_usable_participant_keys
            ),
            "fully_excluded_participant_details": sorted(
                all_fully_excluded_details,
                key=lambda item: item["participant_key"],
            ),
        },
    }


def write_manifest_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Manifesti sabit sütun ve satır sırasıyla, göreli POSIX yollar kullanarak yazar."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for column in (
                "has_raw",
                "has_processed",
                "has_processed_condition_pair",
                "usable_for_primary_analysis",
            ):
                serialized[column] = "true" if row[column] else "false"
            writer.writerow({column: serialized[column] for column in MANIFEST_COLUMNS})
    temporary.replace(output_path)


def write_manifest_summary(summary: dict[str, Any], path: str | Path) -> None:
    """Manifest özetini deterministik JSON biçiminde yazar."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(output_path)
