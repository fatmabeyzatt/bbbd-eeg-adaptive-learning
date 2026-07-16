"""Katılımcı gruplarını ayıran deterministik nested değerlendirme protokolü."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import os
from pathlib import Path
import re
from typing import Any, Iterable

import pandas as pd

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names


CONDITIONS = ("attentive", "distracted_dual_task")
OUTER_COLUMNS = (
    "protocol_version", "outer_fold", "test_participant_key", "test_experiment",
    "test_window_count", "test_attentive_count", "test_distracted_count",
    "train_participant_count", "train_window_count", "source_features_sha256",
)
INNER_COLUMNS = (
    "protocol_version", "outer_fold", "participant_key", "experiment", "inner_fold",
    "window_count", "attentive_count", "distracted_count", "source_features_sha256",
)
CROSS_COLUMNS = (
    "protocol_version", "transfer_fold", "train_experiment", "test_experiment",
    "train_participant_count", "test_participant_count", "train_window_count",
    "test_window_count", "source_features_sha256",
)
ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:Users|home)/)")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def natural_key(value: str) -> tuple[Any, ...]:
    """sub-2 değerini sub-10'dan önce sıralayan işletim sisteminden bağımsız anahtar."""
    return tuple(int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value))


def validate_source_header(columns: Iterable[str]) -> None:
    expected = list(BENCHMARK_METADATA_COLUMNS) + feature_names()
    actual = list(columns)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"Kaynak özellik şeması geçersiz: missing={missing}, extra={extra}")
    if len(feature_names()) != 65:
        raise ValueError("Değerlendirme protokolü tam 65 özellik bekler.")


def summarize_window_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Özellik değerlerini kullanmadan her participant_key için sınıf/pencere sayar."""
    required = {"window_id", "participant_key", "experiment", "subject_id", "condition"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Fold metadata'sında eksik sütunlar: " + ", ".join(missing))
    if frame["window_id"].astype(str).duplicated().any():
        raise ValueError("Kaynak duplicate window_id içeriyor.")
    if not set(frame["condition"].astype(str)) <= set(CONDITIONS):
        raise ValueError("Kaynakta beklenmeyen koşul etiketi var.")
    rows: list[dict[str, Any]] = []
    for participant_key, group in frame.groupby("participant_key", sort=False):
        experiments = sorted({int(value) for value in group["experiment"]})
        subjects = sorted(set(group["subject_id"].astype(str)), key=natural_key)
        if len(experiments) != 1 or len(subjects) != 1:
            raise ValueError(f"participant_key tek deney/subject ile eşleşmiyor: {participant_key}")
        counts = Counter(group["condition"].astype(str))
        missing_conditions = [condition for condition in CONDITIONS if counts[condition] == 0]
        if missing_conditions:
            raise ValueError(
                f"Katılımcıda eksik sınıf var ({participant_key}): {', '.join(missing_conditions)}"
            )
        rows.append({
            "participant_key": str(participant_key),
            "experiment": experiments[0],
            "subject_id": subjects[0],
            "window_count": len(group),
            "attentive_count": int(counts[CONDITIONS[0]]),
            "distracted_count": int(counts[CONDITIONS[1]]),
        })
    rows.sort(key=lambda row: (row["experiment"], natural_key(row["participant_key"])))
    result = pd.DataFrame(rows)
    if result["participant_key"].duplicated().any():
        raise ValueError("participant_key özeti duplicate içeriyor.")
    return result


def load_participant_metadata(
    path: str | Path,
    expected_sha256: str,
    *,
    chunksize: int = 10_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Büyük CSV'den yalnızca fold için gereken beş metadata sütununu okur."""
    source = Path(path)
    actual_hash = file_sha256(source)
    if actual_hash != expected_sha256:
        raise ValueError(
            f"Kaynak features.csv SHA-256 uyuşmuyor: expected={expected_sha256}, actual={actual_hash}"
        )
    header = pd.read_csv(source, nrows=0)
    validate_source_header(header.columns)
    needed = ["window_id", "participant_key", "experiment", "subject_id", "condition"]
    chunks = [pd.DataFrame(chunk) for chunk in pd.read_csv(source, usecols=needed, chunksize=chunksize)]
    metadata = pd.concat(chunks, ignore_index=True)
    participants = summarize_window_metadata(metadata)
    return participants, {
        "source_features_sha256": actual_hash,
        "window_count": len(metadata),
        "feature_count": len(feature_names()),
        "participant_count": len(participants),
        "class_counts": {
            condition: int((metadata["condition"] == condition).sum()) for condition in CONDITIONS
        },
    }


def build_outer_loso_folds(
    participants: pd.DataFrame,
    *,
    protocol_version: str,
    source_sha256: str,
) -> pd.DataFrame:
    ordered = participants.sort_values(
        ["experiment", "participant_key"], key=lambda column: (
            column.map(lambda value: natural_key(str(value)))
            if column.name == "participant_key" else column
        ), kind="mergesort",
    ).reset_index(drop=True)
    total_windows = int(ordered["window_count"].sum())
    rows = []
    for outer_fold, participant in ordered.iterrows():
        rows.append({
            "protocol_version": protocol_version,
            "outer_fold": int(outer_fold),
            "test_participant_key": participant["participant_key"],
            "test_experiment": int(participant["experiment"]),
            "test_window_count": int(participant["window_count"]),
            "test_attentive_count": int(participant["attentive_count"]),
            "test_distracted_count": int(participant["distracted_count"]),
            "train_participant_count": len(ordered) - 1,
            "train_window_count": total_windows - int(participant["window_count"]),
            "source_features_sha256": source_sha256,
        })
    return pd.DataFrame(rows, columns=OUTER_COLUMNS)


def _tie_fold_order(participant_key: str, seed: int, fold_count: int) -> list[int]:
    digest = hashlib.sha256(f"{seed}|{participant_key}".encode("utf-8")).digest()
    start = int.from_bytes(digest[:8], "big") % fold_count
    return [(start + offset) % fold_count for offset in range(fold_count)]


def assign_inner_folds(
    development: pd.DataFrame,
    *,
    fold_count: int,
    seed: int,
) -> dict[str, int]:
    """Büyük katılımcıları önce yerleştirip deney, kişi ve pencere yükünü dengeler."""
    if fold_count < 2 or len(development) < fold_count:
        raise ValueError("Inner fold sayısı geliştirme katılımcı sayısıyla uyumsuz.")
    records = development.to_dict(orient="records")
    records.sort(key=lambda row: (
        -int(row["window_count"]), int(row["experiment"]), natural_key(str(row["participant_key"]))
    ))
    folds = [
        {"participant_count": 0, "window_count": 0, "experiments": Counter()}
        for _ in range(fold_count)
    ]
    assignments: dict[str, int] = {}
    for participant in records:
        experiment = int(participant["experiment"])
        tie_order = _tie_fold_order(str(participant["participant_key"]), seed, fold_count)
        tie_rank = {fold: rank for rank, fold in enumerate(tie_order)}
        selected = min(range(fold_count), key=lambda fold: (
            0 if folds[fold]["experiments"][experiment] == 0 else 1,
            folds[fold]["participant_count"],
            folds[fold]["window_count"],
            folds[fold]["experiments"][experiment],
            tie_rank[fold],
        ))
        assignments[str(participant["participant_key"])] = selected
        folds[selected]["participant_count"] += 1
        folds[selected]["window_count"] += int(participant["window_count"])
        folds[selected]["experiments"][experiment] += 1
    return assignments


def build_inner_group_folds(
    participants: pd.DataFrame,
    outer: pd.DataFrame,
    *,
    protocol_version: str,
    source_sha256: str,
    fold_count: int,
    seed: int,
) -> pd.DataFrame:
    indexed = participants.set_index("participant_key", drop=False)
    all_keys = set(indexed.index.astype(str))
    rows = []
    for outer_row in outer.itertuples(index=False):
        development_keys = all_keys - {str(outer_row.test_participant_key)}
        development = indexed.loc[sorted(development_keys, key=natural_key)].reset_index(drop=True)
        assignments = assign_inner_folds(development, fold_count=fold_count, seed=seed)
        for participant in development.to_dict(orient="records"):
            rows.append({
                "protocol_version": protocol_version,
                "outer_fold": int(outer_row.outer_fold),
                "participant_key": participant["participant_key"],
                "experiment": int(participant["experiment"]),
                "inner_fold": int(assignments[str(participant["participant_key"])]),
                "window_count": int(participant["window_count"]),
                "attentive_count": int(participant["attentive_count"]),
                "distracted_count": int(participant["distracted_count"]),
                "source_features_sha256": source_sha256,
            })
    result = pd.DataFrame(rows, columns=INNER_COLUMNS)
    return result.sort_values(
        ["outer_fold", "inner_fold", "experiment", "participant_key"],
        key=lambda column: (
            column.map(lambda value: natural_key(str(value)))
            if column.name == "participant_key" else column
        ), kind="mergesort",
    ).reset_index(drop=True)


def build_cross_experiment_folds(
    participants: pd.DataFrame,
    *,
    protocol_version: str,
    source_sha256: str,
) -> pd.DataFrame:
    experiments = sorted({int(value) for value in participants["experiment"]})
    if experiments != [2, 3]:
        raise ValueError(f"Deney aktarımı için tam olarak deney 2 ve 3 gerekir: {experiments}")
    rows = []
    for train_experiment, test_experiment in ((2, 3), (3, 2)):
        train = participants.loc[participants["experiment"] == train_experiment]
        test = participants.loc[participants["experiment"] == test_experiment]
        rows.append({
            "protocol_version": protocol_version,
            "transfer_fold": f"train_exp{train_experiment}_test_exp{test_experiment}",
            "train_experiment": train_experiment,
            "test_experiment": test_experiment,
            "train_participant_count": len(train),
            "test_participant_count": len(test),
            "train_window_count": int(train["window_count"].sum()),
            "test_window_count": int(test["window_count"].sum()),
            "source_features_sha256": source_sha256,
        })
    return pd.DataFrame(rows, columns=CROSS_COLUMNS)


def validate_protocol(
    participants: pd.DataFrame,
    outer: pd.DataFrame,
    inner: pd.DataFrame,
    cross: pd.DataFrame,
    *,
    inner_fold_count: int,
) -> dict[str, Any]:
    universe = set(participants["participant_key"].astype(str))
    tested = outer["test_participant_key"].astype(str).tolist()
    if len(tested) != len(universe) or set(tested) != universe or len(set(tested)) != len(tested):
        raise ValueError("Her katılımcı outer testte tam bir kez bulunmalıdır.")
    participant_index = participants.set_index("participant_key")
    balance_rows = []
    leakage_count = 0
    for outer_row in outer.itertuples(index=False):
        test_key = str(outer_row.test_participant_key)
        development = universe - {test_key}
        assigned = inner.loc[inner["outer_fold"] == outer_row.outer_fold]
        assigned_keys = set(assigned["participant_key"].astype(str))
        if assigned_keys != development or len(assigned) != len(development):
            raise ValueError(f"Outer {outer_row.outer_fold}: inner geliştirme ataması eksik/duplicate.")
        if test_key in assigned_keys:
            leakage_count += 1
        fold_rows = []
        for inner_fold in range(inner_fold_count):
            validation = assigned.loc[assigned["inner_fold"] == inner_fold]
            validation_keys = set(validation["participant_key"].astype(str))
            training_keys = development - validation_keys
            if not validation_keys or validation_keys & training_keys:
                raise ValueError("Inner train/validation participant sızıntısı veya boş fold var.")
            if int(validation["attentive_count"].sum()) == 0 or int(validation["distracted_count"].sum()) == 0:
                raise ValueError("Inner validation fold iki sınıfı da içermiyor.")
            possible_both = all(
                int((participant_index.loc[list(development), "experiment"] == experiment).sum())
                >= inner_fold_count for experiment in (2, 3)
            )
            experiments = sorted({int(value) for value in validation["experiment"]})
            if possible_both and experiments != [2, 3]:
                raise ValueError("Mümkün olduğu halde inner validation fold iki deneyi içermiyor.")
            fold_rows.append({
                "inner_fold": inner_fold,
                "participant_count": len(validation_keys),
                "window_count": int(validation["window_count"].sum()),
                "experiment_counts": {
                    str(key): int(value)
                    for key, value in sorted(Counter(validation["experiment"]).items())
                },
            })
        balance_rows.append({
            "outer_fold": int(outer_row.outer_fold),
            "test_participant_key": test_key,
            "participant_count_min": min(row["participant_count"] for row in fold_rows),
            "participant_count_max": max(row["participant_count"] for row in fold_rows),
            "window_count_min": min(row["window_count"] for row in fold_rows),
            "window_count_max": max(row["window_count"] for row in fold_rows),
            "folds": fold_rows,
        })
    if leakage_count:
        raise ValueError(f"Participant sızıntısı bulundu: {leakage_count}")
    if len(cross) != 2 or any(cross["train_experiment"] == cross["test_experiment"]):
        raise ValueError("Cross-experiment aktarım planı geçersiz.")
    return {
        "participant_leakage_count": leakage_count,
        "all_outer_tests_have_both_classes": bool(
            (outer["test_attentive_count"] > 0).all()
            and (outer["test_distracted_count"] > 0).all()
        ),
        "inner_balance_by_outer_fold": balance_rows,
        "inner_participant_count_range": {
            "minimum": min(row["participant_count_min"] for row in balance_rows),
            "maximum": max(row["participant_count_max"] for row in balance_rows),
        },
        "inner_window_count_range": {
            "minimum": min(row["window_count_min"] for row in balance_rows),
            "maximum": max(row["window_count_max"] for row in balance_rows),
        },
    }


def manifest_bytes(frame: pd.DataFrame, columns: tuple[str, ...]) -> bytes:
    if list(frame.columns) != list(columns):
        raise ValueError("Manifest sütun sırası geçersiz.")
    stream = io.StringIO(newline="")
    frame.to_csv(stream, index=False, lineterminator="\n")
    payload = stream.getvalue()
    if ABSOLUTE_PATH.search(payload):
        raise ValueError("Manifest mutlak kullanıcı yolu içeriyor.")
    return payload.encode("utf-8")


def write_manifest_atomic(frame: pd.DataFrame, columns: tuple[str, ...], path: str | Path) -> str:
    output = Path(path)
    temporary = output.with_suffix(output.suffix + ".partial")
    payload = manifest_bytes(frame, columns)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return hashlib.sha256(payload).hexdigest()
