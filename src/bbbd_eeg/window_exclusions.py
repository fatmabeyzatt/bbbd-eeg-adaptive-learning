"""Örtüşme güvenli ve koşullar arasında eşli pencere dışlama politikası."""

from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path
from typing import Any, Iterable

from bbbd_eeg.invalid_window_diagnostics import assert_portable_payload
from bbbd_eeg.windowing import iter_window_metadata


POLICY_NAME = "paired_overlap_safe_near_zero_exclusion_v1"
REASON_ORDER = (
    "near_zero_processed_signal",
    "overlaps_near_zero_processed_signal",
    "paired_condition_counterpart",
)
EXCLUSION_COLUMNS = (
    "window_id",
    "recording_key",
    "participant_key",
    "experiment",
    "subject_id",
    "session",
    "condition",
    "task",
    "window_index",
    "start_sample",
    "stop_sample",
    "start_seconds",
    "stop_seconds",
    "exclusion_policy",
    "is_source_invalid",
    "overlaps_source_invalid",
    "is_paired_counterpart",
    "source_invalid_window_ids",
    "exclusion_reasons",
)
OPPOSITE_CONDITION = {
    "attentive": "distracted_dual_task",
    "distracted_dual_task": "attentive",
}


def intervals_overlap(
    first_start: int, first_stop: int, second_start: int, second_stop: int
) -> bool:
    """Yarı açık iki örnek aralığının pozitif uzunlukta kesişimini sınar."""
    if min(first_start, second_start) < 0:
        raise ValueError("Örnek aralıkları negatif olamaz.")
    if first_stop <= first_start or second_stop <= second_start:
        raise ValueError("Örnek aralıkları pozitif uzunlukta olmalıdır.")
    return first_start < second_stop and second_start < first_stop


def build_full_window_plan(
    records: list[dict[str, Any]], windowing: dict[str, Any]
) -> list[dict[str, Any]]:
    """Uygun kayıtların tam pencere metadata planını deterministik üretir."""
    rows = [
        metadata
        for record in records
        for metadata in iter_window_metadata(record, int(record["n_times"]), windowing)
    ]
    if len({row["window_id"] for row in rows}) != len(rows):
        raise ValueError("Tam pencere planı duplicate window_id içeriyor.")
    return rows


def _sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row["experiment"]),
        row["participant_key"],
        row["task"],
        row["session"],
        int(row["window_index"]),
        row["recording_key"],
    )


def build_paired_overlap_safe_exclusions(
    plan: list[dict[str, Any]],
    source_invalid_rows: list[dict[str, Any]],
    *,
    policy_name: str = POLICY_NAME,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Kaynak, gerçek örtüşen komşu ve karşı koşul pencerelerini tekilleştirir."""
    if not policy_name:
        raise ValueError("Dışlama politikası adı boş olamaz.")
    by_id = {str(row["window_id"]): row for row in plan}
    if len(by_id) != len(plan):
        raise ValueError("Tam planda duplicate window_id var.")
    by_record: dict[str, list[dict[str, Any]]] = {}
    by_record_index: dict[tuple[str, int], dict[str, Any]] = {}
    pair_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in plan:
        by_record.setdefault(str(row["recording_key"]), []).append(row)
        by_record_index[(str(row["recording_key"]), int(row["window_index"]))] = row
        pair_key = (
            int(row["experiment"]), row["participant_key"], row["task"], row["condition"],
            int(row["start_sample"]), int(row["stop_sample"]),
        )
        if pair_key in pair_lookup:
            raise ValueError(f"Karşı koşul eşleme anahtarı duplicate: {pair_key}")
        pair_lookup[pair_key] = row

    sources: list[dict[str, Any]] = []
    for source in source_invalid_rows:
        key = (str(source["recording_key"]), int(source["window_index"]))
        planned = by_record_index.get(key)
        if planned is None:
            raise ValueError(f"Kaynak invalid pencere tam planda yok: {key}")
        for boundary in ("start_sample", "stop_sample"):
            if int(source[boundary]) != int(planned[boundary]):
                raise ValueError(f"Kaynak invalid örnek sınırı planla uyuşmuyor: {key}")
        sources.append(planned)
    source_ids = {str(row["window_id"]) for row in sources}
    if len(source_ids) != len(source_invalid_rows):
        raise ValueError("Kaynak invalid pencereler duplicate içeriyor.")

    state: dict[str, dict[str, set[str]]] = {}

    def add(window: dict[str, Any], reason: str, causal_ids: Iterable[str]) -> None:
        entry = state.setdefault(
            str(window["window_id"]), {"reasons": set(), "source_ids": set()}
        )
        entry["reasons"].add(reason)
        entry["source_ids"].update(causal_ids)

    direct_ids: set[str] = set()
    overlap_relations: dict[str, set[str]] = {}
    for source in sources:
        source_id = str(source["window_id"])
        add(source, "near_zero_processed_signal", [source_id])
        direct_ids.add(source_id)
        for candidate in by_record[str(source["recording_key"])]:
            candidate_id = str(candidate["window_id"])
            if candidate_id == source_id:
                continue
            if intervals_overlap(
                int(candidate["start_sample"]), int(candidate["stop_sample"]),
                int(source["start_sample"]), int(source["stop_sample"]),
            ):
                add(candidate, "overlaps_near_zero_processed_signal", [source_id])
                direct_ids.add(candidate_id)
                overlap_relations.setdefault(candidate_id, set()).add(source_id)

    direct_snapshot = sorted(direct_ids, key=lambda window_id: _sort_key(by_id[window_id]))
    for window_id in direct_snapshot:
        window = by_id[window_id]
        try:
            opposite = OPPOSITE_CONDITION[str(window["condition"])]
        except KeyError as error:
            raise ValueError(f"Bilinmeyen koşul: {window['condition']}") from error
        pair_key = (
            int(window["experiment"]), window["participant_key"], window["task"], opposite,
            int(window["start_sample"]), int(window["stop_sample"]),
        )
        counterpart = pair_lookup.get(pair_key)
        if counterpart is None:
            raise ValueError(
                "Karşı koşul penceresi bulunamadı: "
                f"{window['recording_key']} [{window['start_sample']},{window['stop_sample']})"
            )
        add(counterpart, "paired_condition_counterpart", state[window_id]["source_ids"])

    rows: list[dict[str, Any]] = []
    for window_id in sorted(state, key=lambda value: _sort_key(by_id[value])):
        window = by_id[window_id]
        reasons = [reason for reason in REASON_ORDER if reason in state[window_id]["reasons"]]
        row = {
            "window_id": window_id,
            "recording_key": window["recording_key"],
            "participant_key": window["participant_key"],
            "experiment": int(window["experiment"]),
            "subject_id": window["subject_id"],
            "session": window["session"],
            "condition": window["condition"],
            "task": window["task"],
            "window_index": int(window["window_index"]),
            "start_sample": int(window["start_sample"]),
            "stop_sample": int(window["stop_sample"]),
            "start_seconds": window["start_seconds"],
            "stop_seconds": window["stop_seconds"],
            "exclusion_policy": policy_name,
            "is_source_invalid": window_id in source_ids,
            "overlaps_source_invalid": (
                "overlaps_near_zero_processed_signal" in state[window_id]["reasons"]
            ),
            "is_paired_counterpart": (
                "paired_condition_counterpart" in state[window_id]["reasons"]
            ),
            "source_invalid_window_ids": ";".join(sorted(state[window_id]["source_ids"])),
            "exclusion_reasons": ";".join(reasons),
        }
        rows.append(row)

    _validate_exclusions(rows, plan, sources, pair_lookup, overlap_relations)
    direct_non_source = direct_ids - source_ids
    summary = {
        "exclusion_policy": policy_name,
        "source_invalid_count": len(source_ids),
        "source_invalid_unique_paired_group_count": len(
            {
                (
                    int(row["experiment"]), row["participant_key"], row["task"],
                    int(row["start_sample"]), int(row["stop_sample"]),
                )
                for row in sources
            }
        ),
        "overlap_added_unique_window_count": len(direct_non_source),
        "paired_counterpart_added_unique_window_count": len(state) - len(direct_ids),
        "total_unique_excluded_window_count": len(rows),
    }
    return rows, summary


def _validate_exclusions(
    rows: list[dict[str, Any]],
    plan: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    pair_lookup: dict[tuple[Any, ...], dict[str, Any]],
    overlap_relations: dict[str, set[str]],
) -> None:
    excluded = {row["window_id"]: row for row in rows}
    if len(excluded) != len(rows):
        raise ValueError("Dışlama manifesti duplicate window_id içeriyor.")
    plan_ids = {row["window_id"] for row in plan}
    if not set(excluded) <= plan_ids:
        raise ValueError("Dışlama manifestinde plan dışında window_id var.")
    if not {row["window_id"] for row in sources} <= set(excluded):
        raise ValueError("Kaynak invalid pencerelerin tamamı dışlanmadı.")
    source_by_id = {row["window_id"]: row for row in sources}
    for row in rows:
        opposite = OPPOSITE_CONDITION[row["condition"]]
        pair_key = (
            int(row["experiment"]), row["participant_key"], row["task"], opposite,
            int(row["start_sample"]), int(row["stop_sample"]),
        )
        counterpart = pair_lookup.get(pair_key)
        if counterpart is None or counterpart["window_id"] not in excluded:
            raise ValueError(f"Dışlanan pencerenin karşı koşul eşi eksik: {row['window_id']}")
        if row["overlaps_source_invalid"]:
            causal_ids = overlap_relations.get(row["window_id"], set())
            if not causal_ids or not any(
                intervals_overlap(
                    int(row["start_sample"]), int(row["stop_sample"]),
                    int(source_by_id[source_id]["start_sample"]),
                    int(source_by_id[source_id]["stop_sample"]),
                )
                for source_id in causal_ids
            ):
                raise ValueError("Örtüşme gerekçesi gerçek örnek kesişimi olmadan verildi.")
    conditions = Counter(row["condition"] for row in rows)
    if conditions["attentive"] != conditions["distracted_dual_task"]:
        raise ValueError(f"Dışlama sınıf dengesi bozuk: {dict(conditions)}")
    assert_portable_payload(rows)


def enrich_exclusion_summary(
    base: dict[str, Any], plan: list[dict[str, Any]], exclusions: list[dict[str, Any]]
) -> dict[str, Any]:
    original_classes = Counter(row["condition"] for row in plan)
    excluded_classes = Counter(row["condition"] for row in exclusions)
    final_classes = {
        condition: original_classes[condition] - excluded_classes[condition]
        for condition in sorted(original_classes)
    }
    if len(set(final_classes.values())) != 1:
        raise ValueError(f"Final sınıf dengesi bozuk: {final_classes}")
    excluded_by_group = Counter(
        (int(row["experiment"]), row["participant_key"], row["task"])
        for row in exclusions
    )
    original_participants = Counter(row["participant_key"] for row in plan)
    excluded_participants = Counter(row["participant_key"] for row in exclusions)
    remaining_participants = [
        key for key, count in original_participants.items()
        if count - excluded_participants[key] > 0
    ]
    result = {
        **base,
        "condition_exclusion_counts": dict(sorted(excluded_classes.items())),
        "experiment_participant_task_exclusion_counts": [
            {
                "experiment": key[0], "participant_key": key[1], "task": key[2], "count": count
            }
            for key, count in sorted(excluded_by_group.items())
        ],
        "original_total_window_count": len(plan),
        "final_total_window_count": len(plan) - len(exclusions),
        "final_condition_counts": final_classes,
        "final_participant_count": len(remaining_participants),
        "data_loss_percentage": len(exclusions) / len(plan) * 100.0,
    }
    assert_portable_payload(result)
    return result


def exclusion_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=EXCLUSION_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                column: (
                    "true" if row[column] is True else "false" if row[column] is False else row[column]
                )
                for column in EXCLUSION_COLUMNS
            }
        )
    return stream.getvalue().encode("utf-8")


def write_exclusion_manifest(rows: list[dict[str, Any]], path: str | Path) -> str:
    payload = exclusion_csv_bytes(rows)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(output)
    return sha256(payload).hexdigest()
