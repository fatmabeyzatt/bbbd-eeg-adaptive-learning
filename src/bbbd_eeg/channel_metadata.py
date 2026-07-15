"""BBBD EEG kanal, elektrot ve BIDS yan dosya metadata incelemesi."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import yaml


EXPECTED_CHANNEL_COUNT = 64
SIDECAR_SPECS = {
    "channels_tsv": ("channels", ".tsv"),
    "electrodes_tsv": ("electrodes", ".tsv"),
    "coordsystem_json": ("coordsystem", ".json"),
    "eeg_json": ("eeg", ".json"),
}
REGION_ORDER = ("frontal", "central", "temporal", "parietal", "occipital")
SPECIAL_PREFIX_REGIONS = {
    "FP": "frontal",
    "AF": "frontal",
    "FC": "central",
    "FT": "temporal",
    "CP": "parietal",
    "TP": "temporal",
    "PO": "occipital",
}
SIMPLE_PREFIX_REGIONS = {
    "F": "frontal",
    "C": "central",
    "T": "temporal",
    "P": "parietal",
    "O": "occipital",
    "I": "occipital",
}
REQUESTED_EEG_FIELDS = (
    "SamplingFrequency",
    "PowerLineFrequency",
    "EEGReference",
    "EEGGround",
    "SoftwareFilters",
)


def _safe_relative(value: str) -> PurePosixPath:
    relative = PurePosixPath(value)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Güvensiz göreli yol: {value!r}")
    if re.match(r"^[A-Za-z]:", value):
        raise ValueError(f"Mutlak Windows yolu kabul edilmez: {value!r}")
    return relative


def parse_bids_entities(path: str | PurePosixPath) -> tuple[dict[str, str], str]:
    """Bir BIDS dosya adındaki entity değerlerini sabit konuma güvenmeden ayrıştırır."""
    relative = _safe_relative(str(path))
    name = relative.name
    stem = name
    for extension in (".tsv.gz", ".json", ".tsv", ".bdf"):
        if stem.casefold().endswith(extension):
            stem = stem[: -len(extension)]
            break
    parts = stem.split("_")
    suffix = parts[-1].casefold()
    entities: dict[str, str] = {}
    for token in parts[:-1]:
        if "-" not in token:
            continue
        key, value = token.split("-", 1)
        if not key or not value or key in entities:
            raise ValueError(f"Geçersiz BIDS entity dizisi: {name!r}")
        entities[key.casefold()] = value
    return entities, suffix


def find_inherited_sidecar(
    dataset_root: str | Path,
    recording_relative_path: str,
    suffix: str,
    extension: str,
) -> Path | None:
    """BIDS inheritance için entity uyumlu, en özgül ve en yakın yan dosyayı bulur."""
    root = Path(dataset_root).resolve()
    relative = _safe_relative(recording_relative_path)
    recording = root.joinpath(*relative.parts)
    parent = recording.parent.resolve()
    if root != parent and root not in parent.parents:
        raise ValueError("Kayıt yolu veri kümesi kökünün dışına çıkıyor.")
    target_entities, _ = parse_bids_entities(relative)

    ancestors: list[Path] = []
    current = parent
    while True:
        ancestors.append(current)
        if current == root:
            break
        if root not in current.parents:
            raise ValueError("BIDS üst dizin zinciri veri kümesi dışına çıktı.")
        current = current.parent

    candidates: list[tuple[int, int, Path]] = []
    expected_suffix = suffix.casefold()
    for directory in ancestors:
        for candidate in directory.glob(f"*_{suffix}{extension}"):
            entities, candidate_suffix = parse_bids_entities(candidate.name)
            if candidate_suffix != expected_suffix:
                continue
            if all(target_entities.get(key) == value for key, value in entities.items()):
                depth = len(candidate.parent.relative_to(root).parts)
                candidates.append((len(entities), depth, candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2].name.casefold()))
    best = candidates[0]
    tied = [item for item in candidates if item[:2] == best[:2]]
    if len(tied) > 1:
        names = ", ".join(item[2].name for item in tied)
        raise ValueError(f"Belirsiz BIDS inheritance yan dosyaları: {names}")
    return best[2]


def assign_channel_region(channel_name: str) -> str:
    """Kanalı büyük/küçük harften bağımsız, çakışmayan anatomik aday bölgeye atar."""
    normalized = channel_name.strip().upper()
    if not re.fullmatch(r"[A-Z]+(?:\d+|Z)", normalized):
        raise ValueError(f"Atanamayan kanal adı: {channel_name!r}")
    for prefix in ("FP", "AF", "FC", "FT", "CP", "TP", "PO"):
        if normalized.startswith(prefix):
            return SPECIAL_PREFIX_REGIONS[prefix]
    region = SIMPLE_PREFIX_REGIONS.get(normalized[0])
    if region is None:
        raise ValueError(f"Atanamayan kanal adı: {channel_name!r}")
    return region


def build_channel_regions(channel_names: Iterable[str]) -> dict[str, list[str]]:
    """Her benzersiz kanalı tam bir kez bölgeye atar; eksik/tekrarlı adları reddeder."""
    names = list(channel_names)
    if len(names) != EXPECTED_CHANNEL_COUNT:
        raise ValueError(f"Tam olarak {EXPECTED_CHANNEL_COUNT} kanal bekleniyor; bulunan={len(names)}")
    folded = [name.casefold() for name in names]
    duplicates = sorted(name for name, count in Counter(folded).items() if count > 1)
    if duplicates:
        raise ValueError(f"Tekrarlanan kanal adları: {', '.join(duplicates)}")
    regions = {region: [] for region in REGION_ORDER}
    for name in names:
        regions[assign_channel_region(name)].append(name)
    assigned = [name for region in REGION_ORDER for name in regions[region]]
    if len(assigned) != len(names) or set(map(str.casefold, assigned)) != set(folded):
        raise ValueError("Kanal bölge eşlemesi eksik veya çakışmalı.")
    return regions


def validate_channel_sequences(
    sequences: Iterable[Iterable[str]], expected_count: int = EXPECTED_CHANNEL_COUNT
) -> list[str]:
    """Kanal sayısı, benzersizliği, adları ve sırası bütün kayıtlarda aynı olmalı."""
    rows = [list(sequence) for sequence in sequences]
    if not rows:
        raise ValueError("Doğrulanacak kanal dizisi yok.")
    reference = rows[0]
    if len(reference) != expected_count or len(set(map(str.casefold, reference))) != expected_count:
        raise ValueError("Referans kanal dizisi 64 benzersiz kanal içermiyor.")
    for index, sequence in enumerate(rows[1:], start=2):
        if sequence != reference:
            raise ValueError(f"Kayıt {index} farklı kanal adı veya sırasına sahip.")
    return reference


def read_channels_metadata(path: str | Path) -> dict[str, Any]:
    """channels.tsv type/unit ve opsiyonel bad kanal bilgisini okur."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or "name" not in rows[0] or "type" not in rows[0] or "units" not in rows[0]:
        raise ValueError(f"Geçersiz channels.tsv: {Path(path).name}")
    bad = [
        row["name"]
        for row in rows
        if row.get("status", "").strip().casefold() == "bad"
    ]
    return {
        "channel_names": [row["name"] for row in rows],
        "type_units": sorted({(row["type"], row["units"]) for row in rows}),
        "bad_channels": bad,
        "status_column_present": "status" in rows[0],
    }


def read_electrodes_metadata(path: str | Path) -> dict[str, Any]:
    """electrodes.tsv içindeki kanal adları ile sonlu 3B koordinatları doğrular."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    coordinates: dict[str, list[float]] = {}
    for row in rows:
        try:
            xyz = [float(row[axis]) for axis in ("x", "y", "z")]
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(xyz).all():
            coordinates[row.get("name", "")] = xyz
    return {"coordinates": coordinates, "electrode_count": len(rows)}


def _json_value_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_eligible_records(
    manifest_path: str | Path, qc_path: str | Path
) -> list[dict[str, str]]:
    """Manifest uygunluğu ile header PASS kesişimini recording_key üzerinden yükler."""
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as stream:
        manifest = {
            row["recording_key"]: row
            for row in csv.DictReader(stream)
            if row.get("usable_for_primary_analysis", "").casefold() == "true"
        }
    with Path(qc_path).open("r", encoding="utf-8", newline="") as stream:
        passed = {
            row["recording_key"]: row
            for row in csv.DictReader(stream)
            if row.get("header_qc_pass", "").casefold() == "true"
        }
    keys = sorted(
        set(manifest) & set(passed),
        key=lambda key: (
            int(manifest[key]["experiment"]),
            manifest[key]["participant_key"],
            manifest[key]["task"],
            manifest[key]["session"],
            key,
        ),
    )
    if not keys:
        raise ValueError("Manifest/QC kesişiminde uygun kayıt bulunamadı.")
    return [manifest[key] for key in keys]


def _relative_source(path: Path | None, root: Path) -> str | None:
    return path.relative_to(root).as_posix() if path is not None else None


def _inspect_bdf_header(path: Path) -> dict[str, Any]:
    raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    try:
        eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
        names = [raw.ch_names[index] for index in eeg_picks]
        original_units = sorted(set(raw._orig_units.get(name, "UNKNOWN") for name in names))
        internal_volts = all(int(raw.info["chs"][index]["unit"]) == 107 for index in eeg_picks)
        return {
            "channel_names": names,
            "original_units": original_units,
            "mne_internal_unit": "V" if internal_volts else "UNKNOWN",
            "mne_converts_to_volts": internal_volts,
        }
    finally:
        raw.close()


def _montage_matches(channel_names: list[str]) -> tuple[str, list[dict[str, Any]], dict[str, list[float]]]:
    wanted = {name.casefold(): name for name in channel_names}
    matches: list[dict[str, Any]] = []
    exact: list[str] = []
    positions_by_montage: dict[str, dict[str, list[float]]] = {}
    for montage_name in mne.channels.get_builtin_montages():
        montage = mne.channels.make_standard_montage(montage_name)
        actual = {name.casefold(): name for name in montage.ch_names}
        common = sorted(set(wanted) & set(actual))
        if len(common) == len(wanted):
            exact_set = len(actual) == len(wanted)
            matches.append(
                {
                    "name": montage_name,
                    "matched_channel_count": len(common),
                    "exact_channel_set": exact_set,
                }
            )
            if exact_set:
                exact.append(montage_name)
            montage_positions = montage.get_positions()["ch_pos"]
            positions_by_montage[montage_name] = {
                wanted[key]: [float(value) for value in montage_positions[actual[key]]]
                for key in common
            }
    preferred = "biosemi64" if "biosemi64" in exact else (sorted(exact)[0] if exact else "")
    if not preferred:
        raise ValueError("Bütün kanalları kapsayan uygun standart MNE montajı bulunamadı.")
    return preferred, sorted(matches, key=lambda row: row["name"]), positions_by_montage[preferred]


def inspect_channel_metadata(
    manifest_path: str | Path,
    qc_path: str | Path,
    raw_root: str | Path,
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, list[float]]]:
    """Uygun/PASS kayıtların BDF header ve BIDS yan dosyalarını salt okunur inceler."""
    records = load_eligible_records(manifest_path, qc_path)
    root = Path(raw_root)
    sequences: list[list[str]] = []
    original_unit_distribution: Counter[str] = Counter()
    internal_unit_distribution: Counter[str] = Counter()
    converts_to_volts = True
    missing: dict[str, list[str]] = {key: [] for key in SIDECAR_SPECS}
    bad_records: list[dict[str, Any]] = []
    type_units: Counter[str] = Counter()
    status_column_records = 0
    coordinate_complete_records = 0
    coordinate_signatures: Counter[str] = Counter()
    eeg_fields: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    coordinate_fields: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    sidecar_resolution_counts: dict[str, Counter[str]] = {
        key: Counter() for key in SIDECAR_SPECS
    }

    for record in records:
        experiment = str(record["experiment"])
        dataset_root = (root / f"experiment{experiment}").resolve()
        processed = _safe_relative(record["processed_bdf_relative_path"])
        bdf_path = dataset_root.joinpath(*processed.parts)
        bdf = _inspect_bdf_header(bdf_path)
        sequences.append(bdf["channel_names"])
        for unit in bdf["original_units"]:
            original_unit_distribution[unit] += 1
        internal_unit_distribution[bdf["mne_internal_unit"]] += 1
        converts_to_volts = converts_to_volts and bdf["mne_converts_to_volts"]

        raw_relative = record["raw_bdf_relative_path"]
        sidecars: dict[str, Path | None] = {}
        for kind, (suffix, extension) in SIDECAR_SPECS.items():
            found = find_inherited_sidecar(dataset_root, raw_relative, suffix, extension)
            sidecars[kind] = found
            if found is None:
                missing[kind].append(record["recording_key"])
            else:
                relative_source = _relative_source(found, dataset_root)
                sidecar_resolution_counts[kind][relative_source or ""] += 1

        channels_path = sidecars["channels_tsv"]
        if channels_path is not None:
            channels = read_channels_metadata(channels_path)
            if channels["channel_names"] != bdf["channel_names"]:
                raise ValueError(
                    f"channels.tsv/BDF kanal sırası uyuşmuyor: {record['recording_key']}"
                )
            for channel_type, unit in channels["type_units"]:
                type_units[f"{channel_type}|{unit}"] += 1
            if channels["status_column_present"]:
                status_column_records += 1
            if channels["bad_channels"]:
                bad_records.append(
                    {
                        "recording_key": record["recording_key"],
                        "channels": channels["bad_channels"],
                    }
                )

        electrodes_path = sidecars["electrodes_tsv"]
        if electrodes_path is not None:
            electrodes = read_electrodes_metadata(electrodes_path)
            folded_coordinates = {key.casefold(): value for key, value in electrodes["coordinates"].items()}
            if all(name.casefold() in folded_coordinates for name in bdf["channel_names"]):
                coordinate_complete_records += 1
                payload = [folded_coordinates[name.casefold()] for name in bdf["channel_names"]]
                coordinate_signatures[sha256(json.dumps(payload).encode()).hexdigest()] += 1

        eeg_path = sidecars["eeg_json"]
        if eeg_path is not None:
            metadata = json.loads(eeg_path.read_text(encoding="utf-8-sig"))
            for field in REQUESTED_EEG_FIELDS:
                value = metadata.get(field, "MISSING")
                eeg_fields[experiment][field][_json_value_key(value)] += 1

        coordsystem_path = sidecars["coordsystem_json"]
        if coordsystem_path is not None:
            metadata = json.loads(coordsystem_path.read_text(encoding="utf-8-sig"))
            for field in ("EEGCoordinateSystem", "EEGCoordinateUnits"):
                value = metadata.get(field, "MISSING")
                coordinate_fields[experiment][field][_json_value_key(value)] += 1

    channel_names = validate_channel_sequences(sequences)
    regions = build_channel_regions(channel_names)
    preferred_montage, montage_matches, montage_positions = _montage_matches(channel_names)
    reference_values = {
        value
        for experiment in eeg_fields.values()
        for value in experiment["EEGReference"]
    }
    reference = "UNKNOWN"
    if reference_values and reference_values != {'"none"'}:
        reference = "MULTIPLE_OR_DOCUMENTED"

    def distributions(source: dict[str, dict[str, Counter[str]]]) -> dict[str, Any]:
        return {
            experiment: {
                field: dict(sorted(counter.items()))
                for field, counter in sorted(fields.items())
            }
            for experiment, fields in sorted(source.items())
        }

    report = {
        "eligible_header_qc_pass_records": len(records),
        "ordered_channel_names": channel_names,
        "channel_count": len(channel_names),
        "distinct_channel_sequences": len({tuple(row) for row in sequences}),
        "channel_order_consistent": True,
        "matching_mne_montage": preferred_montage,
        "other_covering_mne_montages": montage_matches,
        "standard_montage_coordinate_channel_count": len(montage_positions),
        "all_channels_have_standard_3d_coordinates": len(montage_positions) == len(channel_names),
        "bids_coordinate_complete_records": coordinate_complete_records,
        "bids_coordinate_signature_distribution": dict(sorted(coordinate_signatures.items())),
        "regions": regions,
        "region_counts": {key: len(value) for key, value in regions.items()},
        "unassigned_channels": [],
        "multiply_assigned_channels": [],
        "region_mapping_usable": True,
        "region_mapping_status": "verified",
        "bids_eeg_metadata_by_experiment": distributions(eeg_fields),
        "bids_coordinate_metadata_by_experiment": distributions(coordinate_fields),
        "metadata_differences": _metadata_differences(eeg_fields, coordinate_fields),
        "eeg_reference": reference,
        "eeg_reference_note": (
            "BIDS EEGReference='none' does not document an applied reference; no reference is inferred."
        ),
        "channel_type_unit_distribution": dict(sorted(type_units.items())),
        "bdf_original_unit_distribution": dict(sorted(original_unit_distribution.items())),
        "mne_internal_unit_distribution": dict(sorted(internal_unit_distribution.items())),
        "mne_converts_eeg_data_to_volts": converts_to_volts,
        "bad_channel_records": bad_records,
        "bad_channel_record_count": len(bad_records),
        "bad_channel_occurrence_count": sum(len(row["channels"]) for row in bad_records),
        "channels_status_column_record_count": status_column_records,
        "missing_sidecars": missing,
        "missing_sidecar_counts": {key: len(value) for key, value in missing.items()},
        "sidecar_resolution": {
            key: {
                "resolved_record_count": sum(counter.values()),
                "distinct_source_count": len(counter),
            }
            for key, counter in sidecar_resolution_counts.items()
        },
        "paths_are_dataset_relative": True,
        "signal_processing_performed": False,
    }
    return report, regions, montage_positions


def _metadata_differences(
    eeg_fields: dict[str, dict[str, Counter[str]]],
    coordinate_fields: dict[str, dict[str, Counter[str]]],
) -> dict[str, Any]:
    differences: dict[str, Any] = {}
    for field in REQUESTED_EEG_FIELDS:
        values = {
            experiment: sorted(fields[field])
            for experiment, fields in eeg_fields.items()
        }
        if len({tuple(value) for value in values.values()}) > 1:
            differences[field] = values
    for field in ("EEGCoordinateSystem", "EEGCoordinateUnits"):
        values = {
            experiment: sorted(fields[field])
            for experiment, fields in coordinate_fields.items()
        }
        if len({tuple(value) for value in values.values()}) > 1:
            differences[field] = values
    return differences


def write_report(report: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def write_channel_regions(
    regions: dict[str, list[str]], montage_name: str, path: str | Path
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "status": "verified",
        "montage": montage_name,
        "mapping_method": "prefix_based_scalp_regions",
        "all_channels_assigned_exactly_once": True,
        "regions": regions,
    }
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(payload, stream, allow_unicode=True, sort_keys=False)


def plot_electrode_layout(
    positions: dict[str, list[float]], regions: dict[str, list[str]], path: str | Path
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        "frontal": "#4472C4",
        "central": "#70AD47",
        "temporal": "#ED7D31",
        "parietal": "#A64D79",
        "occipital": "#5B9BD5",
    }
    figure, axis = plt.subplots(figsize=(10, 9))
    for region in REGION_ORDER:
        names = regions[region]
        xyz = np.array([positions[name] for name in names])
        axis.scatter(xyz[:, 0], xyz[:, 1], label=region, s=45, color=colors[region])
        for name, (x, y, _) in zip(names, xyz, strict=True):
            axis.text(x, y, name, fontsize=6, ha="center", va="bottom")
    axis.set_aspect("equal")
    axis.set_title("BBBD 64-channel layout (MNE biosemi64 coordinates; not applied to EEG)")
    axis.set_xlabel("x (m, MNE montage coordinates)")
    axis.set_ylabel("y (m, MNE montage coordinates)")
    axis.legend(loc="upper right")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=180, metadata={"Software": "bbbd_eeg"})
    plt.close(figure)
