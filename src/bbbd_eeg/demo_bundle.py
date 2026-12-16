"""Small, provenance-bound replay subset for the hosted (online) demo.

The full offline replay needs ~120 MB of verified outer-test prediction files that are
not part of the repository. The demo bundle is a deterministic, read-only subset of the
canonical replay table built by the replay core:

* Participant rule (not performance based): for each experiment, the first
  ``PARTICIPANTS_PER_EXPERIMENT`` participants in ascending outer-fold order, plus every
  participant referenced by the committed demo scenario manifest.
* Only the fields the replay UI needs are kept. Session-bearing canonical recording keys
  are replaced by the same opaque public recording IDs the UI already shows.
* ``demo_data/manifest.json`` binds the subset to the SHA-256 of every full source file,
  the verified offline replay run signature, the subset rule, and the table's own SHA-256.

Building requires the full, verified pipeline outputs; loading and verifying the bundle
does not. Nothing here fits a model or writes into ``outputs/`` or ``data/``.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from bbbd_eeg.evaluation_checkpoint import atomic_bytes, file_sha256
from bbbd_eeg.offline_replay import SOURCE_BINDINGS, STATE_PRESENTATION, _public_recording_id

PROTOCOL_VERSION = "offline_replay_demo_bundle_v1"
SCHEMA_VERSION = 1
PARTICIPANTS_PER_EXPERIMENT = 2
DEFAULT_BUNDLE_DIR = Path("demo_data")
TABLE_NAME = "replay_subset.csv"
MANIFEST_NAME = "manifest.json"
SUBSET_RULE_TR = (
    "Her deney için outer fold sırasına göre ilk {n} katılımcı ve demo senaryo "
    "manifestinin kullandığı katılımcılar. Seçim performansa, olasılığa veya etikete "
    "bakılmadan yapılır."
)
PUBLIC_RECORDING_RE = re.compile(r"^replay-recording-[0-9a-f]{16}$")
FORBIDDEN_TEXT = ("ses-0", "experiment-2|", "experiment-3|", ":\\", ":/")

# Exactly the canonical fields consumed by build_replay_recording / ReplayCatalog,
# with the dtypes the full canonical table uses.
COLUMN_DTYPES: dict[str, str] = {
    "experiment_id": "int64",
    "participant_id": "str",
    "outer_fold": "int64",
    "recording_id": "str",
    "window_id": "str",
    "start_sample": "int64",
    "start_seconds": "float64",
    "window_duration_seconds": "float64",
    "stride_seconds": "float64",
    "calibrated_lr_probability": "float64",
    "instantaneous_lr_prediction": "int64",
    "selected_temporal_config_id": "str",
    "temporal_alpha": "float64",
    "temporal_threshold": "float64",
    "temporal_consecutive": "int64",
    "temporal_policy": "str",
    "smoothed_probability": "float64",
    "temporal_state": "str",
    "temporal_alarm_active": "int64",
    "disagreement_suppressed": "int64",
    "lr_normalized_entropy": "float64",
    "lr_margin_uncertainty": "float64",
    "calibrated_svm_probability": "float64",
    "calibrated_rf_probability": "float64",
    "lr_vote": "int64",
    "svm_vote": "int64",
    "rf_vote": "int64",
    "vote_pattern": "int64",
    "model_disagreement": "bool",
    "true_label": "int64",
    "true_label_name": "str",
}
COLUMNS = list(COLUMN_DTYPES)
SORT_KEYS = ["outer_fold", "participant_id", "recording_id", "start_sample", "window_id"]
PROBABILITY_COLUMNS = (
    "calibrated_lr_probability", "calibrated_svm_probability", "calibrated_rf_probability",
    "smoothed_probability", "lr_normalized_entropy", "lr_margin_uncertainty",
)


class DemoBundleError(RuntimeError):
    """Raised when the demo bundle is missing, altered, or inconsistent."""


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(bundle_dir: str | Path) -> tuple[Path, Path]:
    root = Path(bundle_dir)
    return root / TABLE_NAME, root / MANIFEST_NAME


def scenario_participants(scenario_manifest_path: str | Path) -> list[str]:
    payload = yaml.safe_load(Path(scenario_manifest_path).read_text(encoding="utf-8"))
    return sorted({str(row["participant_id"]) for row in payload["scenarios"]})


def select_participants(table: pd.DataFrame, required: list[str]) -> list[str]:
    """First N participants per experiment by outer fold, plus required participants."""
    first_fold = (
        table.groupby(["experiment_id", "participant_id"], sort=True)["outer_fold"]
        .min().reset_index().sort_values(["experiment_id", "outer_fold", "participant_id"])
    )
    selected: set[str] = set(required)
    for _, group in first_fold.groupby("experiment_id", sort=True):
        selected.update(group["participant_id"].astype(str).head(PARTICIPANTS_PER_EXPERIMENT))
    missing = sorted(selected - set(table["participant_id"].astype(str)))
    if missing:
        raise DemoBundleError("Demo katılımcısı canonical tabloda yok: " + ", ".join(missing))
    return sorted(selected)


def build_subset_table(table: pd.DataFrame, participants: list[str]) -> pd.DataFrame:
    subset = table.loc[table["participant_id"].astype(str).isin(participants), COLUMNS].copy()
    subset["recording_id"] = subset["recording_id"].astype(str).map(_public_recording_id)
    subset = subset.sort_values(SORT_KEYS, kind="mergesort").reset_index(drop=True)
    return subset.astype(COLUMN_DTYPES)


def serialize_table(table: pd.DataFrame) -> bytes:
    stream = io.StringIO(newline="")
    table.to_csv(stream, index=False, lineterminator="\n")
    return stream.getvalue().encode("utf-8")


def read_table(payload: bytes) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(payload), dtype=COLUMN_DTYPES)
    if list(frame.columns) != COLUMNS:
        raise DemoBundleError("Demo tablo sütunları beklenen şemayla uyuşmuyor.")
    return frame


def _counts(table: pd.DataFrame) -> dict[str, Any]:
    return {
        "participant_count": int(table["participant_id"].nunique()),
        "recording_count": int(table["recording_id"].nunique()),
        "window_count": int(len(table)),
        "experiment_window_counts": {
            str(key): int(value)
            for key, value in table["experiment_id"].value_counts().sort_index().items()
        },
    }


def _validate_table(table: pd.DataFrame) -> None:
    if table["window_id"].duplicated().any():
        raise DemoBundleError("Demo tablosunda tekrar eden pencere var.")
    if not table["recording_id"].astype(str).map(lambda v: bool(PUBLIC_RECORDING_RE.match(v))).all():
        raise DemoBundleError("Demo tablosu yalnız opak public recording ID içermelidir.")
    numeric = table[list(PROBABILITY_COLUMNS)].to_numpy(float)
    if not np.isfinite(numeric).all() or (numeric < 0).any() or (numeric > 1).any():
        raise DemoBundleError("Demo tablosunda olasılık aralığı ihlali var.")
    unknown = sorted(set(table["temporal_state"].astype(str)) - set(STATE_PRESENTATION))
    if unknown:
        raise DemoBundleError("Demo tablosunda bilinmeyen temporal state: " + ", ".join(unknown))
    for _, group in table.groupby("recording_id", sort=False):
        if group["participant_id"].nunique() != 1 or group["outer_fold"].nunique() != 1:
            raise DemoBundleError("Demo recording kimliği tek katılımcıya ait değil.")
        if np.any(np.diff(group["start_sample"].to_numpy(int)) <= 0):
            raise DemoBundleError("Demo recording zaman sırası monoton değil.")


def build_bundle_payloads(
    table: pd.DataFrame,
    *,
    source_binding: Mapping[str, str],
    source_sha256: Mapping[str, str],
    scenario_manifest_path: str | Path,
) -> tuple[bytes, bytes]:
    """Return deterministic (table, manifest) bytes from the full canonical table."""
    participants = select_participants(table, scenario_participants(scenario_manifest_path))
    subset = build_subset_table(table, participants)
    _validate_table(subset)
    table_bytes = serialize_table(subset)
    base = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "purpose": "hosted_online_demo_subset_not_scientific_sample",
        "subset_rule": {
            "description_tr": SUBSET_RULE_TR.format(n=PARTICIPANTS_PER_EXPERIMENT),
            "participants_per_experiment": PARTICIPANTS_PER_EXPERIMENT,
            "ordering": ["experiment_id", "outer_fold", "participant_id"],
            "scenario_manifest_participants": scenario_participants(scenario_manifest_path),
            "performance_based_selection": False,
        },
        "participants": participants,
        "counts": _counts(subset),
        "columns": COLUMNS,
        "recording_id_policy": "opaque_public_recording_id_only",
        "source_binding": dict(sorted(source_binding.items())),
        "source_sha256": dict(sorted(source_sha256.items())),
        "table_file": TABLE_NAME,
        "table_sha256": hashlib.sha256(table_bytes).hexdigest(),
        "model_fit_count": 0,
    }
    manifest = dict(base)
    manifest["manifest_config_sha256"] = _canonical_hash(base)
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    return table_bytes, manifest_bytes


def _full_sources(config_path: str | Path) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    from bbbd_eeg.config import load_config
    from bbbd_eeg.replay_demo import build_source_binding
    from bbbd_eeg.replay_ui import load_verified_catalog

    config = load_config(config_path)
    catalog = load_verified_catalog(config_path)
    binding = build_source_binding(config, catalog)
    snapshots = catalog.source_manifest["source_snapshots"]
    source_sha = {name: str(snapshots[name]["sha256"]) for name in sorted(SOURCE_BINDINGS)}
    return catalog._table, binding, source_sha  # noqa: SLF001 - read-only canonical table


def build_demo_bundle(
    config_path: str | Path = "configs/default.yaml",
    *,
    bundle_dir: str | Path = DEFAULT_BUNDLE_DIR,
    scenario_manifest_path: str | Path = "configs/replay_demo_scenarios.yaml",
) -> dict[str, Any]:
    """Build once atomically; an identical existing bundle is verified, never rewritten."""
    table, binding, source_sha = _full_sources(config_path)
    table_bytes, manifest_bytes = build_bundle_payloads(
        table, source_binding=binding, source_sha256=source_sha,
        scenario_manifest_path=scenario_manifest_path,
    )
    table_path, manifest_path = _paths(bundle_dir)
    if table_path.exists() or manifest_path.exists():
        if (table_path.exists() and manifest_path.exists()
                and table_path.read_bytes() == table_bytes
                and manifest_path.read_bytes() == manifest_bytes):
            return {"status": "VERIFIED_EXISTS", "write_count": 0, **verify_demo_bundle(bundle_dir)}
        raise DemoBundleError(
            "Mevcut demo paketi yeniden üretilen içerikle uyuşmuyor; üzerine yazılmadı."
        )
    atomic_bytes(table_path, table_bytes)
    atomic_bytes(manifest_path, manifest_bytes)  # manifest last: completion marker role
    return {"status": "DEMO_BUNDLE_BUILT", "write_count": 2, **verify_demo_bundle(bundle_dir)}


def verify_demo_bundle_against_sources(
    config_path: str | Path = "configs/default.yaml",
    *,
    bundle_dir: str | Path = DEFAULT_BUNDLE_DIR,
    scenario_manifest_path: str | Path = "configs/replay_demo_scenarios.yaml",
) -> dict[str, Any]:
    """Regenerate from the full verified sources and require byte equality."""
    table, binding, source_sha = _full_sources(config_path)
    table_bytes, manifest_bytes = build_bundle_payloads(
        table, source_binding=binding, source_sha256=source_sha,
        scenario_manifest_path=scenario_manifest_path,
    )
    table_path, manifest_path = _paths(bundle_dir)
    if table_path.read_bytes() != table_bytes or manifest_path.read_bytes() != manifest_bytes:
        raise DemoBundleError("Demo paketi tam kaynaklardan aynı baytlarla yeniden üretilemiyor.")
    return {"status": "DEMO_BUNDLE_REPRODUCED", **verify_demo_bundle(bundle_dir)}


def load_bundle_manifest(bundle_dir: str | Path = DEFAULT_BUNDLE_DIR) -> dict[str, Any]:
    _, manifest_path = _paths(bundle_dir)
    if not manifest_path.is_file():
        raise DemoBundleError("Demo paketi manifesti bulunamadı.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = {key: value for key, value in manifest.items() if key != "manifest_config_sha256"}
    if manifest.get("manifest_config_sha256") != _canonical_hash(base):
        raise DemoBundleError("Demo paketi manifest hash'i uyuşmuyor.")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise DemoBundleError("Demo paketi sürümü uyuşmuyor.")
    if manifest.get("columns") != COLUMNS:
        raise DemoBundleError("Demo paketi sütun şeması uyuşmuyor.")
    return manifest


def load_demo_table(bundle_dir: str | Path = DEFAULT_BUNDLE_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = load_bundle_manifest(bundle_dir)
    table_path, _ = _paths(bundle_dir)
    if not table_path.is_file():
        raise DemoBundleError("Demo paketi tablosu bulunamadı.")
    payload = table_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["table_sha256"]:
        raise DemoBundleError("Demo paketi tablo SHA-256 değeri uyuşmuyor.")
    lowered = payload.decode("utf-8")
    if any(token in lowered for token in FORBIDDEN_TEXT):
        raise DemoBundleError("Demo paketi özel kayıt kimliği veya yol içeriyor.")
    table = read_table(payload)
    _validate_table(table)
    if _counts(table) != manifest["counts"]:
        raise DemoBundleError("Demo paketi sayımları manifestle uyuşmuyor.")
    if sorted(table["participant_id"].astype(str).unique()) != manifest["participants"]:
        raise DemoBundleError("Demo paketi katılımcı listesi uyuşmuyor.")
    return table, manifest


def verify_demo_bundle(bundle_dir: str | Path = DEFAULT_BUNDLE_DIR) -> dict[str, Any]:
    """Verify the committed bundle without needing any full pipeline output."""
    table_path, manifest_path = _paths(bundle_dir)
    _, manifest = load_demo_table(bundle_dir)
    return {
        "bundle_status": "DEMO_BUNDLE_VERIFIED",
        "table_sha256": file_sha256(table_path),
        "manifest_sha256": file_sha256(manifest_path),
        "table_size_bytes": int(table_path.stat().st_size),
        "participants": list(manifest["participants"]),
        **deepcopy(manifest["counts"]),
    }


def demo_source_binding(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Scientific identities recorded at build time, checked against frozen constants."""
    from bbbd_eeg.replay_demo import (
        EXPECTED_COMPLETION_SHA256,
        EXPECTED_REPLAY_CONFIG_SHA256,
        EXPECTED_REPLAY_RUN_SIGNATURE,
        EXPECTED_TEMPORAL_SHA256,
        EXPECTED_UNCERTAINTY_SHA256,
    )

    expected = {
        "offline_replay_config_sha256": EXPECTED_REPLAY_CONFIG_SHA256,
        "offline_replay_run_signature": EXPECTED_REPLAY_RUN_SIGNATURE,
        "completion_marker_sha256": EXPECTED_COMPLETION_SHA256,
        "full_temporal_predictions_sha256": EXPECTED_TEMPORAL_SHA256,
        "uncertainty_predictions_sha256": EXPECTED_UNCERTAINTY_SHA256,
    }
    binding = dict(manifest["source_binding"])
    if binding != expected:
        raise DemoBundleError("Demo paketi doğrulanmış replay kaynaklarına bağlı değil.")
    return binding
