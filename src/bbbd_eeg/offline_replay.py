"""Read-only deterministic replay of verified outer-test attention outputs."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from bbbd_eeg.evaluation_checkpoint import (
    CorruptCheckpointError,
    SignatureMismatchError,
    atomic_bytes,
    atomic_json,
    csv_row_count,
    file_sha256,
)
from bbbd_eeg.full_calibration import verify_full_calibration_complete
from bbbd_eeg.full_temporal import verify_full_temporal_complete
from bbbd_eeg.temporal_bootstrap import verify_temporal_bootstrap_complete
from bbbd_eeg.uncertainty_audit import verify_complete as verify_uncertainty_complete


PROTOCOL = "offline_attention_replay_pilot_v1"
SCHEMA_VERSION = 1
EXPECTED_WINDOWS = 81_152
EXPECTED_RECORDINGS = 588
EXPECTED_PARTICIPANTS = 58
EXPECTED_EXPERIMENT_ROWS = {2: 33_946, 3: 47_206}
EXPECTED_CLASS_ROWS = {"attentive": 40_576, "distracted_dual_task": 40_576}
MODEL_ORDER = ("logistic_regression", "linear_svm", "random_forest")

PRESENTATION_TEXT = {
    "ATTENTIVE": "Dikkat göstergeleri dengeli.",
    "POSSIBLE_DISTRACTION": "Olası dikkat azalması gözleniyor.",
    "SUSTAINED_DISTRACTION": "Dikkat göstergelerinde süreklilik gösteren bir azalma olabilir.",
}
DISAGREEMENT_TEXT = "Modeller aynı tahminde birleşmiyor."
LEARNING_GUIDANCE = (
    "Kısa bir ara vermeyi veya son bölümü yeniden gözden geçirmeyi düşünebilirsin."
)
STATE_PRESENTATION = {
    "NORMAL": "ATTENTIVE",
    "WATCH": "POSSIBLE_DISTRACTION",
    "RECOVERY": "POSSIBLE_DISTRACTION",
    "SUSTAINED_DISTRACTION": "SUSTAINED_DISTRACTION",
}

SOURCE_BINDINGS = {
    "full_calibration_predictions": ("full_calibration_predictions", "full_calibration_predictions_sha256"),
    "full_calibration_complete": ("full_calibration_complete", "full_calibration_complete_sha256"),
    "uncertainty_predictions": ("uncertainty_predictions", "uncertainty_predictions_sha256"),
    "uncertainty_complete": ("uncertainty_complete", "uncertainty_complete_sha256"),
    "temporal_predictions": ("temporal_predictions", "temporal_predictions_sha256"),
    "temporal_selected_configs": ("temporal_selected_configs", "temporal_selected_configs_sha256"),
    "full_temporal_summary": ("full_temporal_summary", "full_temporal_summary_sha256"),
    "full_temporal_complete": ("full_temporal_complete", "full_temporal_complete_sha256"),
    "temporal_bootstrap_complete": ("temporal_bootstrap_complete", "temporal_bootstrap_complete_sha256"),
}


def _canonical_hash(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def offline_replay_config_sha256(settings: dict[str, Any]) -> str:
    return _canonical_hash(settings)


_PUBLIC_ID_RE = re.compile(r"^replay-recording-[0-9a-f]{16}$")


def _public_recording_id(recording_id: str) -> str:
    """Return a stable opaque ID without exposing session-derived condition metadata.

    An ID that is already public (as stored in the hosted demo bundle) is returned
    unchanged, so the same recording keeps the same public ID in both data modes.
    """
    if _PUBLIC_ID_RE.match(recording_id):
        return recording_id
    digest = hashlib.sha256(recording_id.encode("utf-8")).hexdigest()[:16]
    return f"replay-recording-{digest}"


def _snapshot(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Offline replay kaynağı bulunamadı: {source}")
    stat = source.stat()
    return {
        "relative_path": source.as_posix(),
        "sha256": file_sha256(source),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def build_source_manifest(config: dict[str, Any]) -> dict[str, Any]:
    """Verify the authoritative marker chain and snapshot every replay source."""
    settings = config["offline_replay"]
    snapshots = {
        name: _snapshot(settings[path_key])
        for name, (path_key, _) in SOURCE_BINDINGS.items()
    }
    mismatched = [
        name for name, (_, hash_key) in SOURCE_BINDINGS.items()
        if snapshots[name]["sha256"] != settings[hash_key]
    ]
    if mismatched:
        raise CorruptCheckpointError(
            "CORRUPT_CHECKPOINT: offline replay source hash: " + ", ".join(mismatched)
        )

    calibration = verify_full_calibration_complete(config)
    uncertainty = verify_uncertainty_complete(config)
    temporal = verify_full_temporal_complete(config)
    bootstrap = verify_temporal_bootstrap_complete(config)
    if any(marker is None for marker in (calibration, uncertainty, temporal, bootstrap)):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: offline replay marker zinciri eksik")
    if calibration["full_calibration_run_signature"] != settings["full_calibration_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full calibration")
    if uncertainty["run_signature"] != settings["uncertainty_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: uncertainty audit")
    if temporal["full_temporal_run_signature"] != settings["full_temporal_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: full temporal")
    if temporal["temporal_config_sha256"] != settings["temporal_config_sha256"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal config")
    if bootstrap["run_signature"] != settings["temporal_bootstrap_run_signature"]:
        raise SignatureMismatchError("SIGNATURE_MISMATCH: temporal bootstrap")
    pilot_equality = temporal.get("pilot_semantic_equality", {})
    if not pilot_equality or not all(
        all(bool(value) for value in comparison.values())
        for comparison in pilot_equality.values()
    ):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: fold 0/30 pilot eşitliği")
    return {
        "source_snapshots": snapshots,
        "full_calibration_run_signature": settings["full_calibration_run_signature"],
        "uncertainty_run_signature": settings["uncertainty_run_signature"],
        "full_temporal_run_signature": settings["full_temporal_run_signature"],
        "temporal_config_sha256": settings["temporal_config_sha256"],
        "temporal_bootstrap_run_signature": settings["temporal_bootstrap_run_signature"],
        "fold_0_30_pilot_semantic_equality": pilot_equality,
    }


def offline_replay_run_signature(settings: dict[str, Any], manifest: dict[str, Any]) -> str:
    return _canonical_hash({
        "protocol_version": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "config_sha256": offline_replay_config_sha256(settings),
        "source_sha256": {
            name: row["sha256"] for name, row in manifest["source_snapshots"].items()
        },
        "source_signatures": {
            key: manifest[key] for key in (
                "full_calibration_run_signature", "uncertainty_run_signature",
                "full_temporal_run_signature", "temporal_config_sha256",
                "temporal_bootstrap_run_signature",
            )
        },
        "canonical_contract": {
            "window_count": EXPECTED_WINDOWS,
            "recording_count": EXPECTED_RECORDINGS,
            "participant_count": EXPECTED_PARTICIPANTS,
            "primary_model": settings["primary_model"],
            "threshold": settings["classification_threshold"],
            "window_seconds": settings["window_seconds"],
            "stride_seconds": settings["stride_seconds"],
        },
    })


def guidance_for_state(temporal_state: str, *, model_disagreement: bool) -> dict[str, Any]:
    """Map an existing temporal state to fixed, non-diagnostic presentation text."""
    if temporal_state not in STATE_PRESENTATION:
        raise ValueError(f"Bilinmeyen temporal state: {temporal_state}")
    presentation_state = STATE_PRESENTATION[temporal_state]
    return {
        "presentation_state": presentation_state,
        "status_message": PRESENTATION_TEXT[presentation_state],
        "disagreement_message": DISAGREEMENT_TEXT if model_disagreement else None,
        "learning_guidance": (
            LEARNING_GUIDANCE if presentation_state == "SUSTAINED_DISTRACTION" else None
        ),
    }


@dataclass(frozen=True)
class ReplayEvent:
    data: dict[str, Any]

    def as_dict(self, *, analysis_mode: bool = False) -> dict[str, Any]:
        result = dict(self.data)
        if not analysis_mode:
            result.pop("true_label", None)
            result.pop("true_label_name", None)
            result["recording_id"] = _public_recording_id(str(result["recording_id"]))
        return result


@dataclass(frozen=True)
class ReplayRecording:
    participant_id: str
    outer_fold: int
    recording_id: str
    events: tuple[ReplayEvent, ...]

    def __post_init__(self) -> None:
        if not self.events:
            raise ValueError("Replay recording boş olamaz.")


@dataclass(frozen=True)
class ReplaySnapshot:
    cursor_index: int
    event_count: int
    completed: bool
    event: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "cursor_index": self.cursor_index,
            "event_count": self.event_count,
            "completed": self.completed,
            "event": dict(self.event),
        }


class ReplayCursor:
    """Pure cursor over one immutable recording; it never sleeps or reads EEG."""

    def __init__(self, recording: ReplayRecording, *, analysis_mode: bool = False) -> None:
        self.recording = recording
        self.analysis_mode = bool(analysis_mode)
        self._index = 0

    @property
    def index(self) -> int:
        return self._index

    @property
    def completed(self) -> bool:
        return self._index == len(self.recording.events) - 1

    def snapshot(self) -> ReplaySnapshot:
        return ReplaySnapshot(
            cursor_index=self._index,
            event_count=len(self.recording.events),
            completed=self.completed,
            event=self.recording.events[self._index].as_dict(
                analysis_mode=self.analysis_mode
            ),
        )

    def next(self) -> ReplaySnapshot:
        if not self.completed:
            self._index += 1
        return self.snapshot()

    def previous(self) -> ReplaySnapshot:
        if self._index > 0:
            self._index -= 1
        return self.snapshot()

    def reset(self) -> ReplaySnapshot:
        self._index = 0
        return self.snapshot()

    def seek_window(self, window_id: str) -> ReplaySnapshot:
        for index, event in enumerate(self.recording.events):
            if event.data["window_id"] == window_id:
                self._index = index
                return self.snapshot()
        raise ValueError(f"Window recording içinde bulunamadı: {window_id}")

    def seek_time(self, start_seconds: float) -> ReplaySnapshot:
        value = float(start_seconds)
        starts = [float(event.data["start_seconds"]) for event in self.recording.events]
        if value < starts[0] or value > starts[-1]:
            raise ValueError("Seek zamanı recording sınırları dışında.")
        self._index = next(index for index, start in enumerate(starts) if start >= value)
        return self.snapshot()


def _require_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{source} sütunları eksik: {', '.join(missing)}")


def _assert_same_index(left: pd.Index, right: pd.Index, source: str) -> None:
    missing = left.difference(right)
    extra = right.difference(left)
    if len(missing) or len(extra):
        raise ValueError(
            f"{source} window kapsamı uyuşmuyor: missing={len(missing)}, extra={len(extra)}"
        )


def _assert_exact(left: pd.Series, right: pd.Series, field: str) -> None:
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        equal = np.array_equal(left.to_numpy(), right.to_numpy(), equal_nan=True)
    else:
        equal = left.astype(str).to_numpy().tolist() == right.astype(str).to_numpy().tolist()
    if not equal:
        raise ValueError(f"Replay source alanı exact uyuşmuyor: {field}")


def align_replay_sources(
    temporal: pd.DataFrame,
    uncertainty: pd.DataFrame,
    calibration: pd.DataFrame,
    selected: pd.DataFrame,
    *,
    enforce_full_scope: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perform key-based exact joins; row order is never used for alignment."""
    temporal_required = {
        "outer_fold", "participant_key", "experiment", "subject_id", "recording_key",
        "window_id", "session", "condition", "task", "window_index", "start_sample",
        "stop_sample", "start_seconds", "stop_seconds", "y_true", "p_lr", "p_svm",
        "p_rf", "smoothed_probability", "attention_state", "vote_disagreement",
        "disagreement_suppressed", "alert_active", "sequence_discontinuity",
    }
    uncertainty_required = {
        "outer_fold", "participant_key", "experiment", "recording_key", "window_id",
        "y_true", "p_lr", "p_svm", "p_rf", "lr_prediction", "lr_normalized_entropy",
        "lr_margin_uncertainty", "lr_vote", "svm_vote", "rf_vote", "vote_pattern",
        "vote_disagreement", "start_sample", "start_seconds",
    }
    calibration_required = {
        "outer_fold", "participant_key", "experiment", "recording_key", "window_id",
        "y_true", "model_name", "calibrated_probability",
    }
    selected_required = {
        "outer_fold", "test_participant_key", "temporal_candidate_id", "alpha",
        "distraction_threshold", "required_consecutive", "uncertainty_policy",
    }
    _require_columns(temporal, temporal_required, "full temporal")
    _require_columns(uncertainty, uncertainty_required, "uncertainty")
    _require_columns(calibration, calibration_required, "full calibration")
    _require_columns(selected, selected_required, "selected temporal config")
    if temporal.duplicated("window_id").any() or uncertainty.duplicated("window_id").any():
        raise ValueError("Duplicate replay window_id bulundu.")
    if calibration.duplicated(["window_id", "model_name"]).any():
        raise ValueError("Duplicate calibration window/model bulundu.")
    if selected.duplicated("outer_fold").any():
        raise ValueError("Duplicate selected temporal outer fold bulundu.")

    t = temporal.set_index("window_id").sort_index()
    u = uncertainty.set_index("window_id").sort_index()
    _assert_same_index(t.index, u.index, "uncertainty")
    for field in (
        "outer_fold", "participant_key", "experiment", "recording_key", "y_true",
        "start_sample", "start_seconds", "p_lr", "p_svm", "p_rf", "vote_disagreement",
    ):
        _assert_exact(t[field], u[field], f"uncertainty/{field}")

    if set(calibration["model_name"]) != set(MODEL_ORDER):
        raise ValueError("Full calibration üç canonical modeli içermelidir.")
    model_counts = calibration.groupby("window_id")["model_name"].nunique()
    if not model_counts.eq(3).all():
        raise ValueError("Her window için üç calibration modeli zorunludur.")
    for field in ("outer_fold", "participant_key", "experiment", "recording_key", "y_true"):
        if calibration.groupby("window_id")[field].nunique(dropna=False).max() != 1:
            raise ValueError(f"Calibration window metadata uyuşmazlığı: {field}")
    calibration_metadata = calibration.groupby("window_id", sort=True)[
        ["outer_fold", "participant_key", "experiment", "recording_key", "y_true"]
    ].first().reindex(t.index)
    for field in ("outer_fold", "participant_key", "experiment", "recording_key", "y_true"):
        _assert_exact(t[field], calibration_metadata[field], f"calibration/{field}")
    pivot = calibration.pivot(
        index="window_id", columns="model_name", values="calibrated_probability"
    ).sort_index()
    _assert_same_index(t.index, pivot.index, "full calibration")
    for model, field in zip(MODEL_ORDER, ("p_lr", "p_svm", "p_rf"), strict=True):
        _assert_exact(t[field], pivot[model], f"calibration/{model}")

    result = t.reset_index()
    aligned_u = u.reindex(t.index)
    for field in (
        "lr_normalized_entropy", "lr_margin_uncertainty", "lr_vote", "svm_vote",
        "rf_vote", "vote_pattern",
    ):
        result[field] = aligned_u[field].to_numpy()
    result["model_disagreement"] = aligned_u["vote_disagreement"].astype(bool).to_numpy()
    result["instantaneous_lr_prediction"] = (
        result["p_lr"].to_numpy(float) >= 0.5
    ).astype(int)
    if not np.array_equal(
        result["instantaneous_lr_prediction"].to_numpy(int),
        aligned_u["lr_prediction"].to_numpy(int),
    ):
        raise ValueError("Instantaneous LR prediction threshold uyuşmazlığı.")

    config_columns = [
        "outer_fold", "test_participant_key", "temporal_candidate_id", "alpha",
        "distraction_threshold", "required_consecutive", "uncertainty_policy",
    ]
    result = result.merge(
        selected[config_columns], on="outer_fold", how="left", validate="many_to_one"
    )
    if result["temporal_candidate_id"].isna().any():
        raise ValueError("Replay satırı selected temporal config ile eşleşmedi.")
    if not result["participant_key"].equals(result["test_participant_key"]):
        raise ValueError("Participant/fold selected config uyuşmazlığı.")

    result = result.rename(columns={
        "experiment": "experiment_id", "participant_key": "participant_id",
        "recording_key": "recording_id", "p_lr": "calibrated_lr_probability",
        "p_svm": "calibrated_svm_probability", "p_rf": "calibrated_rf_probability",
        "temporal_candidate_id": "selected_temporal_config_id",
        "alpha": "temporal_alpha", "distraction_threshold": "temporal_threshold",
        "required_consecutive": "temporal_consecutive",
        "uncertainty_policy": "temporal_policy", "attention_state": "temporal_state",
        "alert_active": "temporal_alarm_active", "y_true": "true_label",
        "condition": "true_label_name",
    })
    result["window_duration_seconds"] = (
        result["stop_seconds"].to_numpy(float) - result["start_seconds"].to_numpy(float)
    )
    result["stride_seconds"] = 2.0
    result = result.sort_values(
        ["participant_id", "outer_fold", "recording_id", "start_sample", "window_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    numeric = [
        "calibrated_lr_probability", "calibrated_svm_probability",
        "calibrated_rf_probability", "smoothed_probability", "lr_normalized_entropy",
        "lr_margin_uncertainty", "start_sample", "start_seconds",
        "window_duration_seconds", "stride_seconds",
    ]
    if not np.isfinite(result[numeric].to_numpy(float)).all():
        raise ValueError("Replay tablosunda NaN/Inf bulundu.")
    probabilities = [
        "calibrated_lr_probability", "calibrated_svm_probability",
        "calibrated_rf_probability", "smoothed_probability", "lr_normalized_entropy",
        "lr_margin_uncertainty",
    ]
    if not all(result[column].between(0.0, 1.0).all() for column in probabilities):
        raise ValueError("Replay olasılık/belirsizlik aralığı ihlali.")
    if not np.allclose(result["window_duration_seconds"], 4.0, rtol=0.0, atol=1e-12):
        raise ValueError("Replay window süresi 4 saniye değil.")
    if not np.allclose(
        result["start_sample"].to_numpy(float) / 128.0,
        result["start_seconds"].to_numpy(float), rtol=0.0, atol=1e-12,
    ):
        raise ValueError("Replay sample/time hizalaması uyuşmuyor.")
    unknown_states = sorted(set(result["temporal_state"]) - set(STATE_PRESENTATION))
    if unknown_states:
        raise ValueError("Bilinmeyen temporal state: " + ", ".join(unknown_states))

    reset_count = 0
    for _, group in result.groupby("recording_id", sort=False):
        samples = group["start_sample"].to_numpy(int)
        if len(samples) > 1 and np.any(np.diff(samples) <= 0):
            raise ValueError("Recording zaman sırası monoton değil.")
        discontinuity = group["sequence_discontinuity"].astype(bool).to_numpy()
        if not discontinuity[0]:
            raise ValueError("Recording ilk penceresi sequence reset içermiyor.")
        gaps = np.r_[False, np.diff(samples) != 256]
        if np.any(gaps & ~discontinuity):
            raise ValueError("Canonical stride dışı açıklanmayan sequence gap bulundu.")
        reset_count += int(gaps.sum())

    if enforce_full_scope:
        if len(result) != EXPECTED_WINDOWS or result["window_id"].nunique() != EXPECTED_WINDOWS:
            raise ValueError("Replay canonical pencere kapsamı 81.152 değil.")
        if result["participant_id"].nunique() != EXPECTED_PARTICIPANTS:
            raise ValueError("Replay participant kapsamı 58 değil.")
        if result["recording_id"].nunique() != EXPECTED_RECORDINGS:
            raise ValueError("Replay recording kapsamı 588 değil.")
        if result["experiment_id"].value_counts().to_dict() != EXPECTED_EXPERIMENT_ROWS:
            raise ValueError("Replay deney satır dağılımı uyuşmuyor.")
        if result["true_label_name"].value_counts().to_dict() != EXPECTED_CLASS_ROWS:
            raise ValueError("Replay sınıf satır dağılımı uyuşmuyor.")
    validation = {
        "window_count": int(len(result)),
        "unique_window_count": int(result["window_id"].nunique()),
        "participant_count": int(result["participant_id"].nunique()),
        "recording_count": int(result["recording_id"].nunique()),
        "experiment_row_counts": {
            str(key): int(value) for key, value in result["experiment_id"].value_counts().sort_index().items()
        },
        "class_row_counts": {
            str(key): int(value) for key, value in result["true_label_name"].value_counts().sort_index().items()
        },
        "duplicate_window_count": int(result.duplicated("window_id").sum()),
        "missing_or_extra_window_count": 0,
        "nan_inf_count": 0,
        "probability_range_violation_count": 0,
        "sequence_violation_count": 0,
        "noncanonical_gap_reset_count": int(reset_count),
        "join_cardinality": "window_one_to_one_config_many_to_one",
        "full_calibration_probability_exact": True,
        "uncertainty_probability_metadata_exact": True,
    }
    return result, validation


def build_canonical_replay_table(
    config: dict[str, Any], manifest: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    settings = config["offline_replay"]
    source_manifest = manifest or build_source_manifest(config)
    temporal = pd.read_csv(settings["temporal_predictions"])
    uncertainty = pd.read_csv(settings["uncertainty_predictions"])
    calibration = pd.read_csv(settings["full_calibration_predictions"])
    selected = pd.read_csv(settings["temporal_selected_configs"])
    table, validation = align_replay_sources(
        temporal, uncertainty, calibration, selected, enforce_full_scope=True
    )
    return table, validation, source_manifest


def list_participants(table: pd.DataFrame) -> list[str]:
    return sorted(table["participant_id"].astype(str).unique().tolist())


def list_recordings(table: pd.DataFrame, participant_id: str) -> list[str]:
    rows = table.loc[table["participant_id"] == participant_id]
    if rows.empty:
        raise ValueError(f"Participant bulunamadı: {participant_id}")
    return sorted(rows["recording_id"].astype(str).unique().tolist())


def build_replay_recording(table: pd.DataFrame, recording_id: str) -> ReplayRecording:
    rows = table.loc[table["recording_id"] == recording_id].sort_values(
        ["start_sample", "window_id"], kind="mergesort"
    )
    if rows.empty:
        raise ValueError(f"Recording bulunamadı veya boş: {recording_id}")
    if rows["participant_id"].nunique() != 1 or rows["outer_fold"].nunique() != 1:
        raise ValueError("Recording participant/fold kimliği benzersiz değil.")
    events: list[ReplayEvent] = []
    for row in rows.to_dict("records"):
        guidance = guidance_for_state(
            str(row["temporal_state"]), model_disagreement=bool(row["model_disagreement"])
        )
        event = {
            "experiment_id": int(row["experiment_id"]),
            "participant_id": str(row["participant_id"]),
            "outer_fold": int(row["outer_fold"]),
            "recording_id": str(row["recording_id"]),
            "window_id": str(row["window_id"]),
            "start_sample": int(row["start_sample"]),
            "start_seconds": float(row["start_seconds"]),
            "window_duration_seconds": float(row["window_duration_seconds"]),
            "stride_seconds": float(row["stride_seconds"]),
            "calibrated_lr_probability": float(row["calibrated_lr_probability"]),
            "instantaneous_lr_prediction": int(row["instantaneous_lr_prediction"]),
            "selected_temporal_config_id": str(row["selected_temporal_config_id"]),
            "temporal_alpha": float(row["temporal_alpha"]),
            "temporal_threshold": float(row["temporal_threshold"]),
            "temporal_consecutive": int(row["temporal_consecutive"]),
            "temporal_policy": str(row["temporal_policy"]),
            "smoothed_probability": float(row["smoothed_probability"]),
            "temporal_state": str(row["temporal_state"]),
            "temporal_alarm_active": bool(row["temporal_alarm_active"]),
            "disagreement_suppressed": bool(row["disagreement_suppressed"]),
            "lr_normalized_entropy": float(row["lr_normalized_entropy"]),
            "lr_margin_uncertainty": float(row["lr_margin_uncertainty"]),
            "calibrated_svm_probability": float(row["calibrated_svm_probability"]),
            "calibrated_rf_probability": float(row["calibrated_rf_probability"]),
            "lr_vote": int(row["lr_vote"]), "svm_vote": int(row["svm_vote"]),
            "rf_vote": int(row["rf_vote"]), "vote_pattern": str(row["vote_pattern"]),
            "model_disagreement": bool(row["model_disagreement"]),
            "true_label": int(row["true_label"]),
            "true_label_name": str(row["true_label_name"]),
            **guidance,
        }
        events.append(ReplayEvent(event))
    return ReplayRecording(
        participant_id=str(rows.iloc[0]["participant_id"]),
        outer_fold=int(rows.iloc[0]["outer_fold"]),
        recording_id=recording_id,
        events=tuple(events),
    )


def _paths(settings: dict[str, Any]) -> dict[str, Path]:
    return {
        "manifest": Path(settings["output_manifest"]),
        "recordings": Path(settings["output_recordings"]),
        "summary": Path(settings["output_summary"]),
        "complete": Path(settings["completion_marker"]),
    }


def _csv_bytes(rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n", extrasaction="raise")
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def cleanup_markerless_outputs(settings: dict[str, Any]) -> list[str]:
    paths = _paths(settings)
    if paths["complete"].exists():
        return []
    removed: list[str] = []
    for name, path in paths.items():
        if name == "complete":
            continue
        for candidate in (path, Path(str(path) + ".partial"), Path(str(path) + ".finalizing")):
            if candidate.is_file():
                candidate.unlink(); removed.append(candidate.as_posix())
    return removed


def verify_offline_replay_complete(
    config: dict[str, Any], manifest: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    settings = config["offline_replay"]
    paths = _paths(settings)
    if not paths["complete"].is_file():
        return None
    source_manifest = manifest or build_source_manifest(config)
    marker = json.loads(paths["complete"].read_text(encoding="utf-8"))
    if marker.get("completion_status") != "COMPLETE":
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: offline replay completion status")
    if marker.get("run_signature") != offline_replay_run_signature(settings, source_manifest):
        raise SignatureMismatchError("SIGNATURE_MISMATCH: offline replay completion")
    if marker.get("source_manifest") != source_manifest:
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: offline replay stale source manifest")
    for name, path in paths.items():
        if name == "complete":
            continue
        if not path.is_file() or marker.get("file_sha256", {}).get(name) != file_sha256(path):
            raise CorruptCheckpointError(f"CORRUPT_CHECKPOINT: offline replay output {name}")
    if csv_row_count(paths["recordings"]) != marker.get("pilot_recording_count"):
        raise CorruptCheckpointError("CORRUPT_CHECKPOINT: offline replay recording count")
    return marker


def validate_offline_replay_plan(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["offline_replay"]
    table, validation, manifest = build_canonical_replay_table(config)
    pilot = table.loc[table["outer_fold"].isin(settings["pilot_outer_folds"])]
    return {
        "status": "PLAN_VALID",
        "canonical_validation": validation,
        "pilot_outer_folds": settings["pilot_outer_folds"],
        "pilot_participants": list_participants(pilot),
        "pilot_recording_count": int(pilot["recording_id"].nunique()),
        "pilot_event_count": int(len(pilot)),
        "config_sha256": offline_replay_config_sha256(settings),
        "run_signature": offline_replay_run_signature(settings, manifest),
        "base_model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "raw_eeg_read_count": 0, "feature_extraction_count": 0,
        "output_write_count": 0,
    }


def run_offline_replay_pilot(config: dict[str, Any], *, confirmed: bool) -> dict[str, Any]:
    if not confirmed:
        raise ValueError("Offline replay pilot için açık --confirm-pilot onayı gerekli.")
    settings = config["offline_replay"]
    source_manifest = build_source_manifest(config)
    existing = verify_offline_replay_complete(config, source_manifest)
    if existing is not None:
        return {
            "status": "VERIFIED_COMPLETE", "recomputation_count": 0,
            "base_model_fit_count": 0, "calibrator_fit_count": 0,
            "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
            "output_hash_mtime_change_count": 0, "source_hash_mtime_change_count": 0,
            "config_sha256": existing["config_sha256"],
            "run_signature": existing["run_signature"],
        }
    removed = cleanup_markerless_outputs(settings)
    source_before = source_manifest["source_snapshots"]
    table, validation, _ = build_canonical_replay_table(config, source_manifest)
    pilot = table.loc[table["outer_fold"].isin(settings["pilot_outer_folds"])].copy()
    participants = list_participants(pilot)
    expected_participants = ["exp2_sub-01", "exp3_sub-01"]
    if participants != expected_participants:
        raise ValueError(f"Offline replay pilot participant kapsamı uyuşmuyor: {participants}")

    recording_rows: list[dict[str, Any]] = []
    public_label_leak_count = 0
    analysis_label_mismatch_count = 0
    snapshot_check_count = 0
    state_counts: dict[str, int] = {}
    disagreement_count = 0
    guidance_count = 0
    for recording_id in sorted(pilot["recording_id"].unique()):
        recording = build_replay_recording(pilot, str(recording_id))
        indices = sorted({0, len(recording.events) // 2, len(recording.events) - 1})
        public_cursor = ReplayCursor(recording, analysis_mode=False)
        analysis_cursor = ReplayCursor(recording, analysis_mode=True)
        for index in indices:
            window_id = recording.events[index].data["window_id"]
            public = public_cursor.seek_window(window_id).as_dict()["event"]
            analysis = analysis_cursor.seek_window(window_id).as_dict()["event"]
            public_label_leak_count += int("true_label" in public or "true_label_name" in public)
            analysis_label_mismatch_count += int(
                analysis.get("true_label") != recording.events[index].data["true_label"]
                or analysis.get("true_label_name") != recording.events[index].data["true_label_name"]
            )
            snapshot_check_count += 1
        for event in recording.events:
            state = str(event.data["temporal_state"])
            state_counts[state] = state_counts.get(state, 0) + 1
            disagreement_count += int(event.data["model_disagreement"])
            guidance_count += int(event.data["learning_guidance"] is not None)
        recording_rows.append({
            "outer_fold": recording.outer_fold,
            "participant_id": recording.participant_id,
            "recording_id": recording.recording_id,
            "event_count": len(recording.events),
            "first_window_id": recording.events[0].data["window_id"],
            "last_window_id": recording.events[-1].data["window_id"],
            "first_start_seconds": recording.events[0].data["start_seconds"],
            "last_start_seconds": recording.events[-1].data["start_seconds"],
            "selected_temporal_config_id": recording.events[0].data["selected_temporal_config_id"],
        })
    if public_label_leak_count or analysis_label_mismatch_count:
        raise RuntimeError("Offline replay label concealment/analysis doğrulaması başarısız.")

    paths = _paths(settings)
    manifest_output = {
        "protocol_version": PROTOCOL, "schema_version": SCHEMA_VERSION,
        "config_sha256": offline_replay_config_sha256(settings),
        "run_signature": offline_replay_run_signature(settings, source_manifest),
        "source_manifest": source_manifest,
        "canonical_validation": validation,
        "authoritative_mapping": {
            "identity_time_temporal": "full_temporal_predictions",
            "uncertainty_votes": "uncertainty_audit_predictions",
            "model_probability_crosscheck": "full_calibration_predictions",
            "fold_temporal_config": "full_temporal_selected_configs",
        },
        "event_rows_persisted": False,
    }
    summary = {
        "completion_status": "COMPLETE", "protocol_version": PROTOCOL,
        "run_signature": offline_replay_run_signature(settings, source_manifest),
        "pilot_outer_folds": settings["pilot_outer_folds"],
        "pilot_participants": participants,
        "pilot_recording_count": len(recording_rows),
        "pilot_event_count": int(len(pilot)),
        "snapshot_check_count": snapshot_check_count,
        "public_label_leak_count": public_label_leak_count,
        "analysis_label_mismatch_count": analysis_label_mismatch_count,
        "temporal_state_counts": dict(sorted(state_counts.items())),
        "model_disagreement_count": disagreement_count,
        "guidance_event_count": guidance_count,
        "base_model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "raw_eeg_read_count": 0, "feature_extraction_count": 0,
        "removed_stale_outputs": removed,
    }
    atomic_json(paths["manifest"], manifest_output)
    recording_columns = list(recording_rows[0])
    atomic_bytes(paths["recordings"], _csv_bytes(recording_rows, recording_columns))
    atomic_json(paths["summary"], summary)
    after = build_source_manifest(config)
    if source_before != after["source_snapshots"]:
        raise RuntimeError("Replay kaynak hash/mtime değerleri değişti.")
    marker = {
        "completion_status": "COMPLETE", "protocol_version": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "config_sha256": offline_replay_config_sha256(settings),
        "run_signature": offline_replay_run_signature(settings, source_manifest),
        "source_manifest": source_manifest,
        "pilot_recording_count": len(recording_rows),
        "pilot_event_count": int(len(pilot)),
        "file_sha256": {
            name: file_sha256(path) for name, path in paths.items() if name != "complete"
        },
        "base_model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
    }
    atomic_json(paths["complete"], marker)  # marker-last
    verify_offline_replay_complete(config, source_manifest)
    return {
        "status": "COMPLETED", "recomputation_count": 1,
        "base_model_fit_count": 0, "calibrator_fit_count": 0,
        "temporal_model_fit_count": 0, "meta_model_fit_count": 0,
        "source_hash_mtime_change_count": 0,
        "config_sha256": marker["config_sha256"], "run_signature": marker["run_signature"],
        "pilot_participant_count": len(participants),
        "pilot_recording_count": len(recording_rows), "pilot_event_count": int(len(pilot)),
        "public_label_leak_count": 0, "temporal_state_counts": summary["temporal_state_counts"],
        "model_disagreement_count": disagreement_count,
        "guidance_event_count": guidance_count,
        "output_sha256": marker["file_sha256"],
    }
