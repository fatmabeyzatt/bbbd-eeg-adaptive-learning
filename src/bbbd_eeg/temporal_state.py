"""Deterministic recording-local temporal attention state primitives."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


ATTENTION_STATES = ("NORMAL", "WATCH", "SUSTAINED_DISTRACTION", "RECOVERY")
UNCERTAINTY_POLICIES = ("NONE", "SUPPRESS_ON_VOTE_DISAGREEMENT")
STATE_TRANSITION_SCHEMA_VERSION = 1


def _stable_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "TEMP-" + hashlib.sha256(encoded).hexdigest()[:12]


def build_temporal_candidates(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the preregistered grid in a stable order and assign stable IDs."""
    rows: list[dict[str, Any]] = []
    for alpha, threshold, consecutive, policy in product(
        settings["ewma_alphas"], settings["distraction_thresholds"],
        settings["required_consecutive_windows"], settings["uncertainty_policies"],
    ):
        payload = {
            "alpha": float(alpha), "distraction_threshold": float(threshold),
            "required_consecutive": int(consecutive), "uncertainty_policy": str(policy),
            "recovery_threshold": float(settings["recovery_threshold"]),
            "required_recovery_windows": int(settings["required_recovery_windows"]),
            "state_transition_schema_version": STATE_TRANSITION_SCHEMA_VERSION,
        }
        rows.append({"temporal_candidate_id": _stable_id(payload), **payload})
    if len(rows) != 72 or len({row["temporal_candidate_id"] for row in rows}) != 72:
        raise ValueError("Temporal candidate grid tam 72 benzersiz aday üretmelidir.")
    return rows


def infer_stride_samples(frame: pd.DataFrame) -> int:
    """Infer the canonical positive start-sample step across recordings."""
    positive: list[int] = []
    for _, group in frame.groupby("recording_key", sort=False):
        values = group["start_sample"].to_numpy(np.int64)
        diffs = np.diff(values)
        positive.extend(int(value) for value in diffs if value > 0)
    if not positive:
        raise ValueError("Pencere adımı için en az iki temporal pencere gerekir.")
    stride = min(positive)
    if stride <= 0 or any(value % stride for value in positive):
        raise ValueError("Beklenmeyen canonical sequence gap bulundu.")
    return stride


def validate_temporal_sequence(
    frame: pd.DataFrame, *, expected_stride_samples: int | None = None
) -> tuple[pd.DataFrame, int]:
    """Reject duplicate/backward time and mark expected whole-stride discontinuities."""
    required = {
        "window_id", "recording_key", "participant_key", "experiment", "session",
        "condition", "task", "window_index", "start_sample", "stop_sample",
        "start_seconds", "stop_seconds", "p_lr", "p_svm", "p_rf", "y_true",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Temporal metadata sütunları eksik: " + ", ".join(missing))
    if frame.empty or frame["window_id"].duplicated().any():
        raise ValueError("Temporal sequence boş veya duplicate window_id içeriyor.")
    probabilities = frame[["p_lr", "p_svm", "p_rf"]].to_numpy(float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Temporal olasılıklar sonlu [0,1] aralığında olmalıdır.")
    checked: list[pd.DataFrame] = []
    for recording, group in frame.groupby("recording_key", sort=False):
        identity = group[["participant_key", "experiment", "session", "condition", "task", "y_true"]]
        if any(identity[column].nunique(dropna=False) != 1 for column in identity):
            raise ValueError(f"Recording kimliği/etiketi sabit değil: {recording}")
        starts = group["start_sample"].to_numpy(np.int64)
        indices = group["window_index"].to_numpy(np.int64)
        if len(np.unique(starts)) != len(starts) or len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate timestamp/window index: {recording}")
        if np.any(np.diff(starts) <= 0) or np.any(np.diff(indices) <= 0):
            raise ValueError(f"Geriye giden temporal sıra: {recording}")
        if np.any(group["stop_sample"].to_numpy(np.int64) <= starts):
            raise ValueError(f"Geçersiz pencere sınırı: {recording}")
        checked.append(group.copy())
    result = pd.concat(checked, ignore_index=True)
    stride = int(expected_stride_samples or infer_stride_samples(result))
    if stride <= 0:
        raise ValueError("Canonical stride pozitif olmalıdır.")
    result["sequence_discontinuity"] = False
    for _, index in result.groupby("recording_key", sort=False).groups.items():
        loc = np.asarray(list(index), dtype=np.int64)
        diffs = np.diff(result.loc[loc, "start_sample"].to_numpy(np.int64))
        if np.any(diffs <= 0) or np.any(diffs % stride):
            raise ValueError("Beklenmeyen sequence gap bulundu.")
        if len(loc):
            result.loc[loc[0], "sequence_discontinuity"] = True
        result.loc[loc[1:][diffs > stride], "sequence_discontinuity"] = True
    return result, stride


def apply_temporal_candidate(
    frame: pd.DataFrame, candidate: dict[str, Any], *, stride_samples: int
) -> pd.DataFrame:
    """Apply EWMA and the two-axis state machine independently per recording/segment."""
    data, actual_stride = validate_temporal_sequence(
        frame, expected_stride_samples=stride_samples
    )
    if actual_stride != stride_samples:
        raise ValueError("Temporal stride doğrulaması başarısız.")
    return _apply_temporal_candidate_to_validated(data, candidate)


def _apply_temporal_candidate_to_validated(
    data: pd.DataFrame, candidate: dict[str, Any]
) -> pd.DataFrame:
    """Apply one candidate to a sequence already validated by this module.

    This is intentionally a thin entry point to the single state-transition
    implementation.  It lets a fixed candidate grid validate an immutable
    sequence once instead of repeating the same expensive structural checks
    for every candidate.
    """
    if "sequence_discontinuity" not in data.columns:
        raise ValueError("Önceden doğrulanmış temporal sequence işareti eksik.")
    alpha = float(candidate["alpha"])
    threshold = float(candidate["distraction_threshold"])
    required = int(candidate["required_consecutive"])
    recovery_threshold = float(candidate["recovery_threshold"])
    recovery_required = int(candidate["required_recovery_windows"])
    policy = str(candidate["uncertainty_policy"])
    if not 0 < alpha <= 1 or not 0 <= recovery_threshold < threshold <= 1:
        raise ValueError("Geçersiz EWMA veya hysteresis eşiği.")
    if required <= 0 or recovery_required <= 0 or policy not in UNCERTAINTY_POLICIES:
        raise ValueError("Geçersiz temporal candidate.")

    outputs: list[dict[str, Any]] = []
    state = "NORMAL"; distraction = 0; recovery = 0; alert = False
    smoothed: float | None = None
    for row in data.itertuples(index=False):
        if bool(row.sequence_discontinuity):
            state = "NORMAL"; distraction = 0; recovery = 0; alert = False
            smoothed = None
        probability = float(row.p_lr)
        smoothed = probability if smoothed is None else alpha * probability + (1 - alpha) * smoothed
        disagreement = int(len({int(row.p_lr >= .5), int(row.p_svm >= .5), int(row.p_rf >= .5)}) > 1)
        suppress = policy == "SUPPRESS_ON_VOTE_DISAGREEMENT" and disagreement == 1
        confidence = "UNCERTAIN" if suppress else "CONFIDENT"
        triggered = False; recovered = False; suppressed = False
        if state in {"NORMAL", "WATCH"}:
            if suppress:
                distraction = 0; recovery = 0; state = "NORMAL"; alert = False; suppressed = True
            elif smoothed >= threshold:
                distraction += 1; state = "WATCH"; alert = False
                if distraction >= required:
                    state = "SUSTAINED_DISTRACTION"; alert = True; triggered = True
            else:
                distraction = 0; recovery = 0; state = "NORMAL"; alert = False
        else:
            if suppress:
                recovery = 0; state = "SUSTAINED_DISTRACTION"; alert = True; suppressed = True
            elif smoothed <= recovery_threshold:
                recovery += 1; state = "RECOVERY"; alert = True
                if recovery >= recovery_required:
                    state = "NORMAL"; alert = False; distraction = 0; recovery = 0; recovered = True
            else:
                recovery = 0; state = "SUSTAINED_DISTRACTION"; alert = True
        outputs.append({
            "smoothed_probability": float(smoothed), "attention_state": state,
            "confidence_state": confidence, "vote_disagreement": disagreement,
            "disagreement_suppressed": int(suppressed), "distraction_streak": distraction,
            "recovery_streak": recovery, "alert_active": int(alert),
            "alert_triggered": int(triggered), "recovery_completed": int(recovered),
        })
    return pd.concat([data.reset_index(drop=True), pd.DataFrame(outputs)], axis=1)


def recording_metrics(states: pd.DataFrame, *, stride_seconds: float) -> pd.DataFrame:
    """Collapse window states to independent recording-level outcomes."""
    rows: list[dict[str, Any]] = []
    for recording, group in states.groupby("recording_key", sort=True):
        labels = group["y_true"].unique()
        if len(labels) != 1:
            raise ValueError(f"Recording ground truth sabit değil: {recording}")
        triggers = group.loc[group["alert_triggered"].eq(1), "start_seconds"]
        latency = None if triggers.empty else float(triggers.iloc[0] - group["start_seconds"].iloc[0])
        rows.append({
            "recording_key": recording, "participant_key": str(group["participant_key"].iloc[0]),
            "experiment": int(group["experiment"].iloc[0]), "session": str(group["session"].iloc[0]),
            "condition": str(group["condition"].iloc[0]), "task": str(group["task"].iloc[0]),
            "y_true": int(labels[0]), "recording_alert": int(not triggers.empty),
            "first_alert_latency_seconds": latency, "alert_burden": float(group["alert_active"].mean()),
            "alert_count": int(group["alert_triggered"].sum()),
            "recovery_count": int(group["recovery_completed"].sum()),
            "watch_duration_seconds": float(group["attention_state"].eq("WATCH").sum() * stride_seconds),
            "uncertain_window_rate": float(group["confidence_state"].eq("UNCERTAIN").mean()),
            "disagreement_suppression_count": int(group["disagreement_suppressed"].sum()),
            "window_count": int(len(group)),
        })
    return pd.DataFrame(rows)


def temporal_metrics(recordings: pd.DataFrame) -> dict[str, Any]:
    """Participant-macro primary metrics plus pooled descriptive metrics."""
    required = {"participant_key", "y_true", "recording_alert", "alert_burden", "first_alert_latency_seconds"}
    if recordings.empty or not required.issubset(recordings):
        raise ValueError("Recording metrik tablosu eksik.")
    participants: list[dict[str, Any]] = []
    for participant, group in recordings.groupby("participant_key", sort=True):
        y = group["y_true"].to_numpy(np.int8); pred = group["recording_alert"].to_numpy(np.int8)
        if set(y) != {0, 1}:
            raise ValueError(f"Participant iki recording sınıfını da içermiyor: {participant}")
        attentive = group.loc[group.y_true.eq(0)]; distracted = group.loc[group.y_true.eq(1)]
        detected = distracted.loc[distracted.recording_alert.eq(1), "first_alert_latency_seconds"].dropna()
        participants.append({
            "participant_key": participant,
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "false_alert_rate": float(attentive.recording_alert.mean()),
            "miss_rate": float(1 - distracted.recording_alert.mean()),
            "detection_rate": float(distracted.recording_alert.mean()),
            "median_latency": None if detected.empty else float(detected.median()),
            "attentive_alert_burden": float(attentive.alert_burden.mean()),
            "distracted_alert_burden": float(distracted.alert_burden.mean()),
        })
    participant = pd.DataFrame(participants)
    y = recordings.y_true.to_numpy(np.int8); pred = recordings.recording_alert.to_numpy(np.int8)
    attentive = recordings.loc[recordings.y_true.eq(0)]; distracted = recordings.loc[recordings.y_true.eq(1)]
    detected = distracted.loc[distracted.recording_alert.eq(1), "first_alert_latency_seconds"].dropna()
    return {
        "participant_count": int(len(participant)),
        "participant_macro_recording_balanced_accuracy": float(participant.balanced_accuracy.mean()),
        "participant_macro_attentive_false_alert_rate": float(participant.false_alert_rate.mean()),
        "participant_macro_distracted_miss_rate": float(participant.miss_rate.mean()),
        "participant_macro_distracted_detection_rate": float(participant.detection_rate.mean()),
        "participant_macro_median_first_alert_latency_seconds": (
            None if participant.median_latency.dropna().empty else float(participant.median_latency.dropna().median())
        ),
        "participant_macro_attentive_alert_burden": float(participant.attentive_alert_burden.mean()),
        "participant_macro_distracted_alert_burden": float(participant.distracted_alert_burden.mean()),
        "pooled_recording_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "pooled_attentive_false_alert_rate": float(attentive.recording_alert.mean()),
        "pooled_distracted_miss_rate": float(1 - distracted.recording_alert.mean()),
        "pooled_median_first_alert_latency_seconds": None if detected.empty else float(detected.median()),
    }


def choose_temporal_candidate(rows: list[dict[str, Any]], *, tolerance: float = 1e-6) -> dict[str, Any]:
    """Apply the preregistered sequential tolerance-aware tie-break."""
    if not rows:
        raise ValueError("Temporal candidate seçimi için sonuç gerekir.")
    best = rows[0]
    metric_rules = (
        ("participant_macro_recording_balanced_accuracy", True),
        ("participant_macro_attentive_false_alert_rate", False),
        ("participant_macro_distracted_miss_rate", False),
        ("participant_macro_attentive_alert_burden", False),
        ("participant_macro_median_first_alert_latency_seconds", False),
    )
    def better(candidate: dict[str, Any], incumbent: dict[str, Any]) -> bool:
        for field, maximize in metric_rules:
            a = candidate[field]; b = incumbent[field]
            a = float("inf") if a is None else float(a); b = float("inf") if b is None else float(b)
            delta = a - b
            if abs(delta) > tolerance:
                return delta > 0 if maximize else delta < 0
        tail_a = (-float(candidate["distraction_threshold"]), -int(candidate["required_consecutive"]),
                  0 if candidate["uncertainty_policy"] == "SUPPRESS_ON_VOTE_DISAGREEMENT" else 1,
                  float(candidate["alpha"]), str(candidate["temporal_candidate_id"]))
        tail_b = (-float(incumbent["distraction_threshold"]), -int(incumbent["required_consecutive"]),
                  0 if incumbent["uncertainty_policy"] == "SUPPRESS_ON_VOTE_DISAGREEMENT" else 1,
                  float(incumbent["alpha"]), str(incumbent["temporal_candidate_id"]))
        return tail_a < tail_b
    for row in rows[1:]:
        if better(row, best):
            best = row
    return dict(best)
