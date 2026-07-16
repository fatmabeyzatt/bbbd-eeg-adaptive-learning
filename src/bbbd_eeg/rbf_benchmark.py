"""Ana grid dışında tutulan kontrollü RBF-SVM ölçeklenebilirlik benchmark'ı."""

from __future__ import annotations

import hashlib
from time import perf_counter
from typing import Any
import warnings

import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bbbd_eeg.modeling import compute_participant_condition_weights


def _stable_group_key(seed: int, participant: str, condition: str) -> str:
    return hashlib.sha256(f"{seed}|{participant}|{condition}".encode("utf-8")).hexdigest()


def time_spread_subset_indices(
    metadata: pd.DataFrame, max_rows: int, seed: int
) -> np.ndarray:
    """Participant×condition kotalarından zaman eksenine yayılmış deterministik seçim."""
    if max_rows <= 0:
        raise ValueError("Subset satır üst sınırı pozitif olmalıdır.")
    required = {"participant_key", "condition", "start_sample"}
    if not required <= set(metadata.columns):
        raise ValueError("RBF subset metadata sütunları eksik.")
    frame = metadata.reset_index(drop=True)
    groups: list[tuple[tuple[str, str], np.ndarray]] = []
    for key, group in frame.groupby(["participant_key", "condition"], sort=True):
        positions = group.sort_values(["start_sample", "window_id"], kind="mergesort").index.to_numpy()
        groups.append(((str(key[0]), str(key[1])), positions))
    groups.sort(key=lambda item: (
        _stable_group_key(seed, item[0][0], item[0][1]), item[0][0], item[0][1]
    ))
    target = min(max_rows, len(frame))
    quotas = [0] * len(groups)
    selected_count = 0
    while selected_count < target:
        progressed = False
        for index, (_, positions) in enumerate(groups):
            if selected_count == target:
                break
            if quotas[index] < len(positions):
                quotas[index] += 1
                selected_count += 1
                progressed = True
        if not progressed:
            break
    chosen: list[int] = []
    for quota, (_, positions) in zip(quotas, groups, strict=True):
        if quota == 0:
            continue
        offsets = np.linspace(0, len(positions) - 1, num=quota, dtype=int)
        if len(np.unique(offsets)) != quota:
            raise RuntimeError("Zamana yayılmış subset seçimi duplicate indeks üretti.")
        chosen.extend(int(positions[offset]) for offset in offsets)
    if len(chosen) != target or len(set(chosen)) != target:
        raise RuntimeError("RBF subset hedef satır sayısını benzersiz üretemedi.")
    return np.asarray(sorted(chosen), dtype=int)


def run_rbf_scaling_benchmark(
    x: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    inner_assignments: pd.DataFrame,
    settings: dict[str, Any],
    random_seed: int,
) -> pd.DataFrame:
    outer_fold = int(settings["outer_fold"])
    inner_fold = int(settings["inner_fold"])
    assignments = inner_assignments.loc[inner_assignments["outer_fold"] == outer_fold]
    validation_participants = set(
        assignments.loc[assignments["inner_fold"] == inner_fold, "participant_key"].astype(str)
    )
    development_participants = set(assignments["participant_key"].astype(str))
    training_participants = development_participants - validation_participants
    if not training_participants or not validation_participants or training_participants & validation_participants:
        raise ValueError("RBF inner train/validation participant ayrımı geçersiz.")
    participant_values = metadata["participant_key"].astype(str)
    train_positions = np.flatnonzero(participant_values.isin(training_participants).to_numpy())
    validation_positions = np.flatnonzero(participant_values.isin(validation_participants).to_numpy())
    train_metadata = metadata.iloc[train_positions].reset_index(drop=True)
    validation_metadata = metadata.iloc[validation_positions].reset_index(drop=True)
    validation_subset = time_spread_subset_indices(
        validation_metadata, int(settings["validation_max_rows"]), int(settings["subset_seed"])
    )
    validation_global = validation_positions[validation_subset]
    process = psutil.Process()
    rows: list[dict[str, Any]] = []
    guard_reason = ""
    for requested_size in settings["train_sizes"]:
        if guard_reason:
            rows.append({
                "status": "RESOURCE_GUARD", "requested_train_size": int(requested_size),
                "actual_train_size": 0, "validation_size": len(validation_global),
                "train_participant_count": len(training_participants),
                "validation_participant_count": len(validation_participants),
                "participant_overlap_count": 0, "fit_seconds": 0.0,
                "prediction_seconds": 0.0, "approx_peak_rss_bytes": int(process.memory_info().rss),
                "balanced_accuracy": None, "roc_auc": None, "support_vector_count": None,
                "support_vector_ratio": None, "converged_without_warning": False,
                "warning_count": 0, "resource_guard_reason": guard_reason,
            })
            continue
        local_subset = time_spread_subset_indices(
            train_metadata, int(requested_size), int(settings["subset_seed"])
        )
        train_global = train_positions[local_subset]
        selected_train_metadata = train_metadata.iloc[local_subset].reset_index(drop=True)
        weights = compute_participant_condition_weights(selected_train_metadata)
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf", C=float(settings["C"]), gamma=settings["gamma"],
                probability=bool(settings["probability"]), class_weight=settings["class_weight"],
                cache_size=float(settings["cache_size_mb"]), random_state=random_seed,
            )),
        ])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = perf_counter()
            pipeline.fit(x[train_global], y[train_global], model__sample_weight=weights)
            fit_seconds = perf_counter() - started
        convergence_warnings = [
            item for item in caught if issubclass(item.category, ConvergenceWarning)
        ]
        prediction_started = perf_counter()
        scores = np.asarray(pipeline.decision_function(x[validation_global]), dtype=float)
        prediction_seconds = perf_counter() - prediction_started
        predictions = (scores >= 0).astype(np.int8)
        model = pipeline.named_steps["model"]
        support_count = int(np.sum(model.n_support_))
        rss = int(getattr(process.memory_info(), "peak_wset", process.memory_info().rss))
        guard_reasons = []
        if fit_seconds > float(settings["max_fit_seconds"]):
            guard_reasons.append("fit_time_exceeded")
        if rss > int(settings["max_rss_bytes"]):
            guard_reasons.append("rss_exceeded")
        guard_reason = ";".join(guard_reasons)
        rows.append({
            "status": "COMPLETED", "requested_train_size": int(requested_size),
            "actual_train_size": len(train_global), "validation_size": len(validation_global),
            "train_participant_count": len(training_participants),
            "validation_participant_count": len(validation_participants),
            "participant_overlap_count": 0, "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds, "approx_peak_rss_bytes": rss,
            "balanced_accuracy": float(balanced_accuracy_score(y[validation_global], predictions)),
            "roc_auc": float(roc_auc_score(y[validation_global], scores)),
            "support_vector_count": support_count,
            "support_vector_ratio": support_count / len(train_global),
            "converged_without_warning": bool(
                getattr(model, "fit_status_", 1) == 0 and not convergence_warnings
            ),
            "warning_count": len(convergence_warnings),
            "resource_guard_reason": guard_reason or "none",
        })
    return pd.DataFrame(rows)
