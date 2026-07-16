"""Önceden sabitlenmiş küçük candidate grid ve deterministik seçim kuralları."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


MODEL_ORDER = ("logistic_regression", "linear_svm", "random_forest")


@dataclass(frozen=True)
class Candidate:
    model_name: str
    candidate_id: str
    complexity_rank: int
    parameters: dict[str, Any]


def build_candidate_grid(settings: dict[str, Any]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for model_name in MODEL_ORDER:
        model = settings["models"][model_name]
        common = dict(model["common"])
        for row in model["candidates"]:
            parameters = common | {
                key: value for key, value in row.items()
                if key not in {"candidate_id", "complexity_rank"}
            }
            candidates.append(Candidate(
                model_name=model_name,
                candidate_id=str(row["candidate_id"]),
                complexity_rank=int(row["complexity_rank"]),
                parameters=parameters,
            ))
    expected_ids = [
        "LR01", "LR02", "LR03", "LR04", "SVM01", "SVM02", "SVM03", "SVM04",
        "RF01", "RF02", "RF03", "RF04",
    ]
    if [candidate.candidate_id for candidate in candidates] != expected_ids:
        raise ValueError("Candidate grid beklenen deterministik kimlik sırasıyla uyuşmuyor.")
    return candidates


def build_candidate_pipeline(candidate: Candidate, random_seed: int) -> Pipeline:
    p = candidate.parameters
    if candidate.model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(p["C"]), solver=str(p["solver"]), penalty=str(p["penalty"]),
            max_iter=int(p["max_iter"]), class_weight=p["class_weight"],
            random_state=random_seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    if candidate.model_name == "linear_svm":
        estimator = LinearSVC(
            C=float(p["C"]), dual=p["dual"], max_iter=int(p["max_iter"]),
            class_weight=p["class_weight"], random_state=random_seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    if candidate.model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"],
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=p["max_features"],
            class_weight=p["class_weight"], bootstrap=bool(p["bootstrap"]),
            random_state=random_seed, n_jobs=int(p["n_jobs"]),
        )
        return Pipeline([("model", estimator)])
    raise ValueError(f"Bilinmeyen candidate modeli: {candidate.model_name}")


def participant_macro_balanced_accuracy(
    metadata: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, dict[str, float]]:
    if len(metadata) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Participant-macro metrik uzunlukları uyuşmuyor.")
    scores: dict[str, float] = {}
    participant_values = metadata["participant_key"].astype(str).to_numpy()
    for participant in sorted(set(participant_values)):
        mask = participant_values == participant
        if set(np.asarray(y_true)[mask]) != {0, 1}:
            raise ValueError(f"Validation katılımcısında iki sınıf yok: {participant}")
        scores[participant] = float(balanced_accuracy_score(
            np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
        ))
    values = np.asarray(list(scores.values()), dtype=float)
    return float(values.mean()), float(values.std(ddof=0)), scores


def select_candidate(
    rows: Iterable[dict[str, Any]], tolerance: float
) -> dict[str, Any]:
    """Yakın ana skorlarda std, karmaşıklık ve candidate_id sırasını uygular."""
    candidates = list(rows)
    if not candidates:
        raise ValueError("Candidate seçimi için sonuç yok.")
    required = {
        "candidate_id", "mean_participant_macro_balanced_accuracy",
        "participant_level_std", "complexity_rank",
    }
    if any(not required <= set(row) for row in candidates):
        raise ValueError("Candidate seçim sonucu alanları eksik.")
    maximum = max(float(row["mean_participant_macro_balanced_accuracy"]) for row in candidates)
    eligible = [
        row for row in candidates
        if maximum - float(row["mean_participant_macro_balanced_accuracy"]) <= tolerance
    ]
    return min(eligible, key=lambda row: (
        float(row["participant_level_std"]),
        int(row["complexity_rank"]),
        str(row["candidate_id"]),
    ))


def candidate_plan_payload(
    candidates: list[Candidate], outer_folds: list[int], inner_folds: int
) -> dict[str, Any]:
    return {
        "outer_folds": list(outer_folds),
        "inner_folds": list(range(inner_folds)),
        "candidates": [
            {
                "model_name": candidate.model_name,
                "candidate_id": candidate.candidate_id,
                "complexity_rank": candidate.complexity_rank,
                "parameters": candidate.parameters,
            }
            for candidate in candidates
        ],
    }


def candidate_plan_sha256(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
