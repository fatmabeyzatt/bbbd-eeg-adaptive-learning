"""Sabit candidate grid ve participant-macro seçim kuralları testleri."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from bbbd_eeg.config import load_config
from bbbd_eeg.hyperparameter_search import (
    build_candidate_grid,
    build_candidate_pipeline,
    candidate_plan_payload,
    candidate_plan_sha256,
    participant_macro_balanced_accuracy,
    select_candidate,
)


def test_candidate_grid_matches_config_exactly() -> None:
    settings = load_config()["nested_benchmark"]
    candidates = build_candidate_grid(settings)
    assert [candidate.candidate_id for candidate in candidates] == [
        "LR01", "LR02", "LR03", "LR04", "SVM01", "SVM02", "SVM03", "SVM04",
        "RF01", "RF02", "RF03", "RF04",
    ]
    assert [candidate.parameters["C"] for candidate in candidates[:4]] == [0.01, 0.1, 1.0, 10.0]
    assert [candidate.parameters["min_samples_leaf"] for candidate in candidates[-4:]] == [1, 5, 1, 5]


def test_linear_candidates_have_scaler_and_random_forest_does_not() -> None:
    candidates = build_candidate_grid(load_config()["nested_benchmark"])
    for candidate in candidates:
        steps = build_candidate_pipeline(candidate, 42).named_steps
        assert ("scaler" in steps) is (candidate.model_name != "random_forest")


def test_participant_macro_balanced_accuracy_averages_participants_not_windows() -> None:
    metadata = pd.DataFrame({"participant_key": ["a"] * 4 + ["b"] * 8})
    y_true = np.array([0, 0, 1, 1] + [0] * 4 + [1] * 4)
    y_pred = np.array([0, 0, 1, 1] + [1] * 8)
    mean, std, scores = participant_macro_balanced_accuracy(metadata, y_true, y_pred)
    assert scores == {"a": 1.0, "b": 0.5}
    assert mean == 0.75
    assert std == 0.25


def test_candidate_selection_ignores_pooled_metric_and_uses_tie_breakers() -> None:
    rows = [
        {"candidate_id": "C2", "mean_participant_macro_balanced_accuracy": 0.8000000,
         "participant_level_std": 0.20, "complexity_rank": 2,
         "mean_pooled_window_balanced_accuracy": 0.99},
        {"candidate_id": "C1", "mean_participant_macro_balanced_accuracy": 0.7999995,
         "participant_level_std": 0.10, "complexity_rank": 1,
         "mean_pooled_window_balanced_accuracy": 0.10},
    ]
    assert select_candidate(rows, 1e-6)["candidate_id"] == "C1"
    changed_outer_test = deepcopy(rows)
    for row in changed_outer_test:
        row["outer_test_balanced_accuracy"] = 1.0 if row["candidate_id"] == "C2" else 0.0
    assert select_candidate(changed_outer_test, 1e-6)["candidate_id"] == "C1"


def test_complexity_then_candidate_id_break_exact_ties() -> None:
    base = {"mean_participant_macro_balanced_accuracy": 0.8, "participant_level_std": 0.1}
    rows = [
        {**base, "candidate_id": "B", "complexity_rank": 1},
        {**base, "candidate_id": "A", "complexity_rank": 1},
        {**base, "candidate_id": "C", "complexity_rank": 2},
    ]
    assert select_candidate(rows, 1e-6)["candidate_id"] == "A"


def test_candidate_plan_hash_is_deterministic() -> None:
    settings = load_config()["nested_benchmark"]
    first = candidate_plan_payload(build_candidate_grid(settings), [0, 30], 5)
    second = candidate_plan_payload(build_candidate_grid(settings), [0, 30], 5)
    assert candidate_plan_sha256(first) == candidate_plan_sha256(second)
