"""Temel model pipeline'larının sızıntı ve ağırlık güvenliği testleri."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bbbd_eeg.feature_benchmark import BENCHMARK_METADATA_COLUMNS
from bbbd_eeg.feature_extraction import feature_names
from bbbd_eeg.modeling import (
    build_model_pipeline,
    compute_participant_condition_weights,
    extract_features_and_labels,
    fit_pipeline,
    predict_scores,
    recording_level_metrics,
    validate_participant_split,
    validate_scaler_fit,
)


SETTINGS = {
    "logistic_regression": {"C": 1.0, "solver": "lbfgs", "max_iter": 5000, "class_weight": None},
    "linear_svm": {"C": 1.0, "dual": "auto", "max_iter": 10000, "class_weight": None},
    "random_forest": {
        "n_estimators": 10, "max_features": "sqrt", "min_samples_leaf": 1,
        "class_weight": None, "n_jobs": 1,
    },
}


def _frame(participant_count: int = 4, windows_per_condition: int = 3) -> pd.DataFrame:
    rows = []
    features = feature_names()
    for participant_index in range(participant_count):
        participant = f"exp2_sub-{participant_index + 1:02d}"
        for label, condition in enumerate(("attentive", "distracted_dual_task")):
            recording = f"{participant}|{condition}"
            for window_index in range(windows_per_condition):
                row = {
                    "window_id": f"{recording}|{window_index}", "recording_key": recording,
                    "participant_key": participant, "experiment": 2,
                    "subject_id": f"sub-{participant_index + 1:02d}",
                    "session": "ses-01" if label == 0 else "ses-02", "condition": condition,
                    "task": "stim01", "window_index": window_index,
                    "start_sample": window_index * 256, "stop_sample": window_index * 256 + 512,
                    "start_seconds": window_index * 2.0, "stop_seconds": window_index * 2.0 + 4.0,
                    "reference_mode": "common_average_reference", "feature_schema_version": 1,
                }
                for feature_index, name in enumerate(features):
                    row[name] = float(feature_index + label * 2 + participant_index * 0.1 + window_index * 0.01)
                rows.append(row)
    return pd.DataFrame(rows, columns=list(BENCHMARK_METADATA_COLUMNS) + features)


def test_only_exact_65_features_enter_x_and_labels_are_mapped() -> None:
    frame = _frame()
    frame["window_index"] = 999_999
    x, y = extract_features_and_labels(frame)
    assert x.shape == (len(frame), 65)
    assert set(y) == {0, 1}
    assert np.all(y[frame.condition == "attentive"] == 0)
    assert np.all(y[frame.condition == "distracted_dual_task"] == 1)
    assert 999_999 not in x


def test_duplicate_and_nonfinite_features_are_rejected() -> None:
    duplicate = pd.concat([_frame(), _frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate window_id"):
        extract_features_and_labels(duplicate)
    nonfinite = _frame()
    nonfinite.loc[0, feature_names()[0]] = np.inf
    with pytest.raises(ValueError, match="NaN veya Inf"):
        extract_features_and_labels(nonfinite)


def test_train_test_participant_overlap_is_rejected() -> None:
    frame = _frame()
    train = frame.loc[frame.participant_key != "exp2_sub-04"]
    test = frame.loc[frame.participant_key == "exp2_sub-04"]
    result = validate_participant_split(train, test)
    assert result["participant_overlap_count"] == 0
    with pytest.raises(ValueError, match="participant sızıntısı"):
        validate_participant_split(frame, test)


def test_participant_condition_weights_are_positive_mean_one_and_equal_total() -> None:
    frame = _frame(windows_per_condition=2)
    extra = frame.loc[
        (frame.participant_key == "exp2_sub-01") & (frame.condition == "attentive")
    ].copy()
    extra["window_id"] += "|extra"
    train = pd.concat([frame, extra], ignore_index=True)
    weights = compute_participant_condition_weights(train)
    assert np.isfinite(weights).all() and np.all(weights > 0)
    assert np.isclose(weights.mean(), 1.0)
    totals = pd.DataFrame({
        "participant_key": train.participant_key, "condition": train.condition, "weight": weights,
    }).groupby(["participant_key", "condition"]).weight.sum()
    assert np.allclose(totals, totals.iloc[0])


def test_sample_weights_use_training_participants_only() -> None:
    frame = _frame()
    train = frame.loc[frame.participant_key != "exp2_sub-04"].reset_index(drop=True)
    test = frame.loc[frame.participant_key == "exp2_sub-04"].reset_index(drop=True)
    weights = compute_participant_condition_weights(train)
    assert len(weights) == len(train)
    assert "exp2_sub-04" not in set(train.participant_key)
    assert set(test.participant_key) == {"exp2_sub-04"}


@pytest.mark.parametrize("model_name", ["logistic_regression", "linear_svm", "random_forest"])
def test_sample_weight_is_forwarded_to_final_estimator(model_name: str) -> None:
    frame = _frame()
    x, y = extract_features_and_labels(frame)
    weights = compute_participant_condition_weights(frame)
    pipeline = build_model_pipeline(model_name, SETTINGS[model_name], 42)
    warnings = fit_pipeline(pipeline, x, y, weights)
    assert isinstance(warnings, list)
    assert hasattr(pipeline.named_steps["model"], "classes_")


def test_scaler_matches_train_mean_and_test_values_do_not_fit_it() -> None:
    frame = _frame()
    train = frame.loc[frame.participant_key != "exp2_sub-04"].reset_index(drop=True)
    test = frame.loc[frame.participant_key == "exp2_sub-04"].reset_index(drop=True)
    test.loc[:, feature_names()] += 10_000
    x_train, y_train = extract_features_and_labels(train)
    x_test, _ = extract_features_and_labels(test)
    pipeline = build_model_pipeline("logistic_regression", SETTINGS["logistic_regression"], 42)
    fit_pipeline(pipeline, x_train, y_train, compute_participant_condition_weights(train))
    full_mean = np.vstack([x_train, x_test]).mean(axis=0)
    validation = validate_scaler_fit("logistic_regression", pipeline, x_train, full_mean)
    assert validation == {
        "scaler_applied": True,
        "matches_training_mean": True,
        "differs_from_full_data_mean": True,
    }


def test_random_forest_has_no_scaler() -> None:
    pipeline = build_model_pipeline("random_forest", SETTINGS["random_forest"], 42)
    assert list(pipeline.named_steps) == ["model"]


def test_linear_svm_score_is_decision_function_and_uses_zero_threshold() -> None:
    frame = _frame()
    x, y = extract_features_and_labels(frame)
    pipeline = build_model_pipeline("linear_svm", SETTINGS["linear_svm"], 42)
    fit_pipeline(pipeline, x, y, compute_participant_condition_weights(frame))
    predicted, scores, score_type, threshold = predict_scores("linear_svm", pipeline, x)
    assert score_type == "decision_function"
    assert threshold == 0.0
    assert np.array_equal(predicted, (scores >= 0).astype(np.int8))


def test_recording_aggregation_uses_score_specific_thresholds() -> None:
    metadata = pd.DataFrame({"recording_key": ["a", "a", "b", "b"]})
    y_true = np.array([0, 0, 1, 1])
    probability_metrics, probability_rows = recording_level_metrics(
        metadata, y_true, np.array([0.2, 0.4, 0.6, 0.8]), "probability"
    )
    decision_metrics, decision_rows = recording_level_metrics(
        metadata, y_true, np.array([-2.0, -1.0, 0.2, 0.4]), "decision_function"
    )
    assert probability_metrics["recording_threshold"] == 0.5
    assert decision_metrics["recording_threshold"] == 0.0
    assert probability_rows.y_pred.tolist() == [0, 1]
    assert decision_rows.y_pred.tolist() == [0, 1]


@pytest.mark.parametrize("model_name", ["logistic_regression", "linear_svm", "random_forest"])
def test_same_seed_produces_identical_scores(model_name: str) -> None:
    frame = _frame()
    x, y = extract_features_and_labels(frame)
    weights = compute_participant_condition_weights(frame)
    scores = []
    for _ in range(2):
        pipeline = build_model_pipeline(model_name, SETTINGS[model_name], 42)
        fit_pipeline(pipeline, x, y, weights)
        scores.append(predict_scores(model_name, pipeline, x)[1])
    assert np.array_equal(scores[0], scores[1])
