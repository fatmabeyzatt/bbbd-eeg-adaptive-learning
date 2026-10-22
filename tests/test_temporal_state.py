from __future__ import annotations

import pandas as pd
import pytest

from bbbd_eeg.temporal_state import (
    apply_temporal_candidate, build_temporal_candidates, choose_temporal_candidate,
    recording_metrics, temporal_metrics, validate_temporal_sequence,
)


def _frame(probabilities=(.2, .7, .8, .9, .9, .2, .2, .2), *, recording="rec-a"):
    rows = []
    for index, probability in enumerate(probabilities):
        rows.append({
            "window_id": f"w-{recording}-{index}", "recording_key": recording,
            "participant_key": "exp2_sub-01", "experiment": 2, "session": "ses-02",
            "condition": "distracted_dual_task", "task": "stim01", "window_index": index,
            "start_sample": index * 256, "stop_sample": index * 256 + 512,
            "start_seconds": index * 2.0, "stop_seconds": index * 2.0 + 4.0,
            "p_lr": probability, "p_svm": probability, "p_rf": probability, "y_true": 1,
        })
    return pd.DataFrame(rows)


def _candidate(**overrides):
    row = {"temporal_candidate_id": "test", "alpha": 1.0,
           "distraction_threshold": .6, "required_consecutive": 3,
           "uncertainty_policy": "NONE", "recovery_threshold": .45,
           "required_recovery_windows": 3}
    row.update(overrides); return row


def _settings():
    return {"ewma_alphas": [.2, .35, .5], "distraction_thresholds": [.55, .6, .65, .7],
            "required_consecutive_windows": [3, 5, 8],
            "uncertainty_policies": ["NONE", "SUPPRESS_ON_VOTE_DISAGREEMENT"],
            "recovery_threshold": .45, "required_recovery_windows": 3}


def test_candidate_grid_is_72_and_deterministic():
    first = build_temporal_candidates(_settings()); second = build_temporal_candidates(_settings())
    assert first == second and len(first) == len({x["temporal_candidate_id"] for x in first}) == 72


def test_ewma_initialization_recursion_and_state_progression():
    result = apply_temporal_candidate(_frame(), _candidate(alpha=.5), stride_samples=256)
    assert result.smoothed_probability.iloc[0] == pytest.approx(.2)
    assert result.smoothed_probability.iloc[1] == pytest.approx(.45)
    assert "WATCH" in set(result.attention_state)
    assert result.alert_triggered.sum() == 1


def test_recovery_hysteresis_closes_after_three_confident_windows():
    result = apply_temporal_candidate(_frame(), _candidate(), stride_samples=256)
    assert result.alert_triggered.sum() == 1
    assert result.recovery_completed.sum() == 1
    assert result.attention_state.iloc[-1] == "NORMAL"


def test_uncertain_resets_prealert_but_does_not_close_active_alert():
    frame = _frame((.8, .8, .8, .8, .2, .2, .2))
    frame.loc[1, "p_svm"] = .1
    candidate = _candidate(uncertainty_policy="SUPPRESS_ON_VOTE_DISAGREEMENT", required_consecutive=2)
    result = apply_temporal_candidate(frame, candidate, stride_samples=256)
    assert result.distraction_streak.iloc[1] == 0 and result.attention_state.iloc[1] == "NORMAL"
    assert result.alert_triggered.sum() == 1
    frame = _frame((.8, .8, .2, .2)); frame.loc[2, "p_svm"] = .8
    active = apply_temporal_candidate(frame, _candidate(required_consecutive=2,
        uncertainty_policy="SUPPRESS_ON_VOTE_DISAGREEMENT"), stride_samples=256)
    assert active.alert_active.iloc[2] == 1 and active.attention_state.iloc[2] == "SUSTAINED_DISTRACTION"


def test_none_policy_reports_disagreement_without_override():
    frame = _frame((.8, .8, .8)); frame.loc[1, ["p_svm", "p_rf"]] = .1
    result = apply_temporal_candidate(frame, _candidate(required_consecutive=2), stride_samples=256)
    assert result.vote_disagreement.iloc[1] == 1
    assert result.alert_triggered.sum() == 1
    assert (result.p_lr >= .5).tolist() == [True, True, True]


def test_recording_boundary_and_gap_reset_state():
    first = _frame((.8, .8), recording="rec-a")
    second = _frame((.8, .8), recording="rec-b")
    combined = pd.concat([first, second], ignore_index=True)
    result = apply_temporal_candidate(combined, _candidate(required_consecutive=3), stride_samples=256)
    assert result.alert_triggered.sum() == 0
    gap = _frame((.8, .8, .8)); gap.loc[2, ["start_sample", "stop_sample", "start_seconds", "stop_seconds", "window_index"]] = [768,1280,6.,10.,3]
    result = apply_temporal_candidate(gap, _candidate(required_consecutive=3), stride_samples=256)
    assert result.alert_triggered.sum() == 0 and result.sequence_discontinuity.sum() == 2


def test_duplicate_backward_and_irregular_gap_rejected():
    duplicate = _frame(); duplicate.loc[1, "start_sample"] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate_temporal_sequence(duplicate, expected_stride_samples=256)
    backward = _frame(); backward.loc[2, "start_sample"] = 128
    with pytest.raises(ValueError, match="Geriye"):
        validate_temporal_sequence(backward, expected_stride_samples=256)
    irregular = _frame(); irregular.loc[2:, ["start_sample", "stop_sample"]] += 1
    with pytest.raises(ValueError, match="gap"):
        validate_temporal_sequence(irregular, expected_stride_samples=256)


def test_participant_session_or_condition_cannot_leak_within_recording():
    for column, value in (("participant_key", "exp2_sub-99"),
                          ("session", "ses-01"), ("condition", "attentive")):
        frame = _frame(); frame.loc[1, column] = value
        with pytest.raises(ValueError, match="sabit değil"):
            validate_temporal_sequence(frame, expected_stride_samples=256)


def test_recording_alert_metrics_and_participant_macro_not_window_weighted():
    attentive = _frame((.1, .1), recording="att"); attentive["y_true"] = 0; attentive["condition"] = "attentive"
    distracted = _frame((.8, .8), recording="dis")
    states = apply_temporal_candidate(pd.concat([attentive, distracted]),
                                      _candidate(required_consecutive=2), stride_samples=256)
    rec = recording_metrics(states, stride_seconds=2.0); metrics = temporal_metrics(rec)
    assert rec.set_index("recording_key").recording_alert.to_dict() == {"att": 0, "dis": 1}
    assert metrics["participant_macro_recording_balanced_accuracy"] == 1.0
    assert metrics["participant_macro_attentive_false_alert_rate"] == 0.0
    assert metrics["participant_macro_distracted_miss_rate"] == 0.0


def test_tie_break_prefers_preregistered_tail_order():
    base = {"participant_macro_recording_balanced_accuracy": .8,
            "participant_macro_attentive_false_alert_rate": .1,
            "participant_macro_distracted_miss_rate": .2,
            "participant_macro_attentive_alert_burden": .1,
            "participant_macro_median_first_alert_latency_seconds": 4.,
            "alpha": .35, "distraction_threshold": .6, "required_consecutive": 5,
            "uncertainty_policy": "NONE", "temporal_candidate_id": "B"}
    preferred = {**base, "distraction_threshold": .65, "required_consecutive": 8,
                 "uncertainty_policy": "SUPPRESS_ON_VOTE_DISAGREEMENT", "alpha": .2,
                 "temporal_candidate_id": "A"}
    assert choose_temporal_candidate([base, preferred])["temporal_candidate_id"] == "A"
