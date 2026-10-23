"""Başlangıç yapılandırmasının kritik korumaları için birim testleri."""

from copy import deepcopy

import pytest

from bbbd_eeg.config import (
    load_config,
    validate_config,
    validate_offline_replay_config,
)


def test_default_config_has_expected_core_values() -> None:
    """Varsayılan örnekleme, pencere ve geçici eşik ayarlarını doğrular."""
    config = load_config()
    assert config["sampling_rate"] == 128
    assert config["window_length_seconds"] == 4
    assert config["window_step_seconds"] == 2
    assert config["evaluation"]["group_column"] == "participant_key"
    assert config["evaluation"]["primary_metric"] == "participant_macro_balanced_accuracy"
    assert config["evaluation_protocol"] == {
        "protocol_version": "participant_group_nested_cv_v1",
        "source_features": "outputs/features/features.csv",
        "source_sha256": "1176733660c797fa2ee601121779c5cc7af5f24c19320f9e6ef42662f5ce6f32",
        "outer_strategy": "leave_one_participant_out",
        "inner_strategy": "deterministic_balanced_participant_group_kfold",
        "inner_folds": 5,
        "assignment_seed": 20250716,
        "primary_metric": "participant_macro_balanced_accuracy",
        "bootstrap_unit": "participant_key",
        "bootstrap_iterations": 5000,
        "bootstrap_seed": 20250716,
        "confidence_level": 0.95,
    }
    assert config["model_pilot"]["label_mapping"] == {
        "attentive": 0,
        "distracted_dual_task": 1,
    }
    assert config["model_pilot"]["feature_count"] == 65
    assert config["model_pilot"]["pilot_fold_selection"] == (
        "first_outer_fold_per_experiment"
    )
    assert config["model_pilot"]["random_forest"]["n_estimators"] == 300
    nested = config["nested_benchmark"]
    assert nested["outer_folds"] == [0, 30]
    assert nested["selection_metric"] == "participant_macro_balanced_accuracy"
    assert [row["candidate_id"] for row in nested["models"]["logistic_regression"]["candidates"]] == [
        "LR01", "LR02", "LR03", "LR04"
    ]
    assert [row["candidate_id"] for row in nested["models"]["linear_svm"]["candidates"]] == [
        "SVM01", "SVM02", "SVM03", "SVM04"
    ]
    assert [row["candidate_id"] for row in nested["models"]["random_forest"]["candidates"]] == [
        "RF01", "RF02", "RF03", "RF04"
    ]
    assert nested["rbf_scaling"]["train_sizes"] == [5000, 10000, 20000]
    assert config["full_loso"]["protocol_version"] == "full_nested_loso_v1"
    assert config["full_loso"]["outer_fold_count"] == 58
    assert config["full_loso"]["checkpoint_root"] == "outputs/checkpoints/full_loso"
    calibration = config["calibration_pilot"]
    assert calibration["pilot_outer_folds"] == [0, 30]
    assert calibration["primary_selection_metric"] == "participant_macro_brier"
    assert calibration["model_methods"]["linear_svm"] == ["SIGMOID", "ISOTONIC"]
    assert calibration["metric_clipping_epsilon"] == 1.0e-6
    assert calibration["ece_bins"] == 10
    soft_voting = config["soft_voting_pilot"]
    assert soft_voting["pilot_outer_folds"] == [0, 30]
    assert soft_voting["weight_grid_denominator"] == 10
    assert soft_voting["include_exact_uniform"] is True
    assert soft_voting["primary_selection_metric"] == "participant_macro_brier"
    assert soft_voting["full_calibration_run_signature"] == (
        "c6678e5b6ab78dd8e45126d2a4479e8b295603c6f56dc43e53453977e7cc6422"
    )
    bootstrap = config["soft_voting_bootstrap"]
    assert bootstrap["source_mode"] == "VERIFIED_FOLD_CHECKPOINT_METRICS"
    assert bootstrap["bootstrap_resamples"] == 20_000
    assert bootstrap["seed"] == 20_261_022
    assert bootstrap["confidence_level"] == 0.95
    assert bootstrap["ci_method"] == "percentile"
    audit = config["uncertainty_audit"]
    assert audit["primary_model"] == "calibrated_logistic_regression"
    assert audit["positive_class"] == "distracted_dual_task"
    assert audit["classification_threshold"] == 0.5

    temporal = config["temporal_pilot"]
    assert temporal["pilot_outer_folds"] == [0, 30]
    assert temporal["ewma_alphas"] == [0.20, 0.35, 0.50]
    assert temporal["distraction_thresholds"] == [0.55, 0.60, 0.65, 0.70]
    assert temporal["required_consecutive_windows"] == [3, 5, 8]
    assert temporal["uncertainty_policies"] == ["NONE", "SUPPRESS_ON_VOTE_DISAGREEMENT"]
    temporal_bootstrap = config["temporal_bootstrap"]
    assert temporal_bootstrap["protocol_version"] == (
        "paired_participant_temporal_bootstrap_v1"
    )
    assert temporal_bootstrap["bootstrap_resamples"] == 20_000
    assert temporal_bootstrap["seed"] == 20_261_023
    assert temporal_bootstrap["confidence_level"] == 0.95
    assert temporal_bootstrap["ci_method"] == "percentile"
    assert temporal_bootstrap["participant_metrics_sha256"] == (
        "7d08845f5e481911c8b9c83bd129dc404de2522f2ad4a247588410ed90ea8106"
    )
    replay = config["offline_replay"]
    assert replay["primary_model"] == "calibrated_logistic_regression"
    assert replay["positive_class"] == "distracted_dual_task"
    assert replay["classification_threshold"] == 0.5
    assert replay["window_seconds"] == 4.0
    assert replay["stride_seconds"] == 2.0
    assert replay["pilot_outer_folds"] == [0, 30]
    assert replay["analysis_mode_default"] is False
    assert len(audit["uncertainty_signals"]) == 4
    assert audit["coverage_levels"] == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert config["decision_support"]["thresholds_provisional"] is True
    assert config["quality_control"]["thresholds_provisional"] is True
    assert config["preprocessing"] == {
        "input_data": "dataset_preprocessed",
        "reference_mode": "common_average_reference",
        "sensitivity_reference_modes": ["none"],
        "additional_filtering": False,
        "signal_unit_after_mne": "V",
        "expected_channels": 64,
        "expected_sampling_rate": 128,
    }
    assert config["windowing"] == {
        "sampling_rate": 128,
        "window_length_seconds": 4,
        "window_step_seconds": 2,
        "window_length_samples": 512,
        "window_step_samples": 256,
        "allow_partial_windows": False,
        "edge_trim_seconds": 0,
        "reference_mode": "common_average_reference",
        "expected_channels": 64,
    }
    assert config["feature_extraction"] == {
        "feature_schema_version": 1,
        "method": "welch",
        "nperseg": 256,
        "noverlap": 128,
        "nfft": 256,
        "window": "hann",
        "detrend": "constant",
        "scaling": "density",
        "average": "mean",
        "total_power_band": [4, 30],
        "epsilon": 1.0e-30,
        "region_psd_aggregation": "mean_after_channel_psd",
        "extreme_ratio_absolute_threshold": 100.0,
    }
    assert config["window_exclusions"] == {
        "enabled": True,
        "policy": "paired_overlap_safe_near_zero_exclusion_v1",
        "manifest": "data/metadata/window_exclusions.csv",
        "source_invalid_count": 154,
        "total_excluded_window_count": 380,
        "expected_final_window_count": 81_152,
    }
    assert config["eda"]["bootstrap_iterations"] == 5000
    assert config["eda"]["bootstrap_seed"] == 20250715
    assert config["eda"]["difference_direction"] == (
        "distracted_dual_task_minus_attentive"
    )


def test_non_provisional_thresholds_are_rejected() -> None:
    """Doğrulanmamış eşiklerin nihai gibi işaretlenmesini engeller."""
    config = deepcopy(load_config())
    config["decision_support"]["thresholds_provisional"] = False
    with pytest.raises(ValueError, match="geçici"):
        validate_config(config)


def test_edge_trim_is_configurable_to_nonnegative_value() -> None:
    config = deepcopy(load_config())
    config["windowing"]["edge_trim_seconds"] = 1
    validate_config(config)


def test_non_provisional_qc_thresholds_are_rejected() -> None:
    """Doğrulanmamış QC eşiklerinin nihai gibi işaretlenmesini engeller."""
    config = deepcopy(load_config())
    config["quality_control"]["thresholds_provisional"] = False
    with pytest.raises(ValueError, match="QC eşikleri geçici"):
        validate_config(config)


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_offline_replay_invalid_threshold_is_rejected(threshold: float) -> None:
    settings = deepcopy(load_config()["offline_replay"])
    settings["classification_threshold"] = threshold
    with pytest.raises(ValueError, match="threshold"):
        validate_offline_replay_config(settings)


def test_offline_replay_unknown_primary_model_and_changed_fixed_threshold_are_rejected() -> None:
    settings = deepcopy(load_config()["offline_replay"])
    settings["primary_model"] = "unknown_model"
    with pytest.raises(ValueError, match="primary model"):
        validate_offline_replay_config(settings)
    settings = deepcopy(load_config()["offline_replay"])
    settings["classification_threshold"] = 0.6
    with pytest.raises(ValueError, match="sabit 0.5"):
        validate_offline_replay_config(settings)


@pytest.mark.parametrize(("window", "stride"), [(0.0, 2.0), (4.0, 0.0), (4.0, 5.0)])
def test_offline_replay_invalid_window_stride_is_rejected(window: float, stride: float) -> None:
    settings = deepcopy(load_config()["offline_replay"])
    settings["window_seconds"] = window
    settings["stride_seconds"] = stride
    with pytest.raises(ValueError, match="window/stride"):
        validate_offline_replay_config(settings)


def test_offline_replay_duplicate_fold_and_default_analysis_mode_are_rejected() -> None:
    settings = deepcopy(load_config()["offline_replay"])
    settings["pilot_outer_folds"] = [0, 0]
    with pytest.raises(ValueError, match="benzersiz"):
        validate_offline_replay_config(settings)
    settings = deepcopy(load_config()["offline_replay"])
    settings["analysis_mode_default"] = True
    with pytest.raises(ValueError, match="varsayılanı false"):
        validate_offline_replay_config(settings)


def test_offline_replay_missing_source_binding_is_rejected() -> None:
    settings = deepcopy(load_config()["offline_replay"])
    settings["full_temporal_complete_sha256"] = ""
    with pytest.raises(ValueError, match="boş olamaz"):
        validate_offline_replay_config(settings)
