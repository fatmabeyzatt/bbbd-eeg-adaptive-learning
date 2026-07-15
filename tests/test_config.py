"""Başlangıç yapılandırmasının kritik korumaları için birim testleri."""

from copy import deepcopy

import pytest

from bbbd_eeg.config import load_config, validate_config


def test_default_config_has_expected_core_values() -> None:
    """Varsayılan örnekleme, pencere ve geçici eşik ayarlarını doğrular."""
    config = load_config()
    assert config["sampling_rate"] == 128
    assert config["window_length_seconds"] == 4
    assert config["window_step_seconds"] == 2
    assert config["evaluation"]["group_column"] == "participant_key"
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


def test_non_provisional_thresholds_are_rejected() -> None:
    """Doğrulanmamış eşiklerin nihai gibi işaretlenmesini engeller."""
    config = deepcopy(load_config())
    config["decision_support"]["thresholds_provisional"] = False
    with pytest.raises(ValueError, match="geçici"):
        validate_config(config)


def test_non_provisional_qc_thresholds_are_rejected() -> None:
    """Doğrulanmamış QC eşiklerinin nihai gibi işaretlenmesini engeller."""
    config = deepcopy(load_config())
    config["quality_control"]["thresholds_provisional"] = False
    with pytest.raises(ValueError, match="QC eşikleri geçici"):
        validate_config(config)
