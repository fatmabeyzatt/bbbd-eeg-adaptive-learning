"""Welch PSD ve bölgesel EEG özelliklerinin bilimsel koruma testleri."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from bbbd_eeg.config import load_config
from bbbd_eeg.feature_extraction import (
    REGION_ORDER,
    aggregate_region_psd,
    compute_channel_welch_psd,
    extract_regional_features,
    feature_names,
    load_channel_regions,
)


CONFIG = load_config()
SETTINGS = CONFIG["feature_extraction"]
BANDS = CONFIG["frequency_bands"]
REGIONS = load_channel_regions("configs/channel_regions.yaml")
CHANNEL_NAMES = [name for region in REGION_ORDER for name in REGIONS[region]]


def synthetic_sine(frequency: float, amplitude: float = 1e-6) -> np.ndarray:
    time = np.arange(512) / 128.0
    phases = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    return np.array(
        [amplitude * np.sin(2.0 * np.pi * frequency * time + phase) for phase in phases]
    )


def extract(window: np.ndarray):
    return extract_regional_features(
        window, CHANNEL_NAMES, REGIONS, 128, SETTINGS, BANDS
    )


@pytest.mark.parametrize(
    ("frequency", "dominant"),
    [(6.0, "theta"), (10.0, "alpha"), (20.0, "beta")],
)
def test_sine_frequency_has_expected_dominant_band(frequency: float, dominant: str) -> None:
    result = extract(synthetic_sine(frequency))
    assert result.valid
    for region in REGION_ORDER:
        powers = {
            band: result.features[f"{region}_{band}_power"]
            for band in ("theta", "alpha", "beta")
        }
        assert max(powers, key=powers.get) == dominant


def test_doubling_amplitude_quadruples_absolute_power() -> None:
    base = extract(synthetic_sine(10.0, 1e-6))
    doubled = extract(synthetic_sine(10.0, 2e-6))
    ratio = doubled.features["frontal_alpha_power"] / base.features["frontal_alpha_power"]
    assert ratio == pytest.approx(4.0, rel=1e-6)


def test_relative_band_powers_sum_to_one() -> None:
    signal = synthetic_sine(6.0) + synthetic_sine(10.0) + synthetic_sine(20.0)
    result = extract(signal)
    for region in REGION_ORDER:
        relative_sum = sum(
            result.features[f"{region}_{band}_relative_power"]
            for band in ("theta", "alpha", "beta")
        )
        assert relative_sum == pytest.approx(1.0, abs=1e-10)


def test_white_noise_entropy_is_higher_than_pure_sine() -> None:
    rng = np.random.default_rng(42)
    noise = rng.normal(scale=1e-6, size=(64, 512))
    noise_result = extract(noise)
    sine_result = extract(synthetic_sine(10.0))
    assert (
        noise_result.features["frontal_spectral_entropy_4_30"]
        > sine_result.features["frontal_spectral_entropy_4_30"]
    )


def test_welch_psd_shape_resolution_and_unit() -> None:
    result = compute_channel_welch_psd(synthetic_sine(10.0), 128, SETTINGS)
    assert result.values.shape == (64, 129)
    assert result.frequencies_hz.shape == (129,)
    assert np.diff(result.frequencies_hz) == pytest.approx(0.5)
    assert result.unit == "V^2/Hz"


def test_exactly_65_finite_deterministic_features() -> None:
    result = extract(synthetic_sine(10.0))
    assert result.valid
    assert len(result.features) == 65
    assert list(result.features) == feature_names()
    assert len(feature_names()) == len(set(feature_names())) == 65
    assert np.isfinite(list(result.features.values())).all()
    assert result.absolute_power_unit == "V^2"


def test_input_is_not_modified() -> None:
    window = synthetic_sine(6.0)
    original = window.copy()
    extract(window)
    np.testing.assert_array_equal(window, original)


def test_flat_window_is_explicitly_invalid() -> None:
    result = extract(np.zeros((64, 512)))
    assert not result.valid
    assert result.features == {}
    assert result.invalid_reason.startswith("total_4_30_power_below_epsilon:")


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_input_is_rejected(bad_value: float) -> None:
    window = synthetic_sine(10.0)
    window[0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN veya Inf"):
        extract(window)


def test_missing_region_channel_is_rejected() -> None:
    with pytest.raises(ValueError, match="girdide eksik"):
        extract_regional_features(
            synthetic_sine(10.0)[:-1], CHANNEL_NAMES[:-1], REGIONS,
            128, SETTINGS, BANDS
        )


def test_channel_order_change_preserves_features_by_explicit_name_mapping() -> None:
    window = synthetic_sine(6.0) + 0.5 * synthetic_sine(20.0)
    baseline = extract(window)
    permutation = np.random.default_rng(7).permutation(64)
    shuffled = extract_regional_features(
        window[permutation],
        [CHANNEL_NAMES[index] for index in permutation],
        REGIONS,
        128,
        SETTINGS,
        BANDS,
    )
    assert list(shuffled.features) == list(baseline.features)
    np.testing.assert_allclose(
        list(shuffled.features.values()), list(baseline.features.values()), rtol=1e-12
    )


def test_region_aggregation_occurs_after_channel_psd_not_before() -> None:
    time = np.arange(512) / 128.0
    sine = 1e-6 * np.sin(2 * np.pi * 10.0 * time)
    opposite_channels = np.vstack([sine, -sine])
    assert np.max(np.abs(opposite_channels.mean(axis=0))) < 1e-20
    channel_psd = compute_channel_welch_psd(opposite_channels, 128, SETTINGS)
    regions = {region: ["F1", "F2"] for region in REGION_ORDER}
    regional = aggregate_region_psd(channel_psd.values, ["F1", "F2"], regions)
    alpha_bin = int(np.argmin(np.abs(channel_psd.frequencies_hz - 10.0)))
    assert regional["frontal"][alpha_bin] > 0


def test_invalid_welch_settings_are_rejected() -> None:
    settings = deepcopy(SETTINGS)
    settings["noverlap"] = settings["nperseg"]
    with pytest.raises(ValueError, match="noverlap"):
        compute_channel_welch_psd(synthetic_sine(10.0), 128, settings)
