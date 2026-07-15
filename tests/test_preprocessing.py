"""Saf NumPy EEG referanslama işlevlerinin koruma testleri."""

from __future__ import annotations

import numpy as np
import pytest

from bbbd_eeg.preprocessing import (
    apply_common_average_reference,
    apply_reference,
)


def test_car_makes_channel_mean_zero_for_every_sample() -> None:
    data = np.arange(40, dtype=float).reshape(5, 8)
    referenced = apply_common_average_reference(data)
    np.testing.assert_allclose(referenced.mean(axis=0), 0.0, atol=1e-15)


def test_car_preserves_shape() -> None:
    data = np.ones((64, 512), dtype=float)
    assert apply_common_average_reference(data).shape == data.shape


def test_car_does_not_modify_input_in_place() -> None:
    data = np.arange(12, dtype=float).reshape(3, 4)
    original = data.copy()
    referenced = apply_common_average_reference(data)
    np.testing.assert_array_equal(data, original)
    assert referenced is not data


def test_none_mode_preserves_values_in_a_copy() -> None:
    data = np.arange(12, dtype=float).reshape(3, 4)
    unchanged = apply_reference(data, "none")
    np.testing.assert_array_equal(unchanged, data)
    assert unchanged is not data


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_rejected(invalid: float) -> None:
    data = np.ones((2, 3), dtype=float)
    data[0, 0] = invalid
    with pytest.raises(ValueError, match="NaN veya Inf"):
        apply_reference(data, "common_average_reference")


@pytest.mark.parametrize(
    "data",
    [np.array([1.0, 2.0]), np.zeros((2, 3, 4)), np.empty((0, 4))],
)
def test_wrong_or_empty_dimensions_are_rejected(data: np.ndarray) -> None:
    with pytest.raises(ValueError, match="iki boyutlu|boş olamaz"):
        apply_common_average_reference(data)


def test_unknown_reference_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Bilinmeyen reference_mode"):
        apply_reference(np.ones((2, 3)), "linked_mastoids")
