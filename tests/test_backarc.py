"""Tests for site_calculation.backarc."""

import numpy as np
import pytest

from site_calculation.amplification import interpolate_frequencies
from site_calculation.backarc import (
    ABRAHAMSON_2016_BACKARC_FREQUENCIES,
    BackarcModel,
    abrahamson_2016_backarc,
)


def factor_at(model: BackarcModel, distance_km: float, period: float) -> float:
    """The factor for one station at the tabulated period ``period``."""
    (index,) = np.flatnonzero(
        np.isclose(ABRAHAMSON_2016_BACKARC_FREQUENCIES, 1 / period)
    )
    return abrahamson_2016_backarc(model, np.array([distance_km]))[0, index]


def test_frequencies() -> None:
    """The grid is the 22 tabulated periods, 0.02-10 s, ascending in f."""
    assert ABRAHAMSON_2016_BACKARC_FREQUENCIES.dtype == np.float64
    assert ABRAHAMSON_2016_BACKARC_FREQUENCIES.shape == (22,)
    assert np.all(np.diff(ABRAHAMSON_2016_BACKARC_FREQUENCIES) > 0)
    assert ABRAHAMSON_2016_BACKARC_FREQUENCIES[0] == pytest.approx(0.1)
    assert ABRAHAMSON_2016_BACKARC_FREQUENCIES[-1] == pytest.approx(50.0)


# Expected values are exp(a + b * ln(max(R, R_min) / 40)) with a, b
# from Table 3 of Abrahamson et al. (2016) at the given period.
@pytest.mark.parametrize(
    ("model", "distance_km", "period", "expected"),
    [
        # theta7 = 0.1746, theta8 = -0.34
        (BackarcModel.A16_SLAB, 150.0, 1.0, 0.7597263429622723),
        # theta7 = 1.3997, theta8 = -1.8; 50 km floored to 85 km
        (BackarcModel.A16_SLAB, 50.0, 0.1, 1.0438447335245673),
        # theta7 = -0.4828, theta8 = 0.3
        (BackarcModel.A16_SLAB, 300.0, 10.0, 1.1293823678387647),
        # theta15 = 0.9969, theta16 = -1.0
        (BackarcModel.A16_INTERFACE, 200.0, 0.02, 0.5419736405297478),
        # theta15 = 0.662, theta16 = -0.62; 30 km floored to 100 km
        (BackarcModel.A16_INTERFACE, 30.0, 0.5, 1.098449616690417),
        # theta15 = 0.3, theta16 = 0
        (BackarcModel.A16_INTERFACE, 500.0, 3.0, 1.3498588075760032),
    ],
)
def test_hand_computed(
    model: BackarcModel, distance_km: float, period: float, expected: float
) -> None:
    """Factors match values computed by hand from the coefficients."""
    assert factor_at(model, distance_km, period) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("model", "min_distance"),
    [(BackarcModel.A16_SLAB, 85.0), (BackarcModel.A16_INTERFACE, 100.0)],
)
def test_distance_floor(model: BackarcModel, min_distance: float) -> None:
    """Distances below the floor give the factor at the floor; above it, they differ."""
    factors = abrahamson_2016_backarc(
        model, np.array([1.0, min_distance - 1, min_distance, min_distance + 1])
    )
    np.testing.assert_array_equal(factors[0], factors[2])
    np.testing.assert_array_equal(factors[1], factors[2])
    assert not np.allclose(factors[2], factors[3])


def test_shape_dtype_and_interpolation() -> None:
    """Output is (n_stations, n_freqs) float64 and feeds interpolate_frequencies."""
    factors = abrahamson_2016_backarc(
        BackarcModel.A16_INTERFACE, np.array([120.0, 250.0, 400.0])
    )
    assert factors.shape == (3, ABRAHAMSON_2016_BACKARC_FREQUENCIES.size)
    assert factors.dtype == np.float64
    fft_freqs = np.fft.rfftfreq(4096, 0.005)
    interpolated = interpolate_frequencies(
        ABRAHAMSON_2016_BACKARC_FREQUENCIES, fft_freqs, factors
    )
    assert interpolated.shape == (3, fft_freqs.size)
    # Clamped to the endpoints outside 0.1-50 Hz.
    np.testing.assert_array_equal(interpolated[:, 0], factors[:, 0])
    np.testing.assert_array_equal(interpolated[:, -1], factors[:, -1])


@pytest.mark.parametrize(
    ("distance_km", "match"),
    [
        (np.array([100.0, 0.0]), "strictly positive"),
        (np.array([-5.0]), "strictly positive"),
        (np.array([np.nan]), "strictly positive"),
        (np.array([[100.0]]), "one-dimensional"),
    ],
)
def test_invalid_distance(distance_km: np.ndarray, match: str) -> None:
    """Non-positive, NaN and non-1-D distances raise ValueError."""
    with pytest.raises(ValueError, match=match):
        abrahamson_2016_backarc(BackarcModel.A16_SLAB, distance_km)


def test_invalid_model() -> None:
    """An unknown model raises ValueError."""
    with pytest.raises(ValueError, match="not a valid BackarcModel"):
        abrahamson_2016_backarc("bogus", np.array([100.0]))  # ty: ignore[invalid-argument-type]
