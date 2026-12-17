"""Tests for site_calculation.site_response."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from site_calculation import site_response
from site_calculation.amplification import interpolate_frequencies
from site_calculation.site_response import (
    campbell_2009_damping,
    delta_kappa0,
    kuncar_2025_linear_site_factor,
    lf_hf_normalisation_factor,
    rix_2019_density,
    sh1d_transfer_function,
    sri_transfer_function,
)

FREQUENCIES = np.geomspace(0.1, 50.0, 103)

# A synthetic five-layer profile, with the half-space last.
THICKNESS = np.array([5.0, 15.0, 30.0, 50.0, 0.0])
VS = np.array([180.0, 300.0, 450.0, 700.0, 1000.0])
DENSITY = np.array([1800.0, 1900.0, 2000.0, 2100.0, 2300.0])
DAMPING = np.array([0.04, 0.03, 0.02, 0.01, 0.005])


@st.composite
def profiles(draw: st.DrawFn) -> tuple[np.ndarray, ...]:
    """Thickness, Vs, density and damping of 2 to 8 layers, in any Vs order."""
    n_layers = draw(st.integers(2, 8))
    return tuple(
        draw(hnp.arrays(np.float64, n_layers, elements=st.floats(low, high)))
        for low, high in ((0, 100), (100, 3000), (1500, 2800), (0, 0.2))
    )


def test_uniform_layer_over_half_space() -> None:
    """One damped layer gives 1 / |cos(k* H) + i (Z*_1 / Z*_R) sin(k* H)|."""
    thickness, vs, density, damping = 30.0, 250.0, 1900.0, 0.05
    complex_vs = vs * np.sqrt(np.sqrt(1 - 4 * damping**2) + 2j * damping)
    phase = 2 * np.pi * FREQUENCIES * thickness / complex_vs
    ratio = density * complex_vs / (2300.0 * 1000.0)
    expected = 1 / np.abs(np.cos(phase) + 1j * ratio * np.sin(phase))

    actual = sh1d_transfer_function(
        FREQUENCIES,
        np.array([thickness, 0.0]),
        np.array([vs, 1000.0]),
        np.array([density, 2300.0]),
        np.array([damping, 0.0]),
    )
    assert actual == pytest.approx(expected[np.newaxis], rel=1e-12)


@given(profile=profiles())
def test_sh1d_matches_propagator_matrices(profile: tuple[np.ndarray, ...]) -> None:
    """Displacement and stress propagated by 2x2 matrices give the same modulus."""
    thickness, vs, density, damping = profile
    complex_vs = vs * np.sqrt(np.sqrt(1 - 4 * damping**2) + 2j * damping)
    impedance = density * complex_vs
    # State: displacement, and stress over i omega. The surface is stress free.
    displacement, stress = np.ones_like(FREQUENCIES), np.zeros_like(FREQUENCIES)
    for h, v, z in zip(thickness[:-1], complex_vs, impedance):
        phase = 2 * np.pi * FREQUENCIES * h / v
        cos, i_sin = np.cos(phase), 1j * np.sin(phase)
        displacement, stress = (
            cos * displacement + i_sin / z * stress,
            z * i_sin * displacement + cos * stress,
        )
    expected = 1 / np.abs(displacement + stress / impedance[-1])

    assert sh1d_transfer_function(FREQUENCIES, *profile)[0] == pytest.approx(
        expected, rel=1e-9
    )


def test_sh1d_matches_pystrata() -> None:
    """Values from pystrata 0.6.1 for the synthetic profile.

    These are ``LinearElasticCalculator.calc_accel_tf`` between outcrops
    at the half-space and the surface, with unit weight ``density * g``.
    """
    frequencies = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0])
    expected = [
        1.111849446113885,
        1.537157261153577,
        2.3799041646334564,
        2.3360279978789977,
        2.583199588171019,
        1.289969880829912,
    ]
    actual = sh1d_transfer_function(frequencies, THICKNESS, VS, DENSITY, DAMPING)
    assert actual[0] == pytest.approx(expected, rel=1e-12)


@given(profile=profiles(), data=st.data())
def test_sri_matches_definition(
    profile: tuple[np.ndarray, ...], data: st.DataObject
) -> None:
    """Averages to a quarter-wavelength depth give the same amplification."""
    thickness, vs, density, _ = profile
    depth = data.draw(st.floats(1.0, 2 * thickness[:-1].sum() + 1.0))
    top = np.concatenate([[0.0], np.cumsum(thickness[:-1])])
    above = np.clip(depth - top, 0, np.append(thickness[:-1], np.inf))
    travel_time = np.sum(above / vs)
    mean_density = np.sum(above * density) / depth
    mean_vs = depth / travel_time
    frequency = 1 / (4 * travel_time)
    kappa0 = 0.01
    expected = np.sqrt(density[-1] * vs[-1] / (mean_density * mean_vs)) * np.exp(
        -np.pi * frequency * kappa0
    )

    actual = sri_transfer_function(
        np.array([frequency]), thickness, vs, density, kappa0
    )
    assert actual[0, 0] == pytest.approx(expected, rel=1e-10)


def test_uniform_profile_is_unity() -> None:
    """Undamped layers identical to the half-space do not amplify."""
    vs, density = np.full(5, 500.0), np.full(5, 2000.0)
    for transfer_function in (
        sh1d_transfer_function(FREQUENCIES, THICKNESS, vs, density, np.zeros(5)),
        sri_transfer_function(FREQUENCIES, THICKNESS, vs, density),
    ):
        assert transfer_function == pytest.approx(1.0, rel=1e-12)


def test_uniform_profile_decays_by_delta_kappa0() -> None:
    """In a uniform damped profile SH1D attenuates by delta kappa0, as SRI does."""
    profile = THICKNESS, np.full(5, 500.0), np.full(5, 2000.0)
    damping = np.full(5, 0.01)
    assert sh1d_transfer_function(FREQUENCIES, *profile, damping) == pytest.approx(
        sri_transfer_function(
            FREQUENCIES, *profile, delta_kappa0(*profile[:2], damping)
        ),
        rel=1e-3,
    )


def test_splitting_layers_changes_nothing() -> None:
    """Three sublayers per layer give the same transfer functions."""
    thickness = np.repeat(THICKNESS / 3, 3)
    vs, density, damping = (np.repeat(x, 3) for x in (VS, DENSITY, DAMPING))
    assert sh1d_transfer_function(
        FREQUENCIES, thickness, vs, density, damping
    ) == pytest.approx(
        sh1d_transfer_function(FREQUENCIES, THICKNESS, VS, DENSITY, DAMPING), rel=1e-12
    )
    assert sri_transfer_function(
        FREQUENCIES, thickness, vs, density, 0.01
    ) == pytest.approx(
        sri_transfer_function(FREQUENCIES, THICKNESS, VS, DENSITY, 0.01), rel=1e-12
    )


def test_zero_frequency_is_unity() -> None:
    """Static motion is not amplified, so rfftfreq grids work."""
    frequencies = np.array([0.0])
    assert sh1d_transfer_function(frequencies, THICKNESS, VS, DENSITY, DAMPING) == 1.0
    assert sri_transfer_function(frequencies, THICKNESS, VS, DENSITY, 0.01) == 1.0


def test_stations_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch split into chunks gives each station's own result, in order."""
    # Chunks of 8, 8 and 4 stations.
    monkeypatch.setattr(site_response, "_CHUNK_VALUES", 8 * FREQUENCIES.size)
    vs = VS * np.linspace(0.5, 1.5, 20)[:, np.newaxis]
    kappa0 = np.linspace(0.0, 0.02, 20)
    sh1d = sh1d_transfer_function(FREQUENCIES, THICKNESS, vs, DENSITY, DAMPING)
    sri = sri_transfer_function(FREQUENCIES, THICKNESS, vs, DENSITY, kappa0)
    assert sh1d.shape == sri.shape == (20, FREQUENCIES.size)
    for i in (0, 7, 8, 19):
        assert sh1d[[i]] == pytest.approx(
            sh1d_transfer_function(FREQUENCIES, THICKNESS, vs[i], DENSITY, DAMPING),
            rel=1e-12,
        )
        assert sri[[i]] == pytest.approx(
            sri_transfer_function(FREQUENCIES, THICKNESS, vs[i], DENSITY, kappa0[i]),
            rel=1e-12,
        )


def test_interpolates_from_coarse_grid() -> None:
    """A coarse log-spaced grid resolves the resonances of a 100 m column."""
    coarse = np.geomspace(0.01, 100.0, 1000)
    fft_frequencies = np.fft.rfftfreq(4096, 0.005)
    profile = THICKNESS, VS, DENSITY, DAMPING
    interpolated = interpolate_frequencies(
        coarse, fft_frequencies, sh1d_transfer_function(coarse, *profile)
    )
    assert interpolated == pytest.approx(
        sh1d_transfer_function(fft_frequencies, *profile), rel=0.01
    )


def test_correlations() -> None:
    """Hand-computed values at 500 m/s.

    The damping gives the 0.00953 s of Kuncar et al. (2025), page 1297,
    for 100 m of 500 m/s material.
    """
    vs = np.array([500.0, 500.0])
    damping = campbell_2009_damping(vs)
    assert damping == pytest.approx(1 / (2 * 20.97))
    assert rix_2019_density(vs) == pytest.approx(2141.48, rel=1e-5)
    assert delta_kappa0(np.array([100.0, 0.0]), vs, damping) == pytest.approx(
        0.00953, abs=1e-5
    )


def site_factor(vs_sim: np.ndarray) -> np.ndarray:
    """Site factor of the synthetic profile for a simulation profile."""
    return kuncar_2025_linear_site_factor(
        FREQUENCIES,
        thickness=THICKNESS,
        vs=VS,
        density=DENSITY,
        damping=DAMPING,
        thickness_sim=THICKNESS,
        vs_sim=vs_sim,
        density_sim=DENSITY,
        delta_kappa0_sim=0.01,
    )


def test_linear_site_factor() -> None:
    """The site factor is SH1D of the site over SRI of the simulation."""
    vs_sim = np.array([500.0, 500.0, 500.0, 500.0, 1000.0])
    expected = sh1d_transfer_function(
        FREQUENCIES, THICKNESS, VS, DENSITY, DAMPING
    ) / sri_transfer_function(FREQUENCIES, THICKNESS, vs_sim, DENSITY, 0.01)
    assert site_factor(vs_sim) == pytest.approx(expected)


def test_linear_site_factor_needs_common_half_space() -> None:
    """Profiles ending in different half-spaces raise ValueError."""
    with pytest.raises(ValueError, match="same half-space"):
        site_factor(np.full(5, 500.0))


def normalisation_factor(vs_lf: np.ndarray, density_lf: np.ndarray) -> np.ndarray:
    """Normalisation factor of an LF profile against the synthetic profile."""
    return lf_hf_normalisation_factor(
        FREQUENCIES,
        thickness_lf=THICKNESS,
        vs_lf=vs_lf,
        density_lf=density_lf,
        thickness_hf=THICKNESS,
        vs_hf=VS,
        density_hf=DENSITY,
    )


def test_normalisation_factor() -> None:
    """The factor is 1 for equal profiles, and the root impedance ratio at high f."""
    np.testing.assert_array_equal(normalisation_factor(VS, DENSITY), 1.0)
    vs_lf = np.append(VS[:-1] / 4, VS[-1])
    # A quarter wavelength at 50 Hz is inside the top layer of both profiles.
    assert normalisation_factor(vs_lf, DENSITY)[0, -1] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("vs_lf", "density_lf"), [(VS * 1.1, DENSITY), (VS, DENSITY * 1.1)]
)
def test_normalisation_factor_needs_common_half_space(
    vs_lf: np.ndarray, density_lf: np.ndarray
) -> None:
    """Profiles ending in different half-spaces raise ValueError."""
    with pytest.raises(ValueError, match="same half-space"):
        normalisation_factor(vs_lf, density_lf)


@pytest.mark.parametrize(
    ("name", "bad_value"),
    [
        ("frequencies", -1.0),
        ("frequencies", np.inf),
        ("thickness", -1.0),
        ("thickness", np.nan),
        ("vs", 0.0),
        ("vs", np.nan),
        ("density", 0.0),
        ("density", np.inf),
        ("damping", -0.01),
        ("damping", 0.5),
    ],
)
def test_invalid_input(name: str, bad_value: float) -> None:
    """Values outside the physical range raise ValueError naming the input."""
    inputs = {
        "frequencies": FREQUENCIES.copy(),
        "thickness": THICKNESS.copy(),
        "vs": VS.copy(),
        "density": DENSITY.copy(),
        "damping": DAMPING.copy(),
    }
    inputs[name][0] = bad_value
    with pytest.raises(ValueError, match=name):
        sh1d_transfer_function(**inputs)


@pytest.mark.parametrize("kappa0", [-0.01, np.nan])
def test_invalid_kappa0(kappa0: float) -> None:
    """A negative or NaN kappa0 raises ValueError."""
    with pytest.raises(ValueError, match="kappa0"):
        sri_transfer_function(FREQUENCIES, THICKNESS, VS, DENSITY, kappa0)


@pytest.mark.parametrize("shape", [(1, 1, 5), (1, 0)])
def test_invalid_profile_shape(shape: tuple[int, ...]) -> None:
    """Profiles with a third dimension or no layers raise ValueError."""
    profile = np.ones(shape)
    with pytest.raises(ValueError, match="n_stations, n_layers"):
        sh1d_transfer_function(FREQUENCIES, profile, profile, profile, profile / 10)


def test_invalid_frequency_shape() -> None:
    """Two-dimensional frequencies raise ValueError."""
    with pytest.raises(ValueError, match="one-dimensional"):
        sri_transfer_function(FREQUENCIES[np.newaxis], THICKNESS, VS, DENSITY)
