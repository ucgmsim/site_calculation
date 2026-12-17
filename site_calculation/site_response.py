"""1D site response of layered soil profiles.

Building blocks for Method 4 of Kuncar et al. (2025) [0]_, which replaces
the site response a simulation already contains with the 1D SH response of
the actual soil profile at the site.

Profiles are arrays of shape ``(n_stations, n_layers)``, or
``(n_layers,)`` for layers that every station shares, such as a common
depth grid. Layers run from the surface down. The last layer is the
elastic half-space, whose thickness is ignored. Thickness is in m, Vs in
m/s, and damping is a fraction. Only density ratios within a profile
matter, so density can be in any unit. Transfer functions have shape
``(n_stations, n_frequencies)``, with one row if every input is shared.

`sh1d_transfer_function` and `kuncar_2025_linear_site_factor` are slow at
every FFT frequency. Evaluate them on a log-spaced grid that starts well
below the fundamental frequency, then use `interpolate_frequencies`.
Resonances are about ``1 / (2 sum(H / Vs))`` Hz apart, and the grid spacing
must be small compared with that. For synthetic columns up to 200 m deep,
1000 points over 0.01-100 Hz were within 1.5% of direct evaluation.

The nonlinear term of Method 4 (equation 14 of [0]_) is the amplification
from an existing model relative to its zero-PGA limit::

    bayless_abrahamson_2018(vs30, vs30_sim, pga)
    / bayless_abrahamson_2018(vs30, vs30_sim, np.zeros_like(pga))

References
----------
.. [0] Kuncar F, Bradley BA, de la Torre CA, Rodriguez-Marek A, Zhu C,
   Lee RL. Methods to account for shallow site effects in hybrid
   broadband ground-motion simulations. Earthquake Spectra.
   2025;41(2):1272-1313.
"""

import numpy as np

from site_calculation.amplification import (
    AmplificationArray,
    FrequencyArray,
    ValueArray,
)

ProfileArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
"""Layer properties, ``(n_stations, n_layers)`` or ``(n_layers,)``."""
BatchedProfileArray = np.ndarray[tuple[int, int], np.dtype[np.float64]]
"""Layer properties, always ``(n_stations, n_layers)``."""

# Gravity (m/s^2) used to convert unit weight to density.
_GRAVITY = 9.81

# Stations times frequencies per pass of the SH1D recursion. This keeps its
# working arrays in cache and to about 2 MB, or one station if that is larger.
# With 8 threads at 1000 frequencies, 4000 and 32000 took 1.6 and 1.8 times as
# long as 12000.
_CHUNK_VALUES = 12_000


def _validate_frequencies(frequencies: FrequencyArray) -> FrequencyArray:
    """Check frequencies and convert them to float64.

    Parameters
    ----------
    frequencies : FrequencyArray
        Frequencies (Hz).

    Returns
    -------
    FrequencyArray
        The frequencies as float64.
    """
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.ndim != 1:
        raise ValueError("frequencies must be one-dimensional.")
    if not np.all((frequencies >= 0) & (frequencies < np.inf)):
        raise ValueError("frequencies must be non-negative and finite.")
    return frequencies


def _validate_profile(
    thickness: ProfileArray,
    vs: ProfileArray,
    density: ProfileArray | float = 1.0,
    damping: ProfileArray | float = 0.0,
) -> tuple[BatchedProfileArray, ...]:
    """Check a profile and broadcast it to ``(n_stations, n_layers)`` float64.

    The half-space thickness is not checked, because nothing reads it.

    Parameters
    ----------
    thickness : ProfileArray
        Layer thickness (m).
    vs : ProfileArray
        Shear-wave velocity (m/s).
    density : ProfileArray | float
        Density, in any unit.
    damping : ProfileArray | float
        Damping ratio, as a fraction.

    Returns
    -------
    tuple[BatchedProfileArray, ...]
        Thickness, Vs, density and damping.
    """
    thickness, vs, density, damping = np.broadcast_arrays(
        *(
            np.atleast_2d(np.asarray(values, dtype=np.float64))
            for values in (thickness, vs, density, damping)
        )
    )
    if vs.ndim != 2 or vs.shape[1] == 0:
        raise ValueError("profiles must have shape (n_stations, n_layers).")
    if not np.all((thickness[:, :-1] >= 0) & (thickness[:, :-1] < np.inf)):
        raise ValueError("thickness must be non-negative and finite.")
    if not np.all((vs > 0) & (vs < np.inf)):
        raise ValueError("vs must be strictly positive and finite.")
    if not np.all((density > 0) & (density < np.inf)):
        raise ValueError("density must be strictly positive and finite.")
    if not np.all((damping >= 0) & (damping < 0.5)):
        raise ValueError("damping must be in the range [0, 0.5).")
    return thickness, vs, density, damping


def _same_half_space(first: ProfileArray, second: ProfileArray) -> bool:
    """Whether a layer property matches in the half-spaces of two profiles.

    Parameters
    ----------
    first : ProfileArray
        Layer property of one profile.
    second : ProfileArray
        The same property of the other profile.

    Returns
    -------
    bool
        True if the last layers agree for every station.
    """
    return np.allclose(
        np.asarray(first)[..., -1], np.asarray(second)[..., -1], rtol=1e-6, atol=0
    )


def rix_2019_density(vs: ProfileArray) -> ProfileArray:
    """Soil density from the Rix et al. (2019) unit weight correlation [0]_.

    Kuncar et al. (2025) use it for the actual profile in Method 4. The
    correlation is ``unit weight (kN/m^3) = 7.83 log10(Vs) - 0.125``.

    Parameters
    ----------
    vs : ProfileArray
        Shear-wave velocity (m/s), of any shape.

    Returns
    -------
    ProfileArray
        Density (kg/m^3), with the shape of ``vs``.

    References
    ----------
    .. [0] Rix GJ, Wainaina N, Ebrahimi A, et al. Manual on subsurface
       investigations. NCHRP Web-only Document 258. 2019. Section 9.4.1.
    """
    return (7.83 * np.log10(vs) - 0.125) * 1000 / _GRAVITY


def campbell_2009_damping(vs: ProfileArray) -> ProfileArray:
    """Small-strain damping from Model 1 of Campbell (2009) [0]_.

    The quality factor is ``Q = 7.17 + 0.0276 Vs``, and the damping
    ratio is ``D_min = 1 / (2 Q)``.

    Parameters
    ----------
    vs : ProfileArray
        Shear-wave velocity (m/s), of any shape.

    Returns
    -------
    ProfileArray
        Damping ratio, as a fraction, with the shape of ``vs``.

    References
    ----------
    .. [0] Campbell KW. Estimates of shear-wave Q and kappa0 for
       unconsolidated and semiconsolidated sediments in eastern North
       America. Bulletin of the Seismological Society of America.
       2009;99(4):2365-2392. doi:10.1785/0120080116
    """
    return 1 / (2 * (7.17 + 0.0276 * np.asarray(vs, dtype=np.float64)))


def delta_kappa0(
    thickness: ProfileArray, vs: ProfileArray, damping: ProfileArray
) -> ValueArray:
    """Site attenuation of the layers above the half-space.

    Equation 15 of Kuncar et al. (2025), ``sum(H / (Q Vs))`` with
    ``Q = 1 / (2 D_min)``.

    Parameters
    ----------
    thickness : ProfileArray
        Layer thickness (m).
    vs : ProfileArray
        Shear-wave velocity (m/s).
    damping : ProfileArray
        Damping ratio, as a fraction.

    Returns
    -------
    ValueArray
        Delta kappa0 (s) for each station.

    Raises
    ------
    ValueError
        If the shapes do not match, or any value is NaN or outside its
        physical range.
    """
    thickness, vs, _, damping = _validate_profile(thickness, vs, damping=damping)
    return np.sum(2 * damping[:, :-1] * thickness[:, :-1] / vs[:, :-1], axis=1)


def sh1d_transfer_function(
    frequencies: FrequencyArray,
    thickness: ProfileArray,
    vs: ProfileArray,
    density: ProfileArray,
    damping: ProfileArray,
) -> AmplificationArray:
    """Linear 1D SH transfer function from the half-space to the surface.

    The modulus of the outcrop-to-outcrop transfer function for
    vertically incident SH waves in damped, linear-elastic layers
    (Approach C of Kuncar et al. (2025), and the numerator of equation 13).
    The layer recursion is from [0]_ and the complex shear modulus,
    ``G (sqrt(1 - 4 D^2) + 2i D)``, is from [1]_.

    Parameters
    ----------
    frequencies : FrequencyArray
        Frequencies (Hz), in any order. The transfer function is 1 at 0 Hz.
    thickness : ProfileArray
        Layer thickness (m).
    vs : ProfileArray
        Shear-wave velocity (m/s).
    density : ProfileArray
        Density, in any unit.
    damping : ProfileArray
        Damping ratio, as a fraction below 0.5.

    Returns
    -------
    AmplificationArray
        Transfer function modulus, shape ``(n_stations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the shapes do not match, or any value is NaN or outside its
        physical range.

    See Also
    --------
    site_calculation.amplification.interpolate_frequencies : Get FFT frequencies from a coarse grid.
    campbell_2009_damping : Damping from Vs.
    rix_2019_density : Density from Vs.

    References
    ----------
    .. [0] Kramer SL. Geotechnical Earthquake Engineering. Prentice Hall.
       1996. Section 7.2.1.
    .. [1] Dormieux L, Canou J. Determination of dynamic characteristics of
       a soil based on a cyclic pressuremeter test. Pressuremeters: Third
       International Symposium. 1990:159-168. doi:10.1680/p3is.15562.0015
    """
    omega = 2 * np.pi * _validate_frequencies(frequencies)
    thickness, vs, density, damping = _validate_profile(thickness, vs, density, damping)

    complex_vs = vs * np.sqrt(np.sqrt(1 - 4 * damping**2) + 2j * damping)
    impedance = density * complex_vs
    impedance_ratio = impedance[:, :-1] / impedance[:, 1:]
    # Log of exp(-2i k* H), the two-way propagation through a layer, per unit
    # angular frequency. Its real part is never positive.
    two_way = -2j * thickness[:, :-1] / complex_vs[:, :-1]

    transfer_function = np.empty((len(vs), len(omega)))
    chunk_size = max(1, _CHUNK_VALUES // max(1, len(omega)))
    for start in range(0, len(vs), chunk_size):
        chunk = slice(start, start + chunk_size)
        # Up-going and down-going wave amplitudes at the top of each layer,
        # equal at the free surface. exp(i k* H) is factored out of every
        # layer, because it grows with depth and could overflow.
        up = down = 1.0
        for exponent, ratio in zip(
            two_way[chunk].T[..., np.newaxis], impedance_ratio[chunk].T[..., np.newaxis]
        ):
            propagated = down * np.exp(exponent * omega)
            displacement = up + propagated
            stress = ratio * (up - propagated)
            up = (displacement + stress) / 2
            down = (displacement - stress) / 2
        # Outcrop motion is twice the up-going wave, so the transfer function
        # is 1 / up in the half-space, with the moduli of exp(i k* H) put back.
        decay = two_way[chunk].real.sum(axis=1, keepdims=True) / 2
        transfer_function[chunk] = np.exp(decay * omega) / np.abs(up)
    return transfer_function


def sri_transfer_function(
    frequencies: FrequencyArray,
    thickness: ProfileArray,
    vs: ProfileArray,
    density: ProfileArray,
    kappa0: ValueArray | float = 0.0,
) -> AmplificationArray:
    """Square-root-impedance (quarter-wavelength) transfer function.

    Equation 1 of Kuncar et al. (2025),
    ``sqrt(rho_R Vs_R / (rho Vs)) * exp(-pi f kappa0)``. The reference
    condition ``R`` is the half-space, and ``rho`` and ``Vs`` are averages
    down to a quarter wavelength: ``rho`` over depth, ``Vs`` over travel
    time.

    Parameters
    ----------
    frequencies : FrequencyArray
        Frequencies (Hz), in any order. The transfer function is 1 at 0 Hz.
    thickness : ProfileArray
        Layer thickness (m).
    vs : ProfileArray
        Shear-wave velocity (m/s).
    density : ProfileArray
        Density, in any unit.
    kappa0 : ValueArray | float
        Site attenuation (s), one value per station or one for all. Use
        delta kappa0 for the attenuation above the half-space only.

    Returns
    -------
    AmplificationArray
        Transfer function, shape ``(n_stations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the shapes do not match, or any value is NaN or outside its
        physical range.

    See Also
    --------
    delta_kappa0 : Attenuation of the layers above the half-space.
    """
    frequencies = _validate_frequencies(frequencies)
    thickness, vs, density, _ = _validate_profile(thickness, vs, density)
    kappa0 = np.broadcast_to(kappa0, len(vs))
    if not np.all((kappa0 >= 0) & (kappa0 < np.inf)):
        raise ValueError("kappa0 must be non-negative and finite.")

    # The quarter-wavelength depth z is where the travel time from the surface
    # reaches t = 1 / (4 f). There Vs = z / t, and rho is the mass per unit
    # area m over z, so rho Vs = m / t: the mean impedance over travel time.
    # Its integral is piecewise linear in t, so there is no need to solve for z.
    impedance = density * vs
    reference = impedance[:, -1]
    # Travel time and excess impedance (over the half-space) integrated
    # over travel time, at the top of each layer.
    layer_time = thickness[:, :-1] / vs[:, :-1]
    travel_time = np.zeros_like(impedance)
    np.cumsum(layer_time, axis=1, out=travel_time[:, 1:])
    excess = np.zeros_like(impedance)
    np.cumsum(
        (impedance[:, :-1] - reference[:, np.newaxis]) * layer_time,
        axis=1,
        out=excess[:, 1:],
    )
    with np.errstate(divide="ignore"):
        quarter_period = 1 / (4 * frequencies)

    transfer_function = np.empty((len(vs), len(frequencies)))
    for i, out in enumerate(transfer_function):
        # np.interp holds the last value below the top of the half-space,
        # where the excess impedance is zero.
        mean_impedance = reference[i] + 4 * frequencies * np.interp(
            quarter_period, travel_time[i], excess[i]
        )
        out[:] = np.sqrt(reference[i] / mean_impedance) * np.exp(
            -np.pi * kappa0[i] * frequencies
        )
    return transfer_function


def kuncar_2025_linear_site_factor(
    frequencies: FrequencyArray,
    *,
    thickness: ProfileArray,
    vs: ProfileArray,
    density: ProfileArray,
    damping: ProfileArray,
    thickness_sim: ProfileArray,
    vs_sim: ProfileArray,
    density_sim: ProfileArray,
    delta_kappa0_sim: ValueArray | float,
) -> AmplificationArray:
    """Linear site factor of Method 4 of Kuncar et al. (2025).

    Equation 13: `sh1d_transfer_function` of the actual profile over
    `sri_transfer_function` of the simulation profile. Both profiles must
    end in the same half-space.

    Parameters
    ----------
    frequencies : FrequencyArray
        Frequencies (Hz), in any order. The factor is 1 at 0 Hz.
    thickness : ProfileArray
        Layer thickness (m) of the actual profile.
    vs : ProfileArray
        Shear-wave velocity (m/s) of the actual profile.
    density : ProfileArray
        Density of the actual profile, in any unit.
    damping : ProfileArray
        Damping ratio of the actual profile, as a fraction below 0.5.
    thickness_sim : ProfileArray
        Layer thickness (m) of the simulation profile.
    vs_sim : ProfileArray
        Shear-wave velocity (m/s) of the simulation profile.
    density_sim : ProfileArray
        Density of the simulation profile, in any unit. The half-space
        density may differ from the actual profile's, because each
        transfer function only uses density ratios within its profile.
    delta_kappa0_sim : ValueArray | float
        Site attenuation (s) of the simulation above the half-space, one
        value per station or one for all.

    Returns
    -------
    AmplificationArray
        Site factor, shape ``(n_stations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the half-space Vs of the two profiles differ, or an input is
        invalid for either transfer function.

    See Also
    --------
    site_calculation.amplification.interpolate_frequencies : Get FFT frequencies from a coarse grid.
    delta_kappa0 : Site attenuation above the half-space (equation 15).
    """
    if not _same_half_space(vs, vs_sim):
        raise ValueError("vs and vs_sim must have the same half-space Vs.")
    return sh1d_transfer_function(
        frequencies, thickness, vs, density, damping
    ) / sri_transfer_function(
        frequencies, thickness_sim, vs_sim, density_sim, delta_kappa0_sim
    )


def lf_hf_normalisation_factor(
    frequencies: FrequencyArray,
    *,
    thickness_lf: ProfileArray,
    vs_lf: ProfileArray,
    density_lf: ProfileArray,
    thickness_hf: ProfileArray,
    vs_hf: ProfileArray,
    density_hf: ProfileArray,
) -> AmplificationArray:
    """Impedance amplification of the LF profile over that of the HF profile.

    The low-frequency (LF) and high-frequency (HF) parts of a hybrid
    simulation use different velocity profiles. This factor is the ratio
    of their square-root-impedance amplifications, without attenuation.
    Multiplying the HF spectrum by it gives both parts the LF profile's
    impedance amplification.

    Use the full profiles, not profiles truncated at the half-space of the
    site factor. Both must end in the same half-space, so append one to
    each if they do not.

    Parameters
    ----------
    frequencies : FrequencyArray
        Frequencies (Hz), in any order. The factor is 1 at 0 Hz.
    thickness_lf : ProfileArray
        Layer thickness (m) of the LF profile.
    vs_lf : ProfileArray
        Shear-wave velocity (m/s) of the LF profile.
    density_lf : ProfileArray
        Density of the LF profile, in the unit of ``density_hf``.
    thickness_hf : ProfileArray
        Layer thickness (m) of the HF profile.
    vs_hf : ProfileArray
        Shear-wave velocity (m/s) of the HF profile.
    density_hf : ProfileArray
        Density of the HF profile, in the unit of ``density_lf``.

    Returns
    -------
    AmplificationArray
        Normalisation factor, shape ``(n_stations, n_frequencies)``.

    Raises
    ------
    ValueError
        If the half-space Vs or density of the two profiles differ, or an
        input is invalid for `sri_transfer_function`.
    """
    if not (
        _same_half_space(vs_lf, vs_hf) and _same_half_space(density_lf, density_hf)
    ):
        raise ValueError("The LF and HF profiles must have the same half-space.")
    return sri_transfer_function(
        frequencies, thickness_lf, vs_lf, density_lf
    ) / sri_transfer_function(frequencies, thickness_hf, vs_hf, density_hf)
