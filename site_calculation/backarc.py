"""Back-arc attenuation factors for simulated sites in the back-arc."""

from enum import StrEnum

import numpy as np

from site_calculation.amplification import (
    AmplificationArray,
    FrequencyArray,
    ValueArray,
)


class BackarcModel(StrEnum):
    """Back-arc models for `abrahamson_2016_backarc`."""

    A16_SLAB = "a16_slab"
    """Intraslab earthquakes; distance is hypocentral distance."""
    A16_INTERFACE = "a16_interface"
    """Interface earthquakes; distance is rupture distance."""


# Abrahamson et al. (2016), Table 3, as tabulated in OpenQuake's
# openquake/hazardlib/gsim/abrahamson_2015.py (AbrahamsonEtAl2015SInter.COEFFS).
# The PGA row is identical to the 0.02 s row, so it is omitted.
# Columns: period (s), theta7, theta8, theta15, theta16.
_A16_COEFFICIENTS = np.array(
    [
        [0.02, 1.0988, -1.42, 0.9969, -1.0],
        [0.05, 1.2536, -1.65, 1.103, -1.18],
        [0.075, 1.4175, -1.8, 1.2732, -1.36],
        [0.1, 1.3997, -1.8, 1.3042, -1.36],
        [0.15, 1.3582, -1.69, 1.26, -1.3],
        [0.2, 1.1648, -1.49, 1.223, -1.25],
        [0.25, 0.994, -1.3, 1.16, -1.17],
        [0.3, 0.8821, -1.18, 1.05, -1.06],
        [0.4, 0.7046, -0.98, 0.8, -0.78],
        [0.5, 0.5799, -0.82, 0.662, -0.62],
        [0.6, 0.5021, -0.7, 0.58, -0.5],
        [0.75, 0.3687, -0.54, 0.48, -0.34],
        [1.0, 0.1746, -0.34, 0.33, -0.14],
        [1.5, -0.082, -0.05, 0.31, 0.0],
        [2.0, -0.2821, 0.12, 0.3, 0.0],
        [2.5, -0.4108, 0.25, 0.3, 0.0],
        [3.0, -0.4466, 0.3, 0.3, 0.0],
        [4.0, -0.4344, 0.3, 0.3, 0.0],
        [5.0, -0.4368, 0.3, 0.3, 0.0],
        [6.0, -0.4586, 0.3, 0.3, 0.0],
        [7.5, -0.4433, 0.3, 0.3, 0.0],
        [10.0, -0.4828, 0.3, 0.3, 0.0],
    ]
)[::-1]

ABRAHAMSON_2016_BACKARC_FREQUENCIES: FrequencyArray = 1.0 / _A16_COEFFICIENTS[:, 0]

# model -> (constant, log-distance slope, distance floor in km)
_A16_TERMS = {
    BackarcModel.A16_SLAB: (_A16_COEFFICIENTS[:, 1], _A16_COEFFICIENTS[:, 2], 85.0),
    BackarcModel.A16_INTERFACE: (
        _A16_COEFFICIENTS[:, 3],
        _A16_COEFFICIENTS[:, 4],
        100.0,
    ),
}


def abrahamson_2016_backarc(
    model: BackarcModel, distance_km: ValueArray
) -> AmplificationArray:
    """Back-arc attenuation factor from the Abrahamson et al. (2016)
    "BC Hydro" subduction ground motion model [0].

    The factor is ``exp(f_FABA)``, where ``f_FABA`` is the model's
    forearc/back-arc term for a back-arc site (``F_FABA = 1``,
    equation 1 of [0]):

    - slab: ``theta7 + theta8 * ln(max(R_hypo, 85) / 40)``,
    - interface: ``theta15 + theta16 * ln(max(R_rup, 100) / 40)``.

    The term is defined for response spectral acceleration at period
    ``T``; it is applied unmodified to Fourier amplitudes at
    ``f = 1 / T``.

    Parameters
    ----------
    model : BackarcModel
        The back-arc model, selecting the earthquake type.
    distance_km : ValueArray
        Source-to-station distance (km), one value per station:
        hypocentral distance for `BackarcModel.A16_SLAB`, rupture
        distance for `BackarcModel.A16_INTERFACE`.

    Returns
    -------
    AmplificationArray
        An array of shape ``(n_stations, n_frequencies)`` of linear
        multiplicative factors for stations in the back-arc, sampled
        at `ABRAHAMSON_2016_BACKARC_FREQUENCIES` (0.1-50 Hz). Use
        `interpolate_frequencies` to resample it; that clamps
        frequencies above 50 Hz to the 0.02 s value (which equals the
        model's PGA value) and frequencies below 0.1 Hz to the 10 s
        value.

    Raises
    ------
    ValueError
        If ``distance_km`` is not one-dimensional or any value is not
        strictly positive.

    See Also
    --------
    ABRAHAMSON_2016_BACKARC_FREQUENCIES : Frequencies of the factor values.

    References
    ----------
    [0] Abrahamson N, Gregor N, Addo K. BC Hydro Ground Motion
    Prediction Equations for Subduction Earthquakes. Earthquake
    Spectra. 2016;32(1):23-44. doi:10.1193/051712EQS188MR
    """
    distance_km = np.asarray(distance_km, dtype=np.float64)
    if distance_km.ndim != 1:
        raise ValueError("distance_km must be one-dimensional.")
    if not np.all(distance_km > 0):
        raise ValueError("distance_km must be strictly positive.")
    constant, slope, min_distance = _A16_TERMS[BackarcModel(model)]
    log_distance = np.log(np.maximum(distance_km, min_distance) / 40.0)
    return np.exp(constant + slope * log_distance[:, np.newaxis])
