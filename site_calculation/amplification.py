"""Amplification models for simulated sites."""

from enum import StrEnum, auto

import numpy as np
import scipy as sp

from site_calculation import _utils

AmplificationArray = np.ndarray[tuple[int, int], np.dtype[np.float64]]
WaveformArray = np.ndarray[tuple[int, int], np.dtype[np.float32]]
FrequencyArray = np.ndarray[tuple[int,], np.dtype[np.float64]]
ValueArray = np.ndarray[tuple[int,], np.dtype[np.float64]]
Filter = ValueArray


REQUIRED_COLUMNS = {"vs30", "vs30_sim", "pga"}

CAMPBELL_BOZORGNIA_2014_FREQUENCIES: FrequencyArray = (
    _utils._campbell_bozorgnia_2014_frequencies()
)
BAYLESS_ABRAHAMSON_2018_FREQUENCIES: FrequencyArray = (
    _utils._bayless_abrahamson_2018_frequencies()
)

# The `sosfiltfilt` function applies the filter twice, so the power at
# the cutoff frequency of the Butterworth filter would be 1/2 rather
# than 1/sqrt(2). So we instead shift the cutoff frequency up for a
# highpass filter (resp. down for a lowpass filter) so that power at
# the taper frequencies becomes 1/sqrt(2). The factor by which we have
# to shift the cutoff factors for an order 4 highpass butterworth
# filter is (sqrt(2) - 1) ^ (1/8). Symmetrically, we have to shift by
# (sqrt(2) - 1) ^ (-1/8) = 1 / highpass shift for a lowpass filter.
# See https://dsp.stackexchange.com/a/19491 for a more detailed
# explanation.
_BW_HIGHPASS_SHIFT = (np.sqrt(2) - 1) ** (1 / 8)
_BW_LOWPASS_SHIFT = 1 / _BW_HIGHPASS_SHIFT


def _validate_inputs(vs30: ValueArray, vs30_sim: ValueArray, pga: ValueArray) -> None:
    """Validate inputs for amplification model functions.

    Parameters
    ----------
    vs30 : ValueArray
        Vs30 values for station.
    vs30_sim : ValueArray
        Vs30 values in simulation.
    pga : ValueArray
        Peak ground acceleration values.

    Raises
    ------
    ValueError
        If any ``vs30`` or ``vs30_sim`` value is non-positive, or if any
        ``pga`` value is negative.
    """
    if np.any(vs30 <= 0) or np.any(vs30_sim <= 0):
        raise ValueError("vs30 and vs30_sim must be strictly positive.")
    if np.any(pga < 0):
        raise ValueError("pga must be non-negative.")


def campbell_bozorgnia_2014(
    vs30: ValueArray, vs30_sim: ValueArray, pga: ValueArray
) -> AmplificationArray:
    """Site amplification factor based on the Campbell and Bozorgnia
    2014 spectral acceleration ground motion model [0] with
    modifications[1].

    Parameters
    ----------
    vs30 : ValueArray
        Vs30 values for station, the target for site amplification.
    vs30_sim : ValueArray
        Vs30 values in simulation.
    pga : ValueArray
        Peak ground acceleration measured in un-amplified array.

    Returns
    -------
    AmplificationArray
        An array of shape ``(n_stations, n_frequencies)`` where
        ``n_frequencies`` is the number of frequencies supported by
        the model.

    Notes
    -----
    Implementation details are in ``src-rust/campbell_bozorgnia_2014.rs``

    See Also
    --------
    CAMPBELL_BOZORGNIA_2014_FREQUENCIES : Frequencies of the amplification values.

    References
    ----------
    [0] Campbell KW, Bozorgnia Y. NGA-West2 Ground Motion Model for
    the Average Horizontal Components of PGA, PGV, and 5% Damped
    Linear Acceleration Response Spectra. Earthquake Spectra.
    2014;30(3):1087-1115. doi:10.1193/062913EQS175M
    [1] Kuncar F, Bradley BA, de la Torre CA, Rodriguez-Marek A, Zhu C,
    Lee RL. Methods to account for shallow site effects in hybrid
    broadband ground-motion simulations. Earthquake Spectra.
    2025;41(2):1272-1313.
    """
    _validate_inputs(vs30, vs30_sim, pga)
    try:
        return _utils._campbell_bozorgnia_2014(vs30, vs30_sim, pga)
    except TypeError as e:
        e.add_note("All arrays must have float64 dtype.")
        raise


def bayless_abrahamson_2018(
    vs30: ValueArray, vs30_sim: ValueArray, pga: ValueArray
) -> AmplificationArray:
    """Site amplification factor based on the Bayless and Abrahamson
    2018 effective amplitude spectra ground motion model [0] with
    modifications[1].

    Parameters
    ----------
    vs30 : ValueArray
        Vs30 values for station, the target for site amplification.
    vs30_sim : ValueArray
        Vs30 values in simulation.
    pga : ValueArray
        Peak ground acceleration measured in un-amplified array.

    Returns
    -------
    AmplificationArray
        An array of shape ``(n_stations, n_frequencies)`` where
        ``n_frequencies`` is the number of frequencies supported by
        the model.

    Notes
    -----
    Implementation details are in ``src-rust/bayless_abrahamson_2018.rs``

    See Also
    --------
    BAYLESS_ABRAHAMSON_2018_FREQUENCIES : Frequencies of the amplification values.

    References
    ----------
    [0] Bayless, J., & Abrahamson, N. A. (2019). Summary of the BA18
    ground‐motion model for Fourier amplitude spectra for crustal
    earthquakes in California. Bulletin of the Seismological Society
    of America, 109(5), 2088-2105.
    [1] Kuncar F, Bradley BA, de la Torre CA, Rodriguez-Marek A, Zhu C,
    Lee RL. Methods to account for shallow site effects in hybrid
    broadband ground-motion simulations. Earthquake Spectra.
    2025;41(2):1272-1313.
    """
    _validate_inputs(vs30, vs30_sim, pga)
    try:
        return _utils._bayless_abrahamson_2018_eas(vs30, vs30_sim, pga)
    except TypeError as e:
        e.add_note("All arrays must have float64 dtype.")
        raise


def taper(waveform: WaveformArray, taper_quantile: float) -> None:
    """Taper the end of a waveform using the Hanning method.

    Parameters
    ----------
    waveform : WaveformArray
        The input waveform.
    taper_quantile : float
        The taper quantile. The last ``taper_quantile * nt`` values
        should taper to 0.0. Must be in the range ``[0, 1]``.

    See Also
    --------
    np.hanning : The hanning taper used.
    """
    if not (0 <= taper_quantile <= 1):
        raise ValueError("Taper requires 0 <= taper_quantile <= 1.")
    nt = waveform.shape[-1]
    ntap = int(nt * taper_quantile)
    if ntap > 0:
        # Create a Hanning window for the taper, ensuring it's the same dtype as the waveform
        hanning_window = np.hanning(ntap * 2 + 1)[ntap + 1 :].astype(waveform.dtype)
        waveform[..., nt - ntap :] *= hanning_window


def amplify_waveform(
    waveform: WaveformArray,
    amplification_factor: AmplificationArray,
    n_fft: int,
) -> np.ndarray:
    """Apply amplification factor to waveforms.

    Parameters
    ----------
    waveform : np.ndarray
        The input waveform.
    amplification_factor : np.ndarray
        The frequency amplification factors, sampled at the FFT output
        frequencies ``np.fft.rfftfreq(n_fft, dt)``. Must have
        ``n_fft // 2 + 1`` values along the last axis.
    n_fft : int
        The FFT length to pad out to.

    Returns
    -------
    np.ndarray
        The input waveform amplified at frequencies according to
        the values of `amplification_factor`.
    """
    nt = waveform.shape[-1]
    if n_fft <= 0:
        raise ValueError("n_fft must be a positive integer.")
    if n_fft < nt:
        raise ValueError("n_fft must be >= waveform length.")
    if amplification_factor.shape[-1] != n_fft // 2 + 1:
        raise ValueError(
            "amplification_factor must have n_fft // 2 + 1 frequency values."
        )
    if waveform.shape[:-1] != amplification_factor.shape[:-1]:
        raise ValueError(
            "The number of stations in waveform and amplification_factor must match."
        )

    fourier = np.fft.rfft(waveform, n=n_fft, axis=-1)

    fourier *= amplification_factor.astype(waveform.dtype)

    result_full = np.fft.irfft(fourier, n=n_fft, axis=-1)

    # Trim to original length
    return result_full[..., :nt]


def interpolate_frequencies(
    model_frequencies: FrequencyArray,
    output_frequencies: FrequencyArray,
    amplification_array: AmplificationArray,
) -> AmplificationArray:
    """Interpolate frequencies into another frequency space.

    Parameters
    ----------
    model_frequencies : FrequencyArray
        The input model frequencies.
    output_frequencies : FrequencyArray
        Non-negative output frequencies, e.g. from ``np.fft.rfftfreq``.
    amplification_array : AmplificationArray
        The amplification array. Interpolation occurs over the last
        axis.

    Returns
    -------
    AmplificationArray
        The amplification array interpolated from the model
        frequencies into the output frequencies. The frequencies are
        interpolated in log-space. Output frequencies outside the
        model's frequency range (including the DC frequency) are
        clamped to the nearest model frequency.
    """
    if amplification_array.shape[-1] != len(model_frequencies):
        raise ValueError(
            f"The last dimension of amplification_array ({amplification_array.shape[-1]}) "
            f"must match the number of model_frequencies ({len(model_frequencies)})."
        )
    if len(model_frequencies) < 2:
        raise ValueError("At least two model_frequencies are required.")
    log_model_frequencies = np.log(model_frequencies)
    if not np.all(np.isfinite(log_model_frequencies)) or not np.all(
        np.isfinite(amplification_array)
    ):
        raise ValueError(
            "model_frequencies must be positive and finite, and "
            "amplification_array must be finite."
        )
    if np.any(np.diff(log_model_frequencies) <= 0):
        raise ValueError("model_frequencies must be strictly increasing.")
    if not np.all(output_frequencies >= 0):
        raise ValueError("output_frequencies must be non-negative.")
    if amplification_array.size == 0:
        return np.empty(amplification_array.shape[:-1] + output_frequencies.shape)

    # log(0) = -inf at the DC frequency; np.interp clamps it (and any
    # frequency beyond the model's range) to the nearest endpoint
    # rather than extrapolating.
    with np.errstate(divide="ignore"):
        log_output_frequencies = np.log(output_frequencies)
    # Looping np.interp per station is as fast as vectorising, with less memory.
    return np.apply_along_axis(
        lambda amplification: np.interp(
            log_output_frequencies, log_model_frequencies, amplification
        ),
        -1,
        amplification_array,
    )


def amp_lowpass(
    fftfreq: FrequencyArray, ampf: AmplificationArray, fmin: float, fmidbot: float
) -> None:
    """Lowpass filter site amplification.

    Modifies ``ampf`` array in place setting all amplification below
    ``fmin`` to be ``1.0``, and does not change amplification after
    ``fmidbot``. Between ``fmin`` and ``fmidbot`` the amplification
    array ``ampf`` is introduced logarithmically. This is part of the
    original broadband ground-motion approach described in _[0] and
    modified according to _[1].

    Parameters
    ----------
    fftfreq : FrequencyArray
        Array of frequencies to filter.
    ampf : AmplificationArray
        Array of amplification values.
    fmin : float
        Minimum frequency for amplification.
    fmidbot : float
        Maximum frequency for filter.

    References
    ----------
    [0] Graves, R. W., & Pitarka, A. (2010). Broadband ground-motion
    simulation using a hybrid approach. Bulletin of the Seismological
    Society of America, 100(5A), 2095-2123.
    [1] Lee, R. L., Bradley, B. A., Stafford, P. J., Graves, R. W., &
    Rodriguez-Marek, A. (2022). Hybrid broadband ground-motion
    simulation validation of small magnitude active shallow crustal
    earthquakes in New Zealand. Earthquake Spectra, 38(4), 2548-2579.

    See Also
    --------
    amp_highpass : Highpass filter site amplification.
    """
    if fmin < 1e-6:
        raise ValueError("Lowpass requires fmin > 0.")
    if fmidbot <= fmin:
        raise ValueError("Lowpass requires fmidbot > fmin.")
    if fftfreq.size != ampf.shape[-1]:
        raise ValueError("fftfreq and ampf must have the same number of frequencies.")
    ampf[..., fftfreq < fmin] = 1.0
    low_frequency_taper_mask = (fftfreq >= fmin) & (fftfreq < fmidbot)
    log_fmin_diff = (np.log(fftfreq[low_frequency_taper_mask]) - np.log(fmin)) / (
        np.log(fmidbot) - np.log(fmin)
    )
    ampf[..., low_frequency_taper_mask] = 1.0 + log_fmin_diff * (
        ampf[..., low_frequency_taper_mask] - 1.0
    )


def amp_highpass(
    fftfreq: FrequencyArray, ampf: AmplificationArray, fhightop: float, fmax: float
) -> None:
    """Highpass filter site amplification.

    Modifies ``ampf`` array in place setting all amplification above
    ``fmax`` to be ``1.0``, and does not change amplification below
    ``fhightop``. Between ``fhightop`` and ``fmax`` the amplification
    array ``ampf`` is reduced logarithmically. This is part of the
    original broadband ground-motion approach described in _[0] and
    modified according to _[1].

    Parameters
    ----------
    fftfreq : FrequencyArray
        Array of frequencies to filter.
    ampf : AmplificationArray
        Array of amplification values.
    fhightop : float
        Minimum frequency for filter.
    fmax : float
        Maximum frequency for amplification.

    References
    ----------
    [0] Graves, R. W., & Pitarka, A. (2010). Broadband ground-motion
    simulation using a hybrid approach. Bulletin of the Seismological
    Society of America, 100(5A), 2095-2123.
    [1] Lee, R. L., Bradley, B. A., Stafford, P. J., Graves, R. W., &
    Rodriguez-Marek, A. (2022). Hybrid broadband ground-motion
    simulation validation of small magnitude active shallow crustal
    earthquakes in New Zealand. Earthquake Spectra, 38(4), 2548-2579.

    See Also
    --------
    amp_lowpass : Lowpass filter site amplification.
    """
    if fhightop < 1e-6:
        raise ValueError("Highpass requires fhightop > 0.")
    if fmax <= fhightop:
        raise ValueError("Highpass requires fmax > fhightop.")
    if fftfreq.size != ampf.shape[-1]:
        raise ValueError("fftfreq and ampf must have the same number of frequencies.")
    ampf[..., fftfreq >= fmax] = 1.0
    high_frequency_taper_mask = (fhightop <= fftfreq) & (fftfreq < fmax)
    high_fmin_diff = (np.log(fftfreq[high_frequency_taper_mask]) - np.log(fhightop)) / (
        np.log(fmax) - np.log(fhightop)
    )
    ampf[..., high_frequency_taper_mask] = (
        ampf[..., high_frequency_taper_mask] * (1.0 - high_fmin_diff) + high_fmin_diff
    )


class Band(StrEnum):
    """Filter types for `bwfilter`."""

    HIGHPASS = auto()
    """High-pass filter, filters all frequencies lower than taper frequency."""
    LOWPASS = auto()
    """Low-pass filter, filters all frequencies greater than taper frequencies."""


def bwfilter(
    waveform: np.ndarray,
    dt: float,
    taper_frequency: float,
    band: Band,
) -> np.ndarray:
    """Construct and apply a Butterworth filter to a waveform.

    This function constructs an order-4 Butterworth filter with cutoff
    frequencies. It is applied forward and backward to eliminate phase
    lag. The `taper_frequency` is used to set cutoff frequencies for
    the filter such that the power at `taper_frequency` is 1/sqrt(2)
    of the original power.

    Parameters
    ----------
    waveform : np.ndarray
        The input waveform. Filtering occurs over the last axis.
    dt : float
        The timestep of the input waveform.
    taper_frequency : float
        The tapering frequency. If `band` is highpass or lowpass then
        `taper_frequency` is the lower or upper tapering frequency,
        respectively.
    band : Band
        Changes the kind of filter. See `Band` for details.

    Returns
    -------
    np.ndarray
        The filtered waveform.

    References
    ----------
    - https://en.wikipedia.org/wiki/Butterworth_filter
    - https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html
      (specifically, the examples comparing sosfilt and sosfiltfilt)
    """
    match band:
        case Band.HIGHPASS:
            cutoff_frequencies = taper_frequency * _BW_HIGHPASS_SHIFT
        case Band.LOWPASS:
            cutoff_frequencies = taper_frequency * _BW_LOWPASS_SHIFT

    return sp.signal.sosfiltfilt(
        sp.signal.butter(
            4, cutoff_frequencies, btype=str(band), output="sos", fs=1.0 / dt
        ),
        waveform,
        padtype=None,
    )
