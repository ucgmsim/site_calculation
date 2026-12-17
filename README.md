# Site Calculation

This repo implements the basics of the site calculation package. This incorporates both the Bayless 2018 model *and* the Campbell and Bozorgnia 2014 model. It is intended to replace the qcore modules for the same task, as well as being a future home for site calculations including things like backarc modules, kappa0 models, etc in the future. This repo incorporates the lessons of previous designs of this code including:

1. **Copious documentation**. Prior implementations of site amplification models and the amplification process were not well documented. I have tried very hard to pin the equations in the rust code `src-rust/bayless_abrahamson_2018.rs` and `src-rust/campbell_bozorgnia_2014.rs` to equations in the paper and document changes in the models per Felipe's thesis.
2. **Rust over numba for complex high-performance code**. The benefits of rust code include: speed, correctness, existing library of high-performance code. Numba is great for small blocks, but for code we intend to maintain long-term rust's usability beats Numba's conveniences.
3. **Single-threaded as fast as possible**. Implementing multi-threaded calculations within a library is annoying for downstream application users because (a) the multi-threading model may not be compatible with your model forcing you to turn it off (e.g. NZGMDB), and (b) it can muck up the environment variables of the caller. Instead the code is designed to be run on a single-thread as fast as possible using optimised rust and numpy code. This enables the caller to multi-threading how they like without worrying about extra threads spawned by this library. 

## Example
```python
import numpy as np
from site_calculation.amplification import (
    bayless_abrahamson_2018,
    interpolate_frequencies,
    amp_lowpass,
    amp_highpass,
    amplify_waveform,
    BAYLESS_ABRAHAMSON_2018_FREQUENCIES,
)

# Compute amplification factors for 2 stations
vs30 = np.array([400.0, 760.0])
vs30_sim = np.array([500.0, 500.0])
pga = np.array([0.1, 0.05])
amp = bayless_abrahamson_2018(vs30, vs30_sim, pga)  # (2, n_freqs)

# Interpolate to FFT frequencies
dt = 0.005
n_fft = 2048
fft_freqs = np.fft.rfftfreq(n_fft, dt)
amp_interp = interpolate_frequencies(
    BAYLESS_ABRAHAMSON_2018_FREQUENCIES, fft_freqs, amp
)

# Apply lowpass / highpass filters
amp_lowpass(fft_freqs, amp_interp, fmin=0.1, fmidbot=0.5)
amp_highpass(fft_freqs, amp_interp, fhightop=15.0, fmax=25.0)
# amp_interp is now our filter!


# Amplify a waveform
waveform = np.random.randn(2, 2000).astype(np.float32)
result = amplify_waveform(waveform, amp_interp, n_fft)
```

For a station in the back-arc of a subduction earthquake, the Abrahamson et al. (2016) back-arc term is a factor on the same grid conventions (distance is hypocentral for slab events, rupture distance for interface events):

```python
from site_calculation.backarc import (
    ABRAHAMSON_2016_BACKARC_FREQUENCIES,
    BackarcModel,
    abrahamson_2016_backarc,
)

backarc = abrahamson_2016_backarc(BackarcModel.A16_INTERFACE, np.array([150.0, 300.0]))
backarc_interp = interpolate_frequencies(
    ABRAHAMSON_2016_BACKARC_FREQUENCIES, fft_freqs, backarc
)
```

If you have a soil profile for the site, `site_calculation.site_response` has the pieces for the linear site factor of Method 4 of Kuncar et al. (2025): the 1D SH transfer function of the soil profile over the square-root-impedance transfer function of the simulation's profile.

```python
from site_calculation.site_response import (
    campbell_2009_damping,
    delta_kappa0,
    rix_2019_density,
    sh1d_transfer_function,
    sri_transfer_function,
)

# 100 stations on a common 1 m depth grid. The last layer is the half-space,
# which must have the same Vs in both profiles.
thickness = np.ones(101)
vs = np.tile(np.geomspace(200.0, 800.0, 101), (100, 1))
vs_sim = np.full(101, 500.0)
vs_sim[-1] = 800.0

# Coarse log-spaced grid from well below the site's fundamental frequency.
frequencies = np.geomspace(0.01, 100.0, 1000)
site_response = sh1d_transfer_function(
    frequencies, thickness, vs, rix_2019_density(vs), campbell_2009_damping(vs)
)  # (100, 1000)
simulation_response = sri_transfer_function(
    frequencies,
    thickness,
    vs_sim,
    rix_2019_density(vs_sim),
    kappa0=delta_kappa0(thickness, vs_sim, campbell_2009_damping(vs_sim)),
)  # (1, 1000)
site_factor = site_response / simulation_response
site_factor_interp = interpolate_frequencies(frequencies, fft_freqs, site_factor)
```

## Repo structure

```
site_calculation/          # Python package
    __init__.py
    amplification.py       # Amplification models & signal processing
    backarc.py             # Back-arc attenuation factors (Abrahamson et al. 2016)
    site_response.py       # 1D site response of layered profiles (Kuncar et al. 2025)
    _utils.pyi             # Type stubs for the rust extension module
src-rust/                  # Rust extension (PyO3)
    lib.rs
    campbell_bozorgnia_2014.rs
    bayless_abrahamson_2018.rs
tests/                     # Python test suite
    resources/             # Test data (CSV files)
    test_amplification.py
    test_backarc.py
    test_site_response.py
data/                      # Reference / validation data
Cargo.toml                 # Rust build configuration
pyproject.toml             # Python build & tool configuration
build.rs                   # Rust build script
```

