//! Linear 1D SH site response of horizontal, damped soil layers over an elastic half-space.
//!
//! This is "Approach C", page (1278; 7) of [0], and the numerator of
//! Equation 13 of [0]: the modulus of the outcrop-to-outcrop transfer
//! function from the top of the half-space to the ground surface, for
//! vertically incident SH waves.
//!
//! Comments on the page numbers are in the form (n1; n2) where n1 is
//! the physical page number in the printed journal, and n2 is the
//! page number in the PDF.
//!
//! # Method
//! Damping `D` makes the shear modulus complex,
//! `G* = G (sqrt(1 - 4 D^2) + 2i D)` [1]. The factor on `G` has modulus
//! one, so with `phi = asin(2 D) / 2`
//!
//! - the complex velocity is `V* = V exp(i phi)`,
//! - the complex impedance is `Z* = rho V exp(i phi)`, and
//! - the phase across a layer of thickness `H` is
//!   `k* H = omega (H / V) (cos(phi) - i sin(phi))`.
//!
//! With up-going and down-going amplitudes `A` and `B` at the top of a
//! layer, continuity of displacement and stress at its base gives those
//! in the next layer [2]. `c = Z*_n / Z*_(n+1)` does not depend on
//! frequency:
//!
//! ```text
//! A' = 1/2 [A exp(i k* H) (1 + c) + B exp(-i k* H) (1 - c)]
//! B' = 1/2 [A exp(i k* H) (1 - c) + B exp(-i k* H) (1 + c)]
//! ```
//!
//! The free surface has `A = B = 1`, and an outcrop motion is twice the
//! up-going wave, so the transfer function is `1 / A` in the half-space.
//! Only its modulus is needed, so `exp(i k* H)` is factored out of every
//! layer. Its modulus is applied once at the end, and what remains,
//! `exp(-2i k* H)`, cannot overflow.
//!
//! # Reference
//! [0]: Kuncar F, Bradley BA, de la Torre CA, Rodriguez-Marek A, Zhu C,
//! Lee RL. Methods to account for shallow site effects in hybrid
//! broadband ground-motion simulations. Earthquake Spectra.
//! 2025;41(2):1272-1313.
//!
//! [1]: Dormieux L, Canou J. Determination of dynamic characteristics of
//! a soil based on a cyclic pressuremeter test. Pressuremeters: Third
//! International Symposium. 1990:159-168. doi:10.1680/p3is.15562.0015.
//! This is the complex modulus in pystrata, which [0] used.
//!
//! [2]: Kramer SL. Geotechnical Earthquake Engineering. Prentice Hall.
//! 1996. Section 7.2.1.
use std::f64::consts::TAU;

use itertools::izip;
use ndarray::prelude::*;
use numpy::Complex64;
use wide::f64x4;

/// A soil layer, reduced to what the recursion needs.
struct Layer {
    /// `-2 (H / V) sin(phi)`: log-amplitude of `exp(-2i k* H)` per unit angular frequency.
    echo_decay: f64,
    /// `-2 (H / V) cos(phi)`: phase of `exp(-2i k* H)` per unit angular frequency.
    echo_phase: f64,
    /// `c`, the complex impedance of this layer over that of the layer below.
    impedance_ratio: Complex64,
}

/// Modulus of the transfer function at four angular frequencies.
fn transfer_function(omega: f64x4, layers: &[Layer], total_echo_decay: f64) -> f64x4 {
    let (mut up_re, mut up_im) = (f64x4::ONE, f64x4::ZERO);
    let (mut down_re, mut down_im) = (f64x4::ONE, f64x4::ZERO);
    for layer in layers {
        // B exp(-2i k* H)
        let amplitude = (omega * layer.echo_decay).exp();
        let (sin, cos) = (omega * layer.echo_phase).sin_cos();
        let echo_re = amplitude * (down_re * cos - down_im * sin);
        let echo_im = amplitude * (down_re * sin + down_im * cos);

        // Displacement, A + B exp(-2i k* H), and stress, c (A - B exp(-2i k* H)).
        let (displacement_re, displacement_im) = (up_re + echo_re, up_im + echo_im);
        let (difference_re, difference_im) = (up_re - echo_re, up_im - echo_im);
        let c = layer.impedance_ratio;
        let stress_re = difference_re * c.re - difference_im * c.im;
        let stress_im = difference_re * c.im + difference_im * c.re;

        up_re = 0.5 * (displacement_re + stress_re);
        up_im = 0.5 * (displacement_im + stress_im);
        down_re = 0.5 * (displacement_re - stress_re);
        down_im = 0.5 * (displacement_im - stress_im);
    }
    // Each |exp(i k* H)| is the inverse square root of that layer's echo decay.
    (omega * (0.5 * total_echo_decay)).exp() / (up_re * up_re + up_im * up_im).sqrt()
}

/// Modulus of the surface transfer function, shape `(n_stations, n_frequencies)`.
///
/// Layer properties have shape `(n_stations, n_layers)`, where the last
/// layer is the half-space (its thickness is ignored). `damping` must be
/// below 0.5.
pub fn sh1d_transfer_function(
    frequencies: ArrayView1<f64>,
    thickness: ArrayView2<f64>,
    vs: ArrayView2<f64>,
    density: ArrayView2<f64>,
    damping: ArrayView2<f64>,
) -> Array2<f64> {
    let omega: Vec<f64x4> = frequencies
        .to_vec()
        .chunks(4)
        .map(|chunk| f64x4::from(chunk) * TAU)
        .collect();
    let mut out = Array2::zeros((vs.nrows(), frequencies.len()));
    for (thickness, vs, density, damping, out) in izip!(
        thickness.rows(),
        vs.rows(),
        density.rows(),
        damping.rows(),
        out.rows_mut()
    ) {
        let phi = damping.mapv(|damping| 0.5 * (2.0 * damping).asin());
        let layers: Vec<Layer> = (0..vs.len() - 1)
            .map(|i| {
                let echo_time = -2.0 * thickness[i] / vs[i];
                let impedance_ratio = density[i] * vs[i] / (density[i + 1] * vs[i + 1]);
                Layer {
                    echo_decay: echo_time * phi[i].sin(),
                    echo_phase: echo_time * phi[i].cos(),
                    impedance_ratio: Complex64::from_polar(impedance_ratio, phi[i] - phi[i + 1]),
                }
            })
            .collect();
        let total_echo_decay = layers.iter().map(|layer| layer.echo_decay).sum();
        let modulus = omega
            .iter()
            .flat_map(|&omega| transfer_function(omega, &layers, total_echo_decay).to_array());
        // The last four lanes may be padding, which izip drops.
        for (out, modulus) in izip!(out, modulus) {
            *out = modulus;
        }
    }
    out
}
