// SPDX-License-Identifier: AGPL-3.0-or-later
//! Polynomial + quadratic soft-clipper waveshaper (per-waveform harmonic shaper).
use crate::osc::SINE_PEAK;
use crate::simd::{fma, lane0, lt, sel, splat, unit, vmax, V};

/// 5th-order polynomial + quadratic soft-clipper coefficients for each waveform
/// (`0 = saw`, `1 = saw2`, `2 = pulse (bypass)`, `3 = triangle`, `4 = sine`).
pub const SHAPER_COEF: [[f32; 7]; 5] = [
    [1.814941, 0.048065, 0.000589, -0.060181, 97.125, 0.036316, 0.001068],
    [2.027344, -0.255280, 0.000555, 0.018433, 68.921875, 0.034851, 0.006561],
    [0.5, 0.0, 0.0, 0.0, 64.0, 0.0, 0.0625],
    [2.027344, -0.255280, 0.000555, 0.018433, 68.921875, 0.034851, 0.006561],
    [1.800781, 0.231689, 0.000160, 0.244507, 21.117188, 0.046539, 0.000702],
];

/// SIMD waveshaper: applies the 5th-order polynomial + quadratic soft-clipper with dry/wet `mix`
/// and `drive` (both in `[0, 1]`) using coefficient set `k`.
#[inline(always)]
pub fn shape_simd(v: V, mix: V, drive: V, k: &[f32; 7]) -> V {
    let zero = splat(0.0);
    let x = v * splat(-0.5 / SINE_PEAK);
    let tx = drive * x;
    let u = unit(splat(k[0]) * tx);
    let u2 = u * u;
    let p = fma(splat(k[1]), u2 - splat(0.0625), splat(1.0 / 256.0));
    let q = fma(splat(k[3]), u2 * u2 - p, p * splat(0.0625));
    let r = unit(fma(splat(k[2]), u2, u * q) * splat(256.0));
    let w = unit(splat(k[4]) * r);
    let aw = vmax(w, zero - w);
    let s = vmax(
        crate::simd::vmin(fma(splat(0.883423), aw, splat(-0.317383)), splat(1.0)),
        zero,
    );
    let y = w - sel(lt(w, zero), zero - s * s, s * s);
    let z = unit(fma(splat(k[6]), tx, unit(splat(k[5]) * y)) * splat(16.0));
    unit(fma(mix, z - x, x)) * splat(-2.0 * SINE_PEAK)
}

/// Scalar waveshaper convenience wrapper around [`shape_simd`].
#[inline]
pub fn shape_scalar(v: f32, mix: f32, drive: f32, wave_index: usize) -> f32 {
    let k = &SHAPER_COEF[wave_index.min(4)];
    lane0(shape_simd(splat(v), splat(mix), splat(drive), k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_mix_is_identity_within_headroom() {
        for &x in &[-0.8f32, -0.3, 0.0, 0.4, 0.9] {
            let y = shape_scalar(x, 0.0, 0.5, 0);
            assert!((y - x).abs() < 1e-5, "x={x}, y={y}");
        }
    }

    #[test]
    fn full_shaper_stays_bounded() {
        for wave in 0..5 {
            for i in -10..=10 {
                let x = i as f32 * 0.15;
                let y = shape_scalar(x, 1.0, 1.0, wave);
                assert!(y.is_finite() && y.abs() <= 2.0 * SINE_PEAK + 1e-3);
            }
        }
    }
}
