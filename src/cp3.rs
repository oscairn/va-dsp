// SPDX-License-Identifier: AGPL-3.0-or-later
//! Moog CP3-style discrete transistor mixer overdrive (`#![no_std]`, zero allocations).
//!
//! Models the asymmetric soft-clipping of a classic discrete transistor summing mixer:
//! negative excursions compress earlier than positive excursions, generating warm even (2nd)
//! and odd (3rd) harmonics when oscillator levels are pushed past noon.
//!
//! Uses 1st-order Antiderivative Anti-Aliasing (ADAA) over a `C^2`-continuous piecewise
//! algebraic soft-clipper (`x / sqrt(1 + (k*x)^2)`), keeping high-frequency harmonics clean
//! at 48 kHz with a single `sqrt` per sample.

use crate::math::{one_pole, F32};

/// Tunable transfer parameters for [`Cp3Mixer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cp3Params {
    /// Positive-rail saturation curvature (smaller = higher positive headroom, e.g. `0.80`).
    pub asym_pos: f32,
    /// Negative-rail saturation curvature (larger = earlier negative compression, e.g. `1.30`).
    pub asym_neg: f32,
    /// Output normalization slope against drive (`0.0` = no attenuation, `1.0` = full `1/drive`).
    pub makeup_slope: f32,
}

impl Default for Cp3Params {
    fn default() -> Self {
        Self {
            asym_pos: 0.80,
            asym_neg: 1.30,
            makeup_slope: 0.48,
        }
    }
}

/// Stateful 1st-order ADAA asymmetric transistor mixer saturator with 5 Hz DC blocker.
#[derive(Clone, Copy, Debug)]
pub struct Cp3Mixer {
    z_prev: f32,
    f_prev: f32,
    dc: f32,
    dc_k: f32,
}

impl Cp3Mixer {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            z_prev: 0.0,
            f_prev: 0.0,
            dc: 0.0,
            dc_k: one_pole(5.0, sample_rate.max(8_000.0)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.dc_k = one_pole(5.0, sample_rate.max(8_000.0));
    }

    pub fn reset(&mut self) {
        self.z_prev = 0.0;
        self.f_prev = 0.0;
        self.dc = 0.0;
    }

    /// Instantaneous `C^2` asymmetric algebraic soft-clipper `z / sqrt(1 + (k*z)^2)`.
    #[inline(always)]
    fn shape(z: f32, kp: f32, kn: f32) -> f32 {
        let k = if z >= 0.0 { kp } else { kn };
        let kz = k * z;
        z / F32::sqrt_(1.0 + kz * kz)
    }

    /// Exact closed-form antiderivative `(sqrt(1 + (k*z)^2) - 1) / k^2` (continuous at `z = 0`).
    #[inline(always)]
    fn antideriv(z: f32, kp: f32, kn: f32) -> f32 {
        let k = if z >= 0.0 { kp } else { kn };
        let kz = k * z;
        (F32::sqrt_(1.0 + kz * kz) - 1.0) / (k * k)
    }

    /// Processes one sample with input drive `drive` (`<= 0` bypasses) and asymmetric parameters.
    #[inline]
    pub fn tick(&mut self, x: f32, drive: f32, params: Cp3Params) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        if !drive.is_finite() || drive <= 0.0 {
            return x;
        }
        let kp = if params.asym_pos.is_finite() {
            params.asym_pos.clamp(0.1, 16.0)
        } else {
            0.80
        };
        let kn = if params.asym_neg.is_finite() {
            params.asym_neg.clamp(0.1, 16.0)
        } else {
            1.30
        };
        let makeup = if params.makeup_slope.is_finite() {
            params.makeup_slope.clamp(0.0, 1.0)
        } else {
            0.48
        };
        let z = (x * drive).clamp(-24.0, 24.0);
        let f_cur = Self::antideriv(z, kp, kn);
        let dz = z - self.z_prev;
        let shaped = if dz.abs() > 1e-4 {
            (f_cur - self.f_prev) / dz
        } else {
            Self::shape(0.5 * (z + self.z_prev), kp, kn)
        };
        self.z_prev = z;
        self.f_prev = f_cur;

        // 5 Hz DC blocker removes the asymmetric even-harmonic DC bias cleanly.
        self.dc += self.dc_k * (shaped - self.dc);
        if self.dc.abs() < 1e-20 {
            self.dc = 0.0;
        }
        let ac = shaped - self.dc;

        // Smooth makeup normalization: unity at small drive, thickens musically when pushed.
        let norm = if drive <= 1.0 {
            drive.max(0.1)
        } else {
            1.0 + (drive - 1.0) * makeup
        };
        ac / norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::TAU;

    #[test]
    fn cp3_is_silent_at_zero_and_bounded_under_extreme_drive() {
        let mut m = Cp3Mixer::new(48_000.0);
        let p = Cp3Params::default();
        assert_eq!(m.tick(0.0, 2.5, p), 0.0);
        for _ in 0..512 {
            let y = m.tick(10.0, 6.0, p);
            assert!(y.is_finite() && y.abs() < 2.5, "y={y}");
        }
        // Non-finite inputs/params must never poison internal state.
        let bad_p = Cp3Params {
            asym_pos: f32::NAN,
            asym_neg: f32::INFINITY,
            makeup_slope: f32::NAN,
        };
        assert!(m.tick(f32::NAN, 2.0, bad_p).is_finite());
        assert!(m.tick(0.5, f32::NAN, p).is_finite());
        assert!(m.tick(0.5, f32::INFINITY, p).is_finite());
        assert!(m.tick(0.5, 2.0, p).is_finite());
    }

    #[test]
    fn cp3_generates_even_and_odd_harmonics_when_overdriven() {
        let sr = 48_000.0;
        let f0 = 110.0;
        let mut m = Cp3Mixer::new(f64::from(sr));
        let p = Cp3Params::default();
        let mut out = [0.0f32; 4800];
        for (i, slot) in out.iter_mut().enumerate() {
            let x = F32::sin_(TAU * f0 * i as f32 / sr) * 0.8;
            *slot = m.tick(x, 3.0, p);
        }
        let mag = |freq: f32| {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            let w = TAU * freq / sr;
            for (i, &y) in out[1200..].iter().enumerate() {
                let ph = w * i as f32;
                re += y * F32::cos_(ph);
                im -= y * F32::sin_(ph);
            }
            F32::sqrt_(re * re + im * im)
        };
        let h1 = mag(f0);
        let h2 = mag(2.0 * f0);
        let h3 = mag(3.0 * f0);
        assert!(
            h2 > h1 * 0.04,
            "asymmetric CP3 should produce strong 2nd harmonic: h1={h1} h2={h2}"
        );
        assert!(h3 > h1 * 0.03, "CP3 should produce 3rd harmonic: h1={h1} h3={h3}");
    }
}
