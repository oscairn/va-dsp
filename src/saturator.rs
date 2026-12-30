// SPDX-License-Identifier: AGPL-3.0-or-later
//! Analog saturators & soft-clippers:
//! - [`tanh_approx`] / [`soft_clip`]: fast `no_std` rational Padé tanh for ladder/drive stages.
//! - [`FilterSaturator`]: asymmetric algebraic soft-clipper `s = z / sqrt(1 + z^2)`, `y = (s + 0.25 s^2 - dc) / gi`
//!   with 5 Hz DC blocker.
//! - [`AmpSaturator`]: asymmetric amplifier saturator with `5.333` saturation ceiling and DC blocker.
use crate::math::one_pole;
use crate::simd::{fma, lt, sel, splat, vabs, vmax, vmin, vrsqrt, V};

/// Fast rational Padé (7,6) approximation to `tanh(x)` (`|err| < 5e-4` everywhere, saturates smoothly to `+-1`).
/// NaN stays NaN, as with `tanh`.
#[inline(always)]
pub fn tanh_approx(x: f32) -> f32 {
    // The rational reaches +-1 at |x| = 4.97 and would grow past it.
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    let num = x * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    num / den
}

/// Algebraic soft-clipper `x / sqrt(1 + x^2)` (exact `C^inf`, unit slope at 0, saturates to `+-1`).
#[inline(always)]
pub fn soft_clip(x: f32) -> f32 {
    x / crate::math::F32::sqrt_(1.0 + x * x)
}

/// One SIMD sample of the asymmetric filter saturator (`z = gi * x`, `s = z / sqrt(1 + z^2)`,
/// `e = 0.25 * s^2`, DC tracked by 1-pole `k`). Returns `(out, new_dc)`.
#[inline(always)]
pub fn saturate_filter_simd(x: V, gi: V, inv_gi: V, dc: V, k: V) -> (V, V) {
    let one = splat(1.0);
    let active = lt(splat(0.0), gi);
    let z = gi * x;
    let s = z * vrsqrt(fma(z, z, one));
    let e = splat(0.25) * s * s;
    let m = fma(k, e - dc, dc);
    (sel(active, (s + (e - m)) * inv_gi, x), m)
}

/// One SIMD sample of the asymmetric amplifier saturator (DC tracked in buffer units so decaying
/// `gi` never divides `dc` by a tiny gain). Returns `(out, new_dc)`.
#[inline(always)]
pub fn saturate_amp_simd(x: V, gi: V, inv_gi: V, dc: V, k: V) -> (V, V) {
    let one = splat(1.0);
    let (al, lim, nlim) = (splat(0.116133), splat(5.333333), splat(-5.333333));
    let z0 = gi * x;
    let z = vmin(vmax(z0, nlim), lim);
    let rs = vrsqrt(fma(z, z, one));
    let s = z * rs;
    let sg = sel(lt(vabs(z0), lim), x * rs, s * inv_gi);
    let q = al * s * sg;
    let m = fma(k, q - dc, dc);
    (sg + (q - m), m)
}

/// Stateful scalar asymmetric filter saturator with 5 Hz DC blocker.
#[derive(Clone, Copy, Debug)]
pub struct FilterSaturator {
    dc: f32,
    k: f32,
}

impl FilterSaturator {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            dc: 0.0,
            k: one_pole(5.0, sample_rate.max(1.0)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.k = one_pole(5.0, sample_rate.max(1.0));
    }

    pub fn reset(&mut self) {
        self.dc = 0.0;
    }

    /// Processes one sample with input drive scale `gi` (`<= 0` bypasses).
    #[inline]
    pub fn tick(&mut self, x: f32, gi: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        if !gi.is_finite() || gi <= 0.0 {
            return x;
        }
        let z = gi * x;
        let s = if z.is_finite() {
            z / crate::math::F32::sqrt_(1.0 + z * z)
        } else {
            z.signum()
        };
        let e = 0.25 * s * s;
        self.dc += self.k * (e - self.dc);
        (s + (e - self.dc)) / gi
    }
}

/// Stateful scalar asymmetric amplifier saturator with 5 Hz DC blocker.
#[derive(Clone, Copy, Debug)]
pub struct AmpSaturator {
    dc: f32,
    k: f32,
}

impl AmpSaturator {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            dc: 0.0,
            k: one_pole(5.0, sample_rate.max(1.0)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.k = one_pole(5.0, sample_rate.max(1.0));
    }

    pub fn reset(&mut self) {
        self.dc = 0.0;
    }

    /// Processes one sample with drive scale `gi` (`<= 0` bypasses).
    #[inline]
    pub fn tick(&mut self, x: f32, gi: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        if !gi.is_finite() || gi <= 0.0 {
            return x;
        }
        const AL: f32 = 0.116133;
        const LIM: f32 = 5.333333;
        let z0 = gi * x;
        let z = z0.clamp(-LIM, LIM);
        let rs = 1.0 / crate::math::F32::sqrt_(1.0 + z * z);
        let s = z * rs;
        let sg = if z0.abs() < LIM { x * rs } else { s / gi };
        let q = AL * s * sg;
        self.dc += self.k * (q - self.dc);
        sg + (q - self.dc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_approx_matches_tanh() {
        let mut prev = -1.0;
        for i in -20_000..=20_000 {
            let x = i as f32 * 1e-3;
            let got = tanh_approx(x);
            let want = crate::math::F32::tanh_(x);
            assert!((got - want).abs() < 5e-4, "x={x}: got {got}, want {want}");
            assert!(got.abs() <= 1.0, "x={x}: {got} leaves [-1, 1]");
            assert_eq!(got, -tanh_approx(-x), "not odd at x={x}");
            // Allow f32 rounding noise only.
            assert!(got >= prev - 4.0 * f32::EPSILON, "falls at x={x}: {prev} -> {got}");
            prev = got;
        }
    }

    #[test]
    fn tanh_approx_handles_extreme_inputs() {
        for x in [1e10, f32::MAX, f32::INFINITY] {
            assert!((tanh_approx(x) - 1.0).abs() < 1e-6, "x={x}");
            assert!((tanh_approx(-x) + 1.0).abs() < 1e-6, "x=-{x}");
        }
        assert!(tanh_approx(f32::NAN).is_nan());
    }

    #[test]
    fn saturators_bypass_at_zero_and_bound_peaks() {
        let mut fs = FilterSaturator::new(48_000.0);
        let mut asat = AmpSaturator::new(48_000.0);
        assert_eq!(fs.tick(0.42, 0.0), 0.42);
        assert_eq!(asat.tick(0.42, 0.0), 0.42);
        for _ in 0..500 {
            let y1 = fs.tick(10.0, 2.0);
            let y2 = asat.tick(10.0, 2.0);
            assert!(y1.is_finite() && y1.abs() < 1.5);
            assert!(y2.is_finite() && y2.abs() < 1.5);
        }
        assert!(fs.tick(f32::NAN, 2.0).is_finite());
        assert!(fs.tick(0.5, f32::NAN).is_finite());
        assert!(asat.tick(f32::NAN, 2.0).is_finite());
        assert!(asat.tick(0.5, f32::NAN).is_finite());
        assert!(fs.tick(0.5, 2.0).is_finite());
        assert!(asat.tick(0.5, 2.0).is_finite());
    }
}
