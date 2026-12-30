// SPDX-License-Identifier: AGPL-3.0-or-later
//! Analog filter primitives:
//! - Multi-mode SVF + 1-pole sections (LPF/HPF/BPF 6/12/18/24 dB/oct) with exact sample-rate pole matching
//!   ([`match_poles`], [`hold_band`], [`resonant_peak`], [`SvfFilter`], [`OnePole`]).
//! - Zero-delay-feedback (ZDF) 24 dB/oct transistor [`LadderFilter`] with nonlinear tanh saturation,
//!   drive, self-oscillation, and LP24/LP18/LP12/LP6/HP24/BP12 pole-mixing modes.
use crate::saturator::tanh_approx;
use crate::simd::{all, asinhv, asinv, fma, lane0, lt, nlog1m, omexp, sel, sinhv, sinv, splat, vmax, vmin, vsqrt, V};
use core::f32::consts::{FRAC_PI_2, PI, SQRT_2};

/// Lowest sample rate the scalar filters run at (Hz); lower and NaN rates count as this one.
/// Keeps every minimum cutoff below its Nyquist limit.
const MIN_SR: f32 = 25.0;

/// Section part tag for the 2-stage SVF / 1-pole cascade.
pub type Part = u8;
pub const NONE: Part = 0;
pub const LOW: Part = 1;
pub const HIGH: Part = 2;
pub const BAND: Part = 3;
pub const POLE_LOW: Part = 4;
pub const POLE_HIGH: Part = 5;

/// Each filter kind's two cascaded parts: `(section_a, section_b)`.
/// Order: 0=Thru, 1=LPF24, 2=LPF18, 3=LPF12, 4=LPF6, 5=HPF24, 6=HPF18, 7=HPF12, 8=HPF6, 9=BPF12, 10=BPF6.
pub const KINDS: [(Part, Part); 11] = [
    (NONE, NONE),
    (LOW, LOW),
    (LOW, POLE_LOW),
    (LOW, NONE),
    (POLE_LOW, NONE),
    (HIGH, HIGH),
    (HIGH, POLE_HIGH),
    (HIGH, NONE),
    (POLE_HIGH, NONE),
    (BAND, BAND),
    (BAND, NONE),
];

/// Whether `p` is a 2-pole state-variable section (`LOW`, `HIGH`, or `BAND`).
#[inline(always)]
pub const fn is_section(p: Part) -> bool {
    matches!(p, LOW | HIGH | BAND)
}

/// Whether `p` is a 1-pole section (`POLE_LOW` or `POLE_HIGH`).
#[inline(always)]
pub const fn is_pole(p: Part) -> bool {
    matches!(p, POLE_LOW | POLE_HIGH)
}

/// Maps a Chamberlin SVF section's `(F, q)` designed at 44.1 kHz to the prepared sample rate (`a = 44100 / sr`)
/// preserving the exact continuous-time poles (`z' = z^a`).
#[inline(always)]
pub fn match_poles(f: V, q: V, a: f32) -> (V, V) {
    let (zero, one, a) = (splat(0.0), splat(1.0), splat(a));
    let u = vmin(q * f, splat(0.999));
    let r = vsqrt(one - u);
    let om = u / (one + r);
    let s2 = vmin((f * f - om * om) / (splat(4.0) * r), one);
    let sig = splat(0.5) * nlog1m(u) * a;
    let complex = lt(zero, s2);
    let mut h = a * asinv(vsqrt(vmax(s2, zero)));
    let mut sh = sinv(vmin(h, splat(FRAC_PI_2)));
    if !all(complex) {
        h = a * asinhv(vsqrt(vmax(zero - s2, zero)));
        sh = sel(complex, sh, sinhv(h));
    }
    let s2n = sh * sh;
    let omn = omexp(sig);
    let rn = one - omn;
    let f2 = vmax(
        fma(omn, omn, sel(complex, splat(4.0), splat(-4.0)) * rn * s2n),
        splat(1e-12),
    );
    let f = vsqrt(f2);
    (f, omn * (one + rn) / f)
}

/// Clamps a band-pass SVF section's `(F, q)` inside its stability region after rate mapping.
#[inline(always)]
pub fn hold_band(f: V, q: V) -> (V, V) {
    let f = vmin(f, splat(1.98));
    (f, vmin(q, (splat(3.98) - f * f) / (splat(2.0) * vmax(f, splat(1e-6)))))
}

/// Resonant peak gain of a 2-pole section with damping `q`: `1 / (q * sqrt(1 - q^2 / 4))` for `q < sqrt(2)`, else `1`.
#[inline]
pub fn resonant_peak(q: f32) -> f32 {
    if q >= SQRT_2 {
        1.0
    } else if q < 1e-4 {
        1e30
    } else {
        1.0 / (q * lane0(vsqrt(splat(1.0 - q * q * 0.25))))
    }
}

/// Simple scalar 1-pole low-pass / high-pass filter.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    z: f32,
}

impl OnePole {
    pub const fn new() -> Self {
        Self { z: 0.0 }
    }

    pub fn reset(&mut self) {
        self.z = 0.0;
    }

    /// Processes one low-pass sample with coefficient `k = 1 - exp(-2 * pi * fc / sr)`.
    #[inline(always)]
    pub fn tick_lp(&mut self, x: f32, k: f32) -> f32 {
        self.z += k * (x - self.z);
        self.z
    }

    /// Processes one high-pass sample (`x - lp(x)`).
    #[inline(always)]
    pub fn tick_hp(&mut self, x: f32, k: f32) -> f32 {
        self.z += k * (x - self.z);
        x - self.z
    }
}

/// Scalar 2-pole Cytomic / TPT Zero-Delay-Feedback State Variable Filter (simultaneous LP, BP, HP outputs).
#[derive(Clone, Copy, Debug, Default)]
pub struct SvfFilter {
    ic1eq: f32,
    ic2eq: f32,
}

/// Simultaneous outputs of [`SvfFilter::tick`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SvfOut {
    pub lp: f32,
    pub bp: f32,
    pub hp: f32,
}

impl SvfFilter {
    pub const fn new() -> Self {
        Self { ic1eq: 0.0, ic2eq: 0.0 }
    }

    pub fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Processes one sample at cutoff `cutoff_hz`, sample rate `sr`, and resonance `res` in `[0, 1]`
    /// (0 = Butterworth `Q = 0.707`, 1 = near self-oscillation).
    #[inline]
    #[allow(clippy::manual_clamp)]
    pub fn tick(&mut self, x: f32, cutoff_hz: f32, res: f32, sr: f32) -> SvfOut {
        let x = if x.is_finite() { x } else { 0.0 };
        let sr = if sr.is_finite() { sr.max(MIN_SR) } else { MIN_SR };
        // Unlike `clamp`, `max` then `min` turns a NaN cutoff into the lower bound.
        let fc = cutoff_hz.max(5.0).min(0.49 * sr);
        let g = crate::math::F32::tan_(PI * fc / sr);
        let k = (2.0 - 1.98 * res.max(0.0).min(1.0)).max(0.02);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        let hp = x - k * v1 - v2;
        SvfOut { lp: v2, bp: v1, hp }
    }
}

/// Output topology for [`LadderFilter`] (pole-mixing of the 4 transistor ladder stages).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LadderMode {
    /// Classic 24 dB/oct low-pass (Moog 4-pole ladder).
    #[default]
    Lp24,
    /// 18 dB/oct low-pass (3-pole tap).
    Lp18,
    /// 12 dB/oct low-pass (2-pole tap).
    Lp12,
    /// 6 dB/oct low-pass (1-pole tap).
    Lp6,
    /// 24 dB/oct high-pass (pole-mixed).
    Hp24,
    /// 12 dB/oct band-pass (pole-mixed, 2-pole HP + 2-pole LP).
    Bp12,
}

/// Zero-Delay-Feedback (ZDF) 24 dB/oct nonlinear transistor ladder filter.
///
/// Uses 4 cascaded TPT 1-pole integrators with per-stage `tanh` saturation, closed-form feedback
/// resolution, optional input drive, and passband gain compensation. Suitable for classic Moog-style
/// analog filters (including dual stereo ladder filters in semi-modular synths like Matriarch).
#[derive(Clone, Copy, Debug)]
pub struct LadderFilter {
    s: [f32; 4],
    sr: f32,
    mode: LadderMode,
    drive: f32,
    comp: f32,
}

impl LadderFilter {
    pub const fn new(sample_rate: f32) -> Self {
        Self {
            s: [0.0; 4],
            sr: sample_rate,
            mode: LadderMode::Lp24,
            drive: 1.0,
            comp: 0.5,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = sample_rate;
    }

    pub fn set_mode(&mut self, mode: LadderMode) {
        self.mode = mode;
    }

    pub fn mode(&self) -> LadderMode {
        self.mode
    }

    /// Sets pre-filter input drive (`1.0` = nominal, `> 1.0` = warmer transistor saturation).
    #[allow(clippy::manual_clamp)]
    pub fn set_drive(&mut self, drive: f32) {
        self.drive = drive.max(0.1).min(8.0);
    }

    /// Sets passband resonance gain compensation (`0.0` = classic Moog bass drop, `0.5` = balanced, `1.0` = full compensation).
    #[allow(clippy::manual_clamp)]
    pub fn set_compensation(&mut self, comp: f32) {
        self.comp = comp.max(0.0).min(1.0);
    }

    pub fn reset(&mut self) {
        self.s = [0.0; 4];
    }

    /// Processes one sample at `cutoff_hz` and `resonance` in `[0, 1.05]` (`>= 1.0` self-oscillates).
    #[inline]
    #[allow(clippy::manual_clamp)]
    pub fn tick(&mut self, x: f32, cutoff_hz: f32, resonance: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let sr = if self.sr.is_finite() {
            self.sr.max(MIN_SR)
        } else {
            MIN_SR
        };
        // Unlike `clamp`, `max` then `min` turns a NaN cutoff into the lower bound.
        let fc = cutoff_hz.max(10.0).min(0.45 * sr);
        // Bilinear pre-warped integrator gain g = tan(pi * fc / sr), clamped for high-cutoff stability.
        let g = crate::math::F32::tan_(PI * fc / sr).min(4.0);
        let g1 = g / (1.0 + g);
        let g2 = g1 * g1;
        let g3 = g2 * g1;
        let g4 = g2 * g2;

        // Classic 4-pole ladder self-oscillates at k = 4.0.
        let k = resonance.max(0.0).min(1.08) * 4.0;
        let input = x * self.drive;

        // Zero-delay feedback estimate from the 4 integrator states.
        let s_sum = g3 * self.s[0] + g2 * self.s[1] + g1 * self.s[2] + self.s[3];
        let u0 = (input * (1.0 + self.comp * k) - k * s_sum) / (1.0 + k * g4);
        let y0 = tanh_approx(u0);

        // 4 cascaded TPT 1-pole stages with gentle per-stage saturation.
        let mut stage = y0;
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let v = (stage - self.s[i]) * g1;
            let y = v + self.s[i];
            self.s[i] = y + v;
            stage = tanh_approx(y);
            out[i] = stage;
        }

        let mixed = match self.mode {
            LadderMode::Lp24 => out[3],
            LadderMode::Lp18 => out[2],
            LadderMode::Lp12 => out[1],
            LadderMode::Lp6 => out[0],
            // Pole-mixing coefficients for HP24 and BP12.
            LadderMode::Hp24 => y0 - 4.0 * out[0] + 6.0 * out[1] - 4.0 * out[2] + out[3],
            LadderMode::Bp12 => 4.0 * (out[1] - 2.0 * out[2] + out[3]),
        };
        mixed / self.drive.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_poles_identity_at_ratio_1() {
        let f = splat(0.5);
        let q = splat(0.7);
        let (f2, q2) = match_poles(f, q, 1.0);
        assert!((lane0(f2) - 0.5).abs() < 1e-4);
        assert!((lane0(q2) - 0.7).abs() < 1e-4);
    }

    #[test]
    fn ladder_passes_dc_and_attenuates_nyquist() {
        let mut f = LadderFilter::new(48_000.0);
        // DC response at 500 Hz cutoff
        let mut dc = 0.0;
        for _ in 0..2000 {
            dc = f.tick(0.2, 500.0, 0.0);
        }
        assert!((dc - 0.2).abs() < 0.02, "DC gain off: {dc}");

        // Nyquist alternating +0.2 / -0.2 should be heavily attenuated
        f.reset();
        let mut nyq_peak = 0.0f32;
        for i in 0..400 {
            let x = if i & 1 == 0 { 0.2 } else { -0.2 };
            let y = f.tick(x, 500.0, 0.0);
            if i > 200 {
                nyq_peak = nyq_peak.max(y.abs());
            }
        }
        assert!(nyq_peak < 1e-4, "Nyquist not attenuated: {nyq_peak}");
    }

    #[test]
    fn ladder_self_oscillates_and_stays_bounded() {
        let mut f = LadderFilter::new(48_000.0);
        // Kick with a tiny impulse and let it self-oscillate at resonance = 1.02
        let mut peak = 0.0f32;
        for i in 0..8000 {
            let x = if i == 0 { 0.05 } else { 0.0 };
            let y = f.tick(x, 1000.0, 1.02);
            assert!(y.is_finite());
            if i > 4000 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak > 0.05 && peak < 1.5, "self-oscillation peak={peak}");
    }

    #[test]
    fn svf_lp_hp_sum_sanity() {
        let mut svf = SvfFilter::new();
        let mut last = SvfOut::default();
        for _ in 0..2000 {
            last = svf.tick(0.5, 1000.0, 0.0, 48_000.0);
        }
        assert!((last.lp - 0.5).abs() < 1e-3);
        assert!(last.hp.abs() < 1e-3);
        assert!(last.bp.abs() < 1e-3);
    }

    #[test]
    fn filters_survive_bad_rates_and_cutoffs() {
        for sr in [
            f32::NAN,
            f32::NEG_INFINITY,
            -48_000.0,
            0.0,
            1.0,
            10.0,
            22.0,
            23.0,
            48_000.0,
            f32::INFINITY,
        ] {
            for cutoff in [f32::NAN, f32::NEG_INFINITY, 0.0, 1000.0, f32::INFINITY] {
                let mut svf = SvfFilter::new();
                let mut ladder = LadderFilter::new(48_000.0);
                ladder.set_sample_rate(sr);
                ladder.set_drive(f32::NAN);
                ladder.set_compensation(f32::NAN);
                let s0 = svf.tick(f32::NAN, cutoff, f32::NAN, sr);
                let l0 = ladder.tick(f32::NAN, cutoff, f32::NAN);
                assert!(s0.lp.is_finite() && s0.bp.is_finite() && s0.hp.is_finite() && l0.is_finite());
                ladder.set_drive(1.0);
                ladder.set_compensation(0.5);
                for i in 0..1000 {
                    let x = if i & 1 == 0 { 0.5 } else { -0.5 };
                    let s = svf.tick(x, cutoff, 0.5, sr);
                    let l = ladder.tick(x, cutoff, 0.5);
                    for y in [s.lp, s.bp, s.hp, l] {
                        assert!(y.abs() < 10.0, "sr={sr} cutoff={cutoff}: {y}");
                    }
                }
            }
        }
    }
}
