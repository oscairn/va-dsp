// SPDX-License-Identifier: AGPL-3.0-or-later
//! Zero-allocation `#![no_std]` 3-phase 120° BBD Ensemble Chorus.
//!
//! Built on [`crate::bbd`]'s anti-aliasing/reconstruction filter coefficients, asymmetric compander
//! soft-saturation, and fractional delay-line interpolation. Three parallel BBD delay lines are
//! modulated by a dual-LFO (slow chorus + fast vibrato) locked at exact 0° / 120° / 240° phase
//! offsets, then summed through a mono-compatible 3-tap stereo matrix:
//!
//! - `L_wet = (tap0 + 0.5 * tap1) * (2 / 3)`
//! - `R_wet = (tap2 + 0.5 * tap1) * (2 / 3)`
//!
//! Two APIs are provided:
//! - [`EnsembleChorusCore`]: tiny (~240-byte) stateful processor operating on caller-supplied
//!   delay memory (`tick_with_buf` / `tick_with_lines`), ideal for host-managed memory arenas.
//! - [`EnsembleChorus`]: self-contained fixed-buffer wrapper (`const N: usize = 4096` samples per
//!   BBD line) with zero heap allocation.

use crate::bbd::{compander_sat, fast_lp_k, read_interp};
use crate::filter::OnePole;
use crate::math::one_pole;
use core::f32::consts::FRAC_PI_2;

/// Default per-line ring buffer length in samples (power of two; ~85 ms at 48 kHz, ~42 ms at 96 kHz).
pub const DEFAULT_LINE_LEN: usize = 4096;

/// Normalization gain for the 3-tap stereo matrix `L = tap0 + 0.5*tap1`, `R = tap2 + 0.5*tap1`.
/// Ensures unity peak gain for correlated signals and exact `(tap0 + tap1 + tap2) / 3` in mono sum.
const MATRIX_NORM: f32 = 2.0 / 3.0;

/// Exact 120° phase offsets in normalized turns `[0, 1)`.
const PHASE_OFFSETS: [f32; 3] = [0.0, 1.0 / 3.0, 2.0 / 3.0];

/// Data-driven parameters for [`EnsembleChorus`] and [`EnsembleChorusCore`].
///
/// Contains only plain numeric DSP parameters; all voicing and preset choices live in caller data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnsembleParams {
    /// Center delay time of the three BBD lines in milliseconds (clamped to `1.0..=30.0`).
    pub delay_center_ms: f32,
    /// Slow chorus LFO rate in Hz (clamped to `0.0..=20.0`).
    pub slow_rate_hz: f32,
    /// Slow chorus LFO peak modulation depth in milliseconds (clamped to `0.0..=10.0`).
    pub slow_depth_ms: f32,
    /// Fast vibrato LFO rate in Hz (clamped to `0.0..=40.0`).
    pub fast_rate_hz: f32,
    /// Fast vibrato LFO peak modulation depth in milliseconds (clamped to `0.0..=5.0`).
    pub fast_depth_ms: f32,
    /// BBD anti-aliasing and reconstruction low-pass cutoff in Hz (clamped to `400.0..=0.45*sr`).
    pub bbd_bandwidth_hz: f32,
    /// Analog BBD compander warmth / soft-saturation drive (`0.0` = clean bypass, `0.01..=4.0`).
    pub warmth_drive: f32,
    /// Wet/dry mix (`0.0` = 100% dry, `1.0` = 100% wet).
    pub mix: f32,
}

impl Default for EnsembleParams {
    fn default() -> Self {
        Self {
            delay_center_ms: 7.0,
            slow_rate_hz: 0.6,
            slow_depth_ms: 1.8,
            fast_rate_hz: 6.0,
            fast_depth_ms: 0.35,
            bbd_bandwidth_hz: 4_800.0,
            warmth_drive: 1.25,
            mix: 0.5,
        }
    }
}

#[inline(always)]
fn sanitize(x: f32, fallback: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        fallback
    }
}

#[inline(always)]
fn wrap_unit(mut p: f32) -> f32 {
    if !p.is_finite() {
        return 0.0;
    }
    p -= (p as i32) as f32;
    if p < 0.0 {
        p += 1.0;
    }
    if p >= 1.0 {
        p -= 1.0;
    }
    p
}

/// Fast `no_std` sine for normalized phase `ph` in `[0, 1)` (odd polynomial on triangle, ~2e-6 error).
#[inline(always)]
fn fast_sine_turns(ph: f32) -> f32 {
    let p = wrap_unit(ph);
    let q = wrap_unit(p + 0.25);
    let tri = 1.0 - 4.0 * (q - 0.5).abs();
    let x2 = tri * tri;
    let poly = x2 * (x2 * -4.6817e-3 + 7.96926e-2) - 0.645964;
    tri * (x2 * poly + FRAC_PI_2)
}

/// Stateless-buffer core of the 3-phase 120° BBD ensemble chorus.
///
/// Holds all filter states and dual-LFO phase accumulators without owning the delay buffers,
/// allowing callers to supply an external memory arena (see [`Self::memory_len`]).
#[derive(Clone, Copy, Debug)]
pub struct EnsembleChorusCore {
    sr: f32,
    inv_sr: f32,
    write_idx: usize,
    slow_phase: f32,
    fast_phase: f32,
    smooth_center_ms: f32,
    center_slew: f32,
    hpf_k: f32,
    pre_lp: [OnePole; 3],
    post_lp1: [OnePole; 3],
    post_lp2: [OnePole; 3],
    out_hp: [OnePole; 3],
    tail_energy: f32,
}

impl EnsembleChorusCore {
    /// Creates a new ensemble chorus core at `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        let sr = sanitize(sample_rate, 48_000.0).max(8_000.0);
        Self {
            sr,
            inv_sr: 1.0 / sr,
            write_idx: 0,
            slow_phase: 0.0,
            fast_phase: 0.0,
            smooth_center_ms: EnsembleParams::default().delay_center_ms,
            center_slew: one_pole(15.0, f64::from(sr)),
            hpf_k: one_pole(18.0, f64::from(sr)),
            pre_lp: [OnePole::new(); 3],
            post_lp1: [OnePole::new(); 3],
            post_lp2: [OnePole::new(); 3],
            out_hp: [OnePole::new(); 3],
            tail_energy: 0.0,
        }
    }

    /// Required power-of-two length (in `f32` samples) for one BBD delay line at `sample_rate`
    /// supporting delays up to `max_delay_ms`.
    pub fn line_len(sample_rate: f32, max_delay_ms: f32) -> usize {
        let sr = sanitize(sample_rate, 48_000.0).max(8_000.0);
        let max_ms = sanitize(max_delay_ms, 30.0).clamp(5.0, 100.0);
        (((max_ms * 0.001 * sr) as usize) + 8).max(64).next_power_of_two()
    }

    /// Total `f32` buffer length needed for [`Self::tick_with_buf`] (three equal BBD lines).
    pub fn memory_len(sample_rate: f32, max_delay_ms: f32) -> usize {
        3 * Self::line_len(sample_rate, max_delay_ms)
    }

    /// Updates sample-rate-dependent coefficients without allocating.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = sanitize(sample_rate, 48_000.0).max(8_000.0);
        self.inv_sr = 1.0 / self.sr;
        self.center_slew = one_pole(15.0, f64::from(self.sr));
        self.hpf_k = one_pole(18.0, f64::from(self.sr));
    }

    /// Resets all filter states, LFO phases, and write pointer (caller should zero external buffers).
    pub fn reset(&mut self) {
        self.write_idx = 0;
        self.slow_phase = 0.0;
        self.fast_phase = 0.0;
        self.pre_lp = [OnePole::new(); 3];
        self.post_lp1 = [OnePole::new(); 3];
        self.post_lp2 = [OnePole::new(); 3];
        self.out_hp = [OnePole::new(); 3];
        self.tail_energy = 0.0;
    }

    /// Snaps the internal center-delay smoother immediately (for initialization / preset load).
    pub fn snap_delay_center(&mut self, delay_center_ms: f32) {
        self.smooth_center_ms = sanitize(delay_center_ms, 7.0).clamp(1.0, 30.0);
    }

    /// Approximate wet tail amplitude for sleep / idle detection.
    #[inline]
    pub fn tail_level(&self) -> f32 {
        self.tail_energy
    }

    /// Processes one stereo sample using a single contiguous buffer split into 3 power-of-two lines.
    ///
    /// If `buf` is shorter than `3 * 64` or its per-line length is not a power of two, passes the
    /// sanitized dry input through safely without panicking.
    #[inline]
    pub fn tick_with_buf(&mut self, in_l: f32, in_r: f32, params: &EnsembleParams, buf: &mut [f32]) -> (f32, f32) {
        let line_len = buf.len() / 3;
        if line_len < 64 || !line_len.is_power_of_two() {
            return (sanitize(in_l, 0.0), sanitize(in_r, 0.0));
        }
        let (l0, rest) = buf.split_at_mut(line_len);
        let (l1, rest) = rest.split_at_mut(line_len);
        let l2 = &mut rest[..line_len];
        self.tick_with_lines(in_l, in_r, params, [l0, l1, l2])
    }

    /// Processes one stereo sample using three equal-length power-of-two BBD delay lines.
    #[inline]
    pub fn tick_with_lines(
        &mut self,
        in_l: f32,
        in_r: f32,
        params: &EnsembleParams,
        lines: [&mut [f32]; 3],
    ) -> (f32, f32) {
        let dry_l = sanitize(in_l, 0.0);
        let dry_r = sanitize(in_r, 0.0);

        let line_len = lines[0].len();
        if line_len < 64 || !line_len.is_power_of_two() || lines[1].len() != line_len || lines[2].len() != line_len {
            return (dry_l, dry_r);
        }

        let center_ms = sanitize(params.delay_center_ms, 7.0).clamp(1.0, 30.0);
        let slow_hz = sanitize(params.slow_rate_hz, 0.6).clamp(0.0, 20.0);
        let slow_depth_ms = sanitize(params.slow_depth_ms, 1.8).clamp(0.0, 10.0);
        let fast_hz = sanitize(params.fast_rate_hz, 6.0).clamp(0.0, 40.0);
        let fast_depth_ms = sanitize(params.fast_depth_ms, 0.35).clamp(0.0, 5.0);
        let bw_hz = sanitize(params.bbd_bandwidth_hz, 4_800.0).clamp(400.0, 0.45 * self.sr);
        let drive = sanitize(params.warmth_drive, 1.25).clamp(0.0, 4.0);
        let mix = sanitize(params.mix, 0.5).clamp(0.0, 1.0);

        self.smooth_center_ms += self.center_slew * (center_ms - self.smooth_center_ms);

        // Advance dual master LFO phases (slow chorus + fast vibrato).
        self.slow_phase = wrap_unit(self.slow_phase + slow_hz * self.inv_sr);
        self.fast_phase = wrap_unit(self.fast_phase + fast_hz * self.inv_sr);

        let pre_k = fast_lp_k(bw_hz, self.inv_sr);
        let post_k1 = fast_lp_k(bw_hz, self.inv_sr);
        let post_k2 = fast_lp_k((bw_hz * 1.6).min(0.45 * self.sr), self.inv_sr);

        let sat_active = drive > 0.01;
        let inv_drive = if sat_active { 1.0 / drive } else { 1.0 };
        let asym = if sat_active {
            0.08 * (drive / (1.0 + drive))
        } else {
            0.0
        };

        let mask = line_len - 1;
        let write_idx = self.write_idx & mask;
        let max_delay_samples = (line_len - 2) as f32;
        let ms_to_samples = 0.001 * self.sr;

        // Stereo-preserving 3-tap feed: identical to mono sum for mono inputs, preserves L/R image for stereo inputs.
        let line_inputs = [dry_l, 0.5 * (dry_l + dry_r), dry_r];
        let mut taps = [0.0f32; 3];

        for i in 0..3 {
            let phase_off = PHASE_OFFSETS[i];
            let lfo_slow = fast_sine_turns(self.slow_phase + phase_off);
            let lfo_fast = fast_sine_turns(self.fast_phase + phase_off);

            let delay_ms = (self.smooth_center_ms + lfo_slow * slow_depth_ms + lfo_fast * fast_depth_ms).max(0.5);
            let delay_samples = (delay_ms * ms_to_samples).clamp(1.0, max_delay_samples);

            // Read modulated BBD tap + 2-pole reconstruction LP + gentle DC-blocking HPF.
            let raw = read_interp(lines[i], write_idx, delay_samples);
            let lp1 = self.post_lp1[i].tick_lp(raw, post_k1);
            let lp2 = self.post_lp2[i].tick_lp(lp1, post_k2);
            taps[i] = self.out_hp[i].tick_hp(lp2, self.hpf_k);

            // Anti-aliasing LP + BBD compander soft saturation into the delay line.
            let aa = self.pre_lp[i].tick_lp(line_inputs[i], pre_k);
            let written = if sat_active {
                compander_sat(aa, drive, inv_drive, asym)
            } else {
                aa
            };
            lines[i][write_idx] = written;
        }

        self.write_idx = (write_idx + 1) & mask;

        // 3-tap stereo matrix: L = tap0 + 0.5*tap1, R = tap2 + 0.5*tap1 (unity-normalized).
        let wet_l = (taps[0] + 0.5 * taps[1]) * MATRIX_NORM;
        let wet_r = (taps[2] + 0.5 * taps[1]) * MATRIX_NORM;

        let wet_peak = wet_l.abs().max(wet_r.abs());
        self.tail_energy = self.tail_energy * 0.9995 + wet_peak * 0.0005;

        let dry_gain = 1.0 - mix;
        (dry_l * dry_gain + wet_l * mix, dry_r * dry_gain + wet_r * mix)
    }
}

/// Self-contained `#![no_std]`, zero-allocation 3-phase 120° BBD ensemble chorus.
///
/// `N` is the per-line delay buffer length in samples and must be a power of two `>= 64`
/// (defaults to [`DEFAULT_LINE_LEN`] = `4096`).
pub struct EnsembleChorus<const N: usize = DEFAULT_LINE_LEN> {
    core: EnsembleChorusCore,
    lines: [[f32; N]; 3],
}

impl<const N: usize> EnsembleChorus<N> {
    /// Creates a new zero-allocation ensemble chorus at `sample_rate` Hz.
    ///
    /// # Panics
    /// Compile-time invariant: `N` must be a power of two `>= 64`.
    pub fn new(sample_rate: f32) -> Self {
        const {
            assert!(
                N >= 64 && N.is_power_of_two(),
                "EnsembleChorus line length N must be a power of two >= 64"
            )
        };
        Self {
            core: EnsembleChorusCore::new(sample_rate),
            lines: [[0.0; N]; 3],
        }
    }

    /// Updates sample-rate-dependent coefficients without allocating.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.core.set_sample_rate(sample_rate);
    }

    /// Clears all delay lines, filter states, and LFO phases.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.fill(0.0);
        }
        self.core.reset();
    }

    /// Snaps the internal center-delay smoother immediately (for initialization / preset load).
    pub fn snap_delay_center(&mut self, delay_center_ms: f32) {
        self.core.snap_delay_center(delay_center_ms);
    }

    /// Approximate wet tail amplitude for sleep / idle detection.
    #[inline]
    pub fn tail_level(&self) -> f32 {
        self.core.tail_level()
    }

    /// Processes one stereo sample through the 3-phase 120° BBD ensemble chorus.
    #[inline]
    pub fn tick(&mut self, in_l: f32, in_r: f32, params: &EnsembleParams) -> (f32, f32) {
        let [l0, l1, l2] = &mut self.lines;
        self.core.tick_with_lines(in_l, in_r, params, [l0, l1, l2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::TAU;

    #[test]
    fn dc_nan_inf_stability() {
        let params = EnsembleParams {
            mix: 1.0,
            ..EnsembleParams::default()
        };
        let mut ens = EnsembleChorus::<DEFAULT_LINE_LEN>::new(48_000.0);

        // Sustained DC input must remain finite and settle cleanly via the DC blocker.
        let mut last_l = 0.0f32;
        let mut last_r = 0.0f32;
        for _ in 0..48_000 {
            let (l, r) = ens.tick(0.75, 0.75, &params);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() < 2.0 && r.abs() < 2.0);
            last_l = l;
            last_r = r;
        }
        assert!(
            last_l.abs() < 0.05 && last_r.abs() < 0.05,
            "DC should settle: ({last_l}, {last_r})"
        );

        // Non-finite inputs and parameters must never poison internal state.
        let bad_params = EnsembleParams {
            delay_center_ms: f32::NAN,
            slow_rate_hz: f32::INFINITY,
            slow_depth_ms: f32::NEG_INFINITY,
            fast_rate_hz: f32::NAN,
            fast_depth_ms: f32::INFINITY,
            bbd_bandwidth_hz: f32::NAN,
            warmth_drive: f32::INFINITY,
            mix: f32::NAN,
        };
        for &(x, y) in &[(f32::NAN, f32::NAN), (f32::INFINITY, f32::NEG_INFINITY), (1e30, -1e30)] {
            let (l, r) = ens.tick(x, y, &bad_params);
            assert!(l.is_finite() && r.is_finite());
        }

        // Subsequent clean audio must produce finite, bounded output.
        for i in 0..2048 {
            let x = crate::math::F32::sin_(TAU * 440.0 * i as f32 / 48_000.0) * 0.5;
            let (l, r) = ens.tick(x, x, &params);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() < 2.0 && r.abs() < 2.0);
        }
    }

    #[test]
    fn sample_rate_scaling_preserves_delay_ms() {
        let params = EnsembleParams {
            delay_center_ms: 8.0,
            slow_depth_ms: 0.0,
            fast_depth_ms: 0.0,
            bbd_bandwidth_hz: 12_000.0,
            warmth_drive: 0.0,
            mix: 1.0,
            ..EnsembleParams::default()
        };
        for sr in [44_100.0f32, 48_000.0, 96_000.0] {
            let mut ens = EnsembleChorus::<DEFAULT_LINE_LEN>::new(sr);
            ens.snap_delay_center(params.delay_center_ms);

            let n = (0.025 * sr) as usize;
            let mut peak_idx = 0usize;
            let mut peak_val = 0.0f32;
            for i in 0..n {
                let x = if i == 0 { 1.0 } else { 0.0 };
                let (l, r) = ens.tick(x, x, &params);
                assert!(l.is_finite() && r.is_finite());
                let mag = l.abs().max(r.abs());
                if mag > peak_val {
                    peak_val = mag;
                    peak_idx = i;
                }
            }
            let measured_ms = peak_idx as f32 / sr * 1_000.0;
            assert!(
                (measured_ms - params.delay_center_ms).abs() < 0.75,
                "sr={sr}: expected ~{} ms, got {measured_ms} ms (peak={peak_val})",
                params.delay_center_ms
            );
        }
    }

    #[test]
    fn stereo_decorrelation_and_mono_sum_safety() {
        let sr = 48_000.0;
        let params = EnsembleParams {
            delay_center_ms: 7.5,
            slow_rate_hz: 0.65,
            slow_depth_ms: 2.0,
            fast_rate_hz: 6.0,
            fast_depth_ms: 0.4,
            bbd_bandwidth_hz: 5_000.0,
            warmth_drive: 1.2,
            mix: 1.0,
        };
        let mut ens = EnsembleChorus::<DEFAULT_LINE_LEN>::new(sr);
        ens.snap_delay_center(params.delay_center_ms);

        // Warm up past initial delay latency.
        let warmup = 2_048usize;
        let measure = 48_000usize;
        let mut sum_l2 = 0.0f64;
        let mut sum_r2 = 0.0f64;
        let mut sum_lr = 0.0f64;
        let mut sum_diff2 = 0.0f64;
        let mut sum_mono2 = 0.0f64;

        for i in 0..(warmup + measure) {
            let t = i as f32 / sr;
            // Rich harmonic input (fundamental + 2nd + 3rd harmonic).
            let x = 0.35 * crate::math::F32::sin_(TAU * 220.0 * t)
                + 0.25 * crate::math::F32::sin_(TAU * 440.0 * t)
                + 0.15 * crate::math::F32::sin_(TAU * 660.0 * t);
            let (l, r) = ens.tick(x, x, &params);
            assert!(l.is_finite() && r.is_finite());

            if i >= warmup {
                let lf = f64::from(l);
                let rf = f64::from(r);
                let mono = 0.5 * (lf + rf);
                let diff = 0.5 * (lf - rf);
                sum_l2 += lf * lf;
                sum_r2 += rf * rf;
                sum_lr += lf * rf;
                sum_diff2 += diff * diff;
                sum_mono2 += mono * mono;
            }
        }

        let corr = sum_lr / crate::math::F64::sqrt_(sum_l2 * sum_r2);
        let avg_side = 0.5 * (sum_l2 + sum_r2);
        assert!(
            sum_diff2 > avg_side * 0.05,
            "3-phase chorus should produce substantial stereo width (diff2={sum_diff2}, avg_side={avg_side})"
        );
        assert!(corr < 0.92, "L and R should be decorrelated (corr={corr:.4})");
        assert!(
            sum_mono2 > avg_side * 0.25,
            "mono sum must not cancel destructively (mono2={sum_mono2}, avg_side={avg_side})"
        );
    }

    #[test]
    fn core_and_fixed_wrapper_match_bit_for_bit() {
        let sr = 48_000.0;
        let params = EnsembleParams::default();
        let mut fixed = EnsembleChorus::<1024>::new(sr);
        let mut core = EnsembleChorusCore::new(sr);
        let mut buf = [0.0f32; 3 * 1024];

        for i in 0..4_000 {
            let x = crate::math::F32::sin_(TAU * 330.0 * i as f32 / sr) * 0.4;
            let y = crate::math::F32::sin_(TAU * 495.0 * i as f32 / sr) * 0.4;
            let (fl, fr) = fixed.tick(x, y, &params);
            let (cl, cr) = core.tick_with_buf(x, y, &params, &mut buf);
            assert_eq!(fl.to_bits(), cl.to_bits());
            assert_eq!(fr.to_bits(), cr.to_bits());
        }
    }
}
