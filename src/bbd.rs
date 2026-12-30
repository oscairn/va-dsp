// SPDX-License-Identifier: AGPL-3.0-or-later
//! Stereo Analog Bucket-Brigade Device (BBD) Delay (`#![no_std]` + `alloc`; only making it and
//! changing its rate or parameters allocate).
//!
//! Models a dual-channel MN3005 analog BBD delay with independent L/R tap spacing, Stereo /
//! Ping-Pong feedback routing, clock-rate-dependent 2-pole low-pass darkening (longer delay times
//! naturally darken as the BBD clock rate drops), feedback HPF mud control, compander asymmetric
//! soft saturation, and dual-rate organic analog clock wobble/jitter.

#[cfg(feature = "alloc")]
use crate::filter::OnePole;
#[cfg(feature = "alloc")]
use crate::lfo::{Lfo, LfoWave};
#[cfg(feature = "alloc")]
use crate::math::one_pole;
use crate::saturator::tanh_approx;
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::vec;
use core::f32::consts::TAU;

/// Tunable analog component parameters for [`BbdDelay`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BbdParams {
    /// Clock-rate bandwidth product (`Hz * ms`): `fc = clamp(clock_bw_hz_ms / delay_ms, lpf_min_hz, lpf_max_hz)`.
    pub clock_bw_hz_ms: f32,
    /// Minimum BBD anti-aliasing/reconstruction LP cutoff at longest delay times (Hz).
    pub lpf_min_hz: f32,
    /// Maximum BBD anti-aliasing/reconstruction LP cutoff at shortest delay times (Hz).
    pub lpf_max_hz: f32,
    /// High-pass cutoff in the BBD feedback loop (Hz) to prevent low-end mud buildup.
    pub hpf_hz: f32,
    /// First-echo analog darkening blend (`0.0` = unfiltered tap 1, `0.85` = heavy 1-pole LP on tap 1).
    pub first_echo_damp: f32,
    /// Subtle analog clock wobble modulation depth (milliseconds).
    pub mod_depth_ms: f32,
    /// Subtle analog clock wobble modulation rate (Hz).
    pub mod_rate_hz: f32,
    /// Subtle secondary organic clock jitter depth (milliseconds; scaled to 0 if `mod_depth_ms == 0`).
    pub jitter_depth_ms: f32,
    /// Feedback compander soft-saturation drive.
    pub feedback_sat: f32,
    /// Subtle asymmetric compander warmth in the BBD feedback path (`0.0..=0.4`).
    pub compander_asym: f32,
    /// Minimum and maximum BBD delay time (milliseconds).
    pub min_ms: f32,
    pub max_ms: f32,
}

impl Default for BbdParams {
    fn default() -> Self {
        Self::mn3005_default()
    }
}

impl BbdParams {
    /// Musical dual-MN3005 analog BBD defaults.
    pub const fn mn3005_default() -> Self {
        Self {
            clock_bw_hz_ms: 920_000.0,
            lpf_min_hz: 1_250.0,
            lpf_max_hz: 7_200.0,
            hpf_hz: 75.0,
            first_echo_damp: 0.35,
            mod_depth_ms: 0.35,
            mod_rate_hz: 0.42,
            jitter_depth_ms: 0.06,
            feedback_sat: 1.35,
            compander_asym: 0.14,
            min_ms: 15.0,
            max_ms: 680.0,
        }
    }
}

#[cfg(feature = "alloc")]
#[inline(always)]
fn sanitize(x: f32, fallback: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        fallback
    }
}

/// Delay line length per channel: the power of two that holds the longest delay and its wobble at `sr`.
#[cfg(feature = "alloc")]
fn buf_len(sr: f32, params: &BbdParams) -> usize {
    let sr = sanitize(sr, 48_000.0).clamp(8_000.0, 384_000.0);
    let max_ms = sanitize(params.max_ms, 680.0).clamp(1.0, 4_000.0);
    let mod_depth = sanitize(params.mod_depth_ms, 0.0).clamp(0.0, 50.0);
    let jitter_depth = sanitize(params.jitter_depth_ms, 0.0).clamp(0.0, 50.0);
    let mod_max = if mod_depth > 0.0 { mod_depth + jitter_depth } else { 0.0 };
    (((max_ms + mod_max) * 0.001 * sr) as usize + 4)
        .max(32)
        .next_power_of_two()
}

/// Fast monotonic 1-pole LP coefficient `x / (1 + x)` where `x = 2*pi*fc/sr` (zero `exp` per sample).
#[inline(always)]
pub(crate) fn fast_lp_k(fc_hz: f32, inv_sr: f32) -> f32 {
    let x = TAU * fc_hz * inv_sr;
    x / (1.0 + x)
}

/// Asymmetric BBD compander soft saturation (zero at `0.0`, smooth warm compression with subtle even harmonics).
#[inline(always)]
pub(crate) fn compander_sat(x: f32, sat: f32, inv_sat: f32, asym: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() { 0.0 } else { x.signum() * inv_sat };
    }
    let u = (x * sat).clamp(-1e4, 1e4);
    let shaped = tanh_approx(u + asym * u * u / (1.0 + u.abs()));
    shaped * inv_sat
}

/// Linear-interpolated read from a power-of-two ring buffer.
#[inline(always)]
pub(crate) fn read_interp(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
    let d = delay_samples.clamp(1.0, (buf.len() - 2) as f32);
    let d_int = d as usize;
    let frac = d - d_int as f32;
    let mask = buf.len() - 1;
    let i0 = write_idx.wrapping_sub(d_int) & mask;
    let i1 = i0.wrapping_sub(1) & mask;
    buf[i0] + frac * (buf[i1] - buf[i0])
}

/// Stereo analog BBD delay processor.
#[cfg(feature = "alloc")]
pub struct BbdDelay {
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    lp1_l: OnePole,
    lp2_l: OnePole,
    lp1_r: OnePole,
    lp2_r: OnePole,
    hp_l: OnePole,
    hp_r: OnePole,
    hpf_k: f32,
    wobble_l: Lfo,
    wobble_r: Lfo,
    jitter_l: Lfo,
    jitter_r: Lfo,
    sr: f32,
    inv_sr: f32,
    smooth_time_l: f32,
    smooth_time_r: f32,
    time_slew: f32,
    tail_energy: f32,
}

#[cfg(feature = "alloc")]
impl BbdDelay {
    pub fn new(sample_rate: f32, params: &BbdParams) -> Self {
        let sr = sanitize(sample_rate, 48_000.0).clamp(8_000.0, 384_000.0);
        let mut wobble_l = Lfo::new(sr, 0xBBD1_0001);
        let mut wobble_r = Lfo::new(sr, 0xBBD2_0002);
        wobble_l.set_wave(LfoWave::Sine);
        wobble_r.set_wave(LfoWave::Sine);
        wobble_r.reset(0.25);

        let mut jitter_l = Lfo::new(sr, 0xBBD3_0003);
        let mut jitter_r = Lfo::new(sr, 0xBBD4_0004);
        jitter_l.set_wave(LfoWave::Triangle);
        jitter_r.set_wave(LfoWave::Triangle);
        jitter_r.reset(0.37);

        let len = buf_len(sr, params);
        let init_samples = (0.280 * sr).clamp(16.0, (len - 4) as f32);
        Self {
            buf_l: vec![0.0; len].into(),
            buf_r: vec![0.0; len].into(),
            write_idx: 0,
            lp1_l: OnePole::new(),
            lp2_l: OnePole::new(),
            lp1_r: OnePole::new(),
            lp2_r: OnePole::new(),
            hp_l: OnePole::new(),
            hp_r: OnePole::new(),
            hpf_k: one_pole(f64::from(params.hpf_hz), f64::from(sr)),
            wobble_l,
            wobble_r,
            jitter_l,
            jitter_r,
            sr,
            inv_sr: 1.0 / sr,
            smooth_time_l: init_samples,
            smooth_time_r: init_samples,
            time_slew: one_pole(12.0, f64::from(sr)),
            tail_energy: 0.0,
        }
    }

    /// The bytes its delay lines take at `sample_rate`, beside its own size.
    pub fn buffer_bytes(sample_rate: f32, params: &BbdParams) -> usize {
        2 * buf_len(sample_rate.max(8_000.0), params) * size_of::<f32>()
    }

    fn fit(&mut self, params: &BbdParams) {
        let len = buf_len(self.sr, params);
        if len != self.buf_l.len() {
            self.buf_l = vec![0.0; len].into();
            self.buf_r = vec![0.0; len].into();
            self.write_idx = 0;
        }
    }

    /// May allocate: not for the audio thread.
    pub fn set_sample_rate(&mut self, sample_rate: f32, params: &BbdParams) {
        self.sr = sanitize(sample_rate, 48_000.0).clamp(8_000.0, 384_000.0);
        self.inv_sr = 1.0 / self.sr;
        self.hpf_k = one_pole(f64::from(sanitize(params.hpf_hz, 75.0).max(1.0)), f64::from(self.sr));
        self.time_slew = one_pole(12.0, f64::from(self.sr));
        self.wobble_l.set_sample_rate(self.sr);
        self.wobble_r.set_sample_rate(self.sr);
        self.jitter_l.set_sample_rate(self.sr);
        self.jitter_r.set_sample_rate(self.sr);
        self.fit(params);
    }

    /// May allocate: not for the audio thread.
    pub fn update_params(&mut self, params: &BbdParams) {
        self.fit(params);
        self.hpf_k = one_pole(f64::from(sanitize(params.hpf_hz, 75.0).max(1.0)), f64::from(self.sr));
    }

    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lp1_l.reset();
        self.lp2_l.reset();
        self.lp1_r.reset();
        self.lp2_r.reset();
        self.hp_l.reset();
        self.hp_r.reset();
        self.wobble_l.reset(0.0);
        self.wobble_r.reset(0.25);
        self.jitter_l.reset(0.0);
        self.jitter_r.reset(0.37);
        self.tail_energy = 0.0;
    }

    /// Approximate wet tail amplitude for sleep detection.
    #[inline]
    pub fn tail_level(&self) -> f32 {
        self.tail_energy
    }

    #[inline]
    fn read_interp(buf: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
        read_interp(buf, write_idx, delay_samples)
    }

    /// Processes one stereo sample through the BBD delay.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        in_l: f32,
        in_r: f32,
        time_ms: f32,
        spacing: f32,
        feedback: f32,
        mix: f32,
        ping_pong: bool,
        params: &BbdParams,
    ) -> (f32, f32) {
        let min_ms = sanitize(params.min_ms, 15.0).max(0.5);
        let max_ms = sanitize(params.max_ms, 680.0).max(min_ms);
        let base_ms = sanitize(time_ms, min_ms).clamp(min_ms, max_ms);
        let sp = sanitize(spacing, 0.0).clamp(-0.5, 0.5);
        let (l_ms, r_ms) = (base_ms * (1.0 - sp), base_ms * (1.0 + sp));
        let in_l = sanitize(in_l, 0.0);
        let in_r = sanitize(in_r, 0.0);
        let (wet_l, wet_r) = self.tick_wet([in_l, in_r], [l_ms, r_ms], [feedback; 2], ping_pong, params);
        let m = sanitize(mix, 0.0).clamp(0.0, 1.0);
        let dry = 1.0 - m;
        (in_l * dry + wet_l * m, in_r * dry + wet_r * m)
    }

    /// One stereo sample of the echoes alone, with each side's input, time (ms) and feedback its own.
    #[inline]
    pub fn tick_wet(
        &mut self,
        [in_l, in_r]: [f32; 2],
        [l_ms, r_ms]: [f32; 2],
        feedback: [f32; 2],
        ping_pong: bool,
        params: &BbdParams,
    ) -> (f32, f32) {
        let in_l = sanitize(in_l, 0.0);
        let in_r = sanitize(in_r, 0.0);
        let min_ms = sanitize(params.min_ms, 15.0).max(0.5);
        let max_ms = sanitize(params.max_ms, 680.0).max(min_ms);
        let l_ms = sanitize(l_ms, min_ms).clamp(min_ms, max_ms);
        let r_ms = sanitize(r_ms, min_ms).clamp(min_ms, max_ms);

        let max_s = (self.buf_l.len() - 4) as f32;
        let target_l = (l_ms * 0.001 * self.sr).clamp(2.0, max_s);
        let target_r = (r_ms * 0.001 * self.sr).clamp(2.0, max_s);

        self.smooth_time_l += self.time_slew * (target_l - self.smooth_time_l);
        self.smooth_time_r += self.time_slew * (target_r - self.smooth_time_r);

        let mod_depth = sanitize(params.mod_depth_ms, 0.0).clamp(0.0, 50.0);
        let jitter_depth = sanitize(params.jitter_depth_ms, 0.0).clamp(0.0, 50.0);
        let mod_rate = sanitize(params.mod_rate_hz, 0.42).clamp(0.0, 20.0);
        let wob_samples = mod_depth * 0.001 * self.sr;
        let jit_samples = if mod_depth > 0.0 {
            jitter_depth * 0.001 * self.sr
        } else {
            0.0
        };
        let mod_l = self.wobble_l.tick(mod_rate) * wob_samples + self.jitter_l.tick(1.17) * jit_samples;
        let mod_r = self.wobble_r.tick(mod_rate * 1.07) * wob_samples + self.jitter_r.tick(1.31) * jit_samples;

        let raw_l = Self::read_interp(&self.buf_l, self.write_idx, self.smooth_time_l + mod_l);
        let raw_r = Self::read_interp(&self.buf_r, self.write_idx, self.smooth_time_r + mod_r);

        let lpf_min = sanitize(params.lpf_min_hz, 1_250.0).clamp(50.0, 0.45 * self.sr);
        let lpf_max = sanitize(params.lpf_max_hz, 7_200.0).clamp(lpf_min, 0.45 * self.sr);
        let bw = sanitize(params.clock_bw_hz_ms, 920_000.0).max(0.0);
        let smooth_ms_l = (self.smooth_time_l * self.inv_sr * 1_000.0).max(min_ms);
        let smooth_ms_r = (self.smooth_time_r * self.inv_sr * 1_000.0).max(min_ms);
        let fc_l = (bw / smooth_ms_l).clamp(lpf_min, lpf_max);
        let fc_r = (bw / smooth_ms_r).clamp(lpf_min, lpf_max);
        let k_l = fast_lp_k(fc_l, self.inv_sr);
        let k_r = fast_lp_k(fc_r, self.inv_sr);

        let k2_l = fast_lp_k((fc_l * 2.5).min(0.45 * self.sr), self.inv_sr);
        let k2_r = fast_lp_k((fc_r * 2.5).min(0.45 * self.sr), self.inv_sr);
        let lp1_l = self.lp1_l.tick_lp(raw_l, k_l);
        let lp2_l = self.lp2_l.tick_lp(lp1_l, k2_l);
        let lp1_r = self.lp1_r.tick_lp(raw_r, k_r);
        let lp2_r = self.lp2_r.tick_lp(lp1_r, k2_r);

        let damp1 = sanitize(params.first_echo_damp, 0.35).clamp(0.0, 0.85);
        let wet_l = raw_l * (1.0 - damp1) + lp1_l * damp1;
        let wet_r = raw_r * (1.0 - damp1) + lp1_r * damp1;

        let fb_sig_l = self.hp_l.tick_hp(lp2_l, self.hpf_k);
        let fb_sig_r = self.hp_r.tick_hp(lp2_r, self.hpf_k);

        let [fb_l, fb_r] = feedback.map(|f| sanitize(f, 0.0).clamp(0.0, 0.98));
        let sat = sanitize(params.feedback_sat, 1.35).clamp(0.1, 16.0);
        let inv_sat = 1.0 / sat;
        let asym = sanitize(params.compander_asym, 0.14).clamp(0.0, 0.4);

        let (write_l, write_r) = if ping_pong {
            let mono_in = 0.5 * (in_l + in_r);
            let wl = compander_sat(mono_in + fb_sig_r * fb_r, sat, inv_sat, asym);
            let wr = compander_sat(fb_sig_l * fb_l, sat, inv_sat, asym);
            (wl, wr)
        } else {
            let wl = compander_sat(in_l + fb_sig_l * fb_l, sat, inv_sat, asym);
            let wr = compander_sat(in_r + fb_sig_r * fb_r, sat, inv_sat, asym);
            (wl, wr)
        };

        self.buf_l[self.write_idx] = write_l;
        self.buf_r[self.write_idx] = write_r;
        self.write_idx = (self.write_idx + 1) & (self.buf_l.len() - 1);

        let wet_peak = wet_l.abs().max(wet_r.abs());
        self.tail_energy = self.tail_energy * 0.9995 + wet_peak * 0.0005;

        (wet_l, wet_r)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn the_longest_delay_lasts_as_long_at_every_rate() {
        let p = BbdParams {
            mod_depth_ms: 0.0,
            ..BbdParams::default()
        };
        for sr in [44_100.0f32, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
            let mut d = BbdDelay::new(sr, &p);
            assert_eq!(BbdDelay::buffer_bytes(sr, &p), 4 * (d.buf_l.len() + d.buf_r.len()));
            for _ in 0..sr as usize {
                d.tick(0.0, 0.0, 680.0, 0.0, 0.0, 1.0, false, &p);
            }
            let echo = (0..sr as usize).find(|&i| {
                d.tick(if i == 0 { 0.8 } else { 0.0 }, 0.0, 680.0, 0.0, 0.0, 1.0, false, &p)
                    .0
                    .abs()
                    > 0.05
            });
            let ms = echo.expect("an echo") as f32 / sr * 1000.0;
            assert!((ms - 680.0).abs() < 0.5, "{ms} ms at {sr} Hz");
        }
    }

    #[test]
    fn bbd_stereo_and_ping_pong_delay_echoes() {
        let p = BbdParams::default();
        let sr = 48_000.0;
        let mut d = BbdDelay::new(sr, &p);

        let mut first_l = None;
        let mut first_r = None;
        for i in 0..8000 {
            let inp = if i == 0 { 0.8 } else { 0.0 };
            let (l, r) = d.tick(inp, inp, 30.0, 0.0, 0.6, 1.0, true, &p);
            assert!(l.is_finite() && r.is_finite());
            if i > 10 && first_l.is_none() && l.abs() > 0.05 {
                first_l = Some(i);
            }
            if i > 10 && first_r.is_none() && r.abs() > 0.05 {
                first_r = Some(i);
            }
        }
        let fl = first_l.expect("ping-pong left echo");
        let fr = first_r.expect("ping-pong right echo");
        assert!(
            fr > fl + 500,
            "right echo ({fr}) should follow left echo ({fl}) in ping-pong"
        );

        d.reset();
        let mut l_hit = None;
        let mut r_hit = None;
        for i in 0..8000 {
            let inp = if i == 0 { 0.8 } else { 0.0 };
            let (l, r) = d.tick(inp, inp, 40.0, 0.25, 0.4, 1.0, false, &p);
            if i > 10 && l_hit.is_none() && l.abs() > 0.05 {
                l_hit = Some(i);
            }
            if i > 10 && r_hit.is_none() && r.abs() > 0.05 {
                r_hit = Some(i);
            }
        }
        assert!(r_hit.unwrap() > l_hit.unwrap() + 100, "spacing should offset R after L");
    }

    #[test]
    fn bbd_longer_delay_times_darken_high_frequencies_naturally() {
        let p = BbdParams {
            mod_depth_ms: 0.0,
            ..BbdParams::default()
        };
        let sr = 48_000.0;
        let measure_hf_echo = |delay_ms: f32| {
            let mut d = BbdDelay::new(sr, &p);
            for _ in 0..24_000 {
                d.tick(0.0, 0.0, delay_ms, 0.0, 0.0, 1.0, false, &p);
            }
            let burst = (0.030 * sr) as usize;
            let delay_s = (delay_ms * 0.001 * sr) as usize;
            let total = delay_s * 3;
            let mut second_repeat_energy = 0.0f32;
            for i in 0..total {
                let x = if i < burst {
                    crate::math::F32::sin_(TAU * 4_000.0 * i as f32 / sr) * 0.5
                } else {
                    0.0
                };
                let (l, _) = d.tick(x, x, delay_ms, 0.0, 0.75, 1.0, false, &p);
                if i >= delay_s * 2 && i < delay_s * 2 + burst {
                    second_repeat_energy += l * l;
                }
            }
            second_repeat_energy
        };
        let short_hf = measure_hf_echo(60.0);
        let long_hf = measure_hf_echo(520.0);
        assert!(
            short_hf > long_hf * 2.5,
            "60 ms BBD ({short_hf}) should preserve much more 4 kHz energy than 520 ms ({long_hf})"
        );
    }

    #[test]
    fn bbd_survives_degenerate_params_rates_and_non_finite_inputs() {
        let tiny = BbdParams {
            min_ms: 50.0,
            max_ms: 0.0, // smaller than min_ms and too tiny for 16-sample init without floor
            lpf_min_hz: 8_000.0,
            lpf_max_hz: 1_000.0,
            mod_depth_ms: 0.0,
            ..BbdParams::default()
        };
        let mut d = BbdDelay::new(8_000.0, &tiny);
        let (l, r) = d.tick(
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            false,
            &tiny,
        );
        assert!(l.is_finite() && r.is_finite());

        // Subsequent normal audio must remain finite (no poisoned state).
        let p = BbdParams::default();
        d.set_sample_rate(48_000.0, &p);
        for _ in 0..256 {
            let (l, r) = d.tick(0.25, -0.25, 40.0, 0.0, 0.5, 0.5, false, &p);
            assert!(l.is_finite() && r.is_finite(), "poisoned: ({l}, {r})");
        }
        assert!(compander_sat(f32::INFINITY, 1.35, 1.0 / 1.35, 0.14).is_finite());
    }
}
