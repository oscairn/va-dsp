// SPDX-License-Identifier: AGPL-3.0-or-later
//! Nonlinear 24 dB/oct transistor ladder filter (`#![no_std]`, zero allocations).
//!
//! Zero-Delay-Feedback (ZDF/TPT) 4-pole transistor ladder with per-stage `tanh` saturation inside
//! the feedback loop, passband bass compensation, smooth musical self-oscillation above ~75%
//! resonance, and pole-mixing (`LP24`/`LP18`/`LP12`/`LP6`/`HP24`/`BP12`).

use crate::filter::LadderMode;
use crate::math::F32;
use crate::saturator::tanh_approx;
use core::f32::consts::PI;

const MIN_SR: f32 = 25.0;

/// Nonlinear 24 dB/oct ZDF transistor ladder filter.
#[derive(Clone, Copy, Debug)]
pub struct AnalogLadder {
    s: [f32; 4],
    sr: f32,
    mode: LadderMode,
    drive: f32,
    comp: f32,
    stage_sat: f32,
    fb_sat: f32,
    /// Tiny deterministic phase flip for thermal self-oscillation startup when `k > 3.85`.
    seed_sign: f32,
}

impl AnalogLadder {
    pub const fn new(sample_rate: f32) -> Self {
        Self {
            s: [0.0; 4],
            sr: sample_rate,
            mode: LadderMode::Lp24,
            drive: 1.35,
            comp: 0.28,
            stage_sat: 0.65,
            fb_sat: 0.72,
            seed_sign: 1.0,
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

    /// Pre-filter input drive (`1.0` = nominal, `> 1.0` = warmer transistor saturation).
    #[allow(clippy::manual_clamp)]
    pub fn set_drive(&mut self, drive: f32) {
        self.drive = drive.max(0.1).min(8.0);
    }

    /// Passband resonance gain compensation (`0.0` = classic Moog bass drop, `0.28` = Matriarch balance).
    #[allow(clippy::manual_clamp)]
    pub fn set_compensation(&mut self, comp: f32) {
        self.comp = comp.max(0.0).min(1.0);
    }

    /// Per-stage transistor thermal saturation scale (`0.25..=2.5`; higher = earlier warm compression).
    #[allow(clippy::manual_clamp)]
    pub fn set_saturation(&mut self, stage_sat: f32, fb_sat: f32) {
        self.stage_sat = stage_sat.max(0.25).min(2.5);
        self.fb_sat = fb_sat.max(0.25).min(2.5);
    }

    pub fn reset(&mut self) {
        self.s = [0.0; 4];
        self.seed_sign = 1.0;
    }

    /// Processes one sample at `cutoff_hz` and internal `resonance` (`>= 1.0` self-oscillates).
    #[inline]
    #[allow(clippy::manual_clamp)]
    pub fn tick(&mut self, x: f32, cutoff_hz: f32, resonance: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let sr = if self.sr.is_finite() {
            self.sr.max(MIN_SR)
        } else {
            MIN_SR
        };
        let fc = cutoff_hz.max(10.0).min(0.45 * sr);
        let g = F32::tan_(PI * fc / sr).min(4.0);
        let g1 = g / (1.0 + g);
        let g2 = g1 * g1;
        let g3 = g2 * g1;
        let g4 = g2 * g2;

        // 4-pole ladder self-oscillates cleanly at k = 4.0.
        let k = resonance.max(0.0).min(1.15) * 4.0;
        let mut input = x * self.drive;

        // Subtle deterministic thermal startup noise only in the self-oscillation zone,
        // keeping idle output exact zero at normal resonance for host sleep detection.
        if k > 3.85 {
            self.seed_sign = -self.seed_sign;
            input += self.seed_sign * 1.5e-5;
        }

        let st_s = self.stage_sat;
        let inv_st_s = 1.0 / st_s;
        let fb_s = self.fb_sat;
        let inv_fb_s = 1.0 / fb_s;

        // Passband bass compensation (LP/BP only; HP24 has no low-end drop to restore).
        let comp_eff = if self.mode == LadderMode::Hp24 { 0.0 } else { self.comp };

        // Zero-delay feedback estimate with gentle feedback transistor saturation.
        let s_sum = g3 * self.s[0] + g2 * self.s[1] + g1 * self.s[2] + self.s[3];
        let fb = tanh_approx(s_sum * fb_s) * inv_fb_s;
        let u0 = (input * (1.0 + comp_eff * k) - k * fb) / (1.0 + k * g4);
        let y0 = tanh_approx(u0 * st_s) * inv_st_s;

        // 4 cascaded TPT 1-pole stages with per-stage nonlinear tanh saturation inside the loop.
        let mut stage = y0;
        let mut out = [0.0f32; 4];
        for (s, o) in self.s.iter_mut().zip(&mut out) {
            let v = (stage - *s) * g1;
            let y = v + *s;
            let next_s = y + v;
            *s = if next_s.abs() < 1e-20 { 0.0 } else { next_s };
            stage = tanh_approx(y * st_s) * inv_st_s;
            *o = stage;
        }

        let mixed = match self.mode {
            LadderMode::Lp24 => out[3],
            LadderMode::Lp18 => out[2],
            LadderMode::Lp12 => out[1],
            LadderMode::Lp6 => out[0],
            LadderMode::Hp24 => y0 - 4.0 * out[0] + 6.0 * out[1] - 4.0 * out[2] + out[3],
            LadderMode::Bp12 => 4.0 * (out[1] - 2.0 * out[2] + out[3]),
        };

        // Gentle drive normalization so pushing drive warms and thickens without crushing level.
        let out_norm = 1.0 + (self.drive - 1.0).max(0.0) * 0.55;
        mixed / out_norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_self_oscillates_without_external_kick_and_stays_silent_below_threshold() {
        let mut f = AnalogLadder::new(48_000.0);
        for _ in 0..256 {
            assert_eq!(f.tick(0.0, 1000.0, 0.5), 0.0);
        }
        let mut peak = 0.0f32;
        for i in 0..24_000 {
            let y = f.tick(0.0, 880.0, 1.06);
            assert!(y.is_finite());
            if i > 16_000 {
                peak = peak.max(y.abs());
            }
        }
        assert!(peak > 0.10 && peak < 1.2, "self-oscillation peak={peak}");
    }

    #[test]
    fn ladder_tracks_self_oscillation_pitch_accurately() {
        let sr = 48_000.0;
        let target_hz = 440.0;
        let mut f = AnalogLadder::new(sr);
        let mut buf = [0.0f32; 24_000];
        for slot in &mut buf {
            *slot = f.tick(0.0, target_hz, 1.05);
        }
        let tail = &buf[12_000..];
        let mut crossings = 0usize;
        let mut first = None;
        let mut last = 0usize;
        for i in 1..tail.len() {
            if tail[i - 1] < 0.0 && tail[i] >= 0.0 {
                if first.is_none() {
                    first = Some(i);
                }
                last = i;
                crossings += 1;
            }
        }
        let measured = (crossings - 1) as f32 * sr / (last - first.unwrap()) as f32;
        assert!(
            (measured / target_hz - 1.0).abs() < 0.025,
            "measured={measured} Hz vs {target_hz} Hz"
        );
    }

    #[test]
    fn analog_ladder_recovers_from_non_finite_inputs() {
        let mut f = AnalogLadder::new(48_000.0);
        f.set_drive(f32::NAN);
        f.set_compensation(f32::NAN);
        f.set_saturation(f32::NAN, f32::NAN);
        assert!(f.tick(f32::NAN, f32::NAN, f32::NAN).is_finite());
        f.set_sample_rate(f32::INFINITY);
        assert!(f.tick(0.5, f32::INFINITY, 0.5).is_finite());
        f.set_sample_rate(48_000.0);
        for _ in 0..128 {
            assert!(f.tick(0.3, 1_000.0, 0.6).is_finite());
        }
    }
}
