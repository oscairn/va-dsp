// SPDX-License-Identifier: AGPL-3.0-or-later
//! Low-frequency oscillators:
//! - [`lfo_eval_simd`]: 4-voice SIMD waveform + quadratic fade-in evaluator.
//! - [`Lfo`]: ergonomic scalar LFO with saw, square, triangle, sine, and sample-and-hold waveforms,
//!   plus delay and fade-in.
use crate::rng::Rng;
use crate::simd::{and0, fma, ge, lt, sel, splat, vabs, vfloor, vmax, vmin, V};
use core::f32::consts::FRAC_PI_2;

/// Maximum safe control-rate LFO speed (cycles per frame at 16-frame control steps: 1/16 cycle per step).
pub const LFO_MAX_RATE: f32 = 1.0 / 256.0;

/// LFO waveform shape.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LfoWave {
    /// Rising sawtooth (`0 -> 1`, wrapping to `-1 -> 0`).
    Saw = 0,
    /// Square (`+1` for phase `< 0.5`, `-1` for `>= 0.5`).
    Square = 1,
    /// Triangle (`0 -> +1 -> 0 -> -1 -> 0`).
    #[default]
    Triangle = 2,
    /// Sine (odd polynomial on the triangle, 2e-6 accuracy).
    Sine = 3,
    /// Sample-and-hold (new uniform random value in `[-1, 1)` on each cycle wrap).
    SampleAndHold = 4,
}

/// Evaluates an LFO waveform (`wave` 0..=4) and its quadratic fade-in envelope (`1 - (1 - u)^2`)
/// for a SIMD lane at phase `ph` in `[0, 1)`, held random value `random`, and note age `t` (frames).
///
/// Returns `(raw_wave, fade_level)` where `raw_wave` is in `[-1, 1]` and `fade_level` is in `[0, 1]`.
#[inline(always)]
pub fn lfo_eval_simd(wave: u8, ph: V, random: V, t: V, delay: f32, fade_rate: f32) -> (V, V) {
    let one = splat(1.0);
    let quarter = ph + splat(0.25);
    let tri = one - splat(4.0) * vabs(quarter - vfloor(quarter) - splat(0.5));
    let v = match wave {
        0 => ph + ph - and0(ge(ph, splat(0.5)), splat(2.0)),
        1 => sel(lt(ph, splat(0.5)), one, splat(-1.0)),
        2 => tri,
        3 => {
            // sin(pi/2 * tri): odd polynomial, 2e-6 accuracy
            let x2 = tri * tri;
            let p = fma(x2, fma(x2, splat(-4.6817e-3), splat(7.96926e-2)), splat(-0.645964));
            tri * fma(x2, p, splat(FRAC_PI_2))
        }
        _ => random,
    };
    let r = one - vmin(vmax((t - splat(delay)) * splat(fade_rate), splat(0.0)), one);
    (v, one - r * r)
}

/// Ergonomic scalar LFO with 5 waveforms, delay, fade-in, and key-reset.
#[derive(Clone, Copy, Debug)]
pub struct Lfo {
    sr: f32,
    phase: f32,
    wave: LfoWave,
    rng: Rng,
    held: f32,
    age_frames: f32,
    delay_frames: f32,
    fade_rate: f32,
}

impl Lfo {
    pub fn new(sample_rate: f32, seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let held = rng.next_f32();
        let sr = if sample_rate.is_finite() {
            sample_rate.max(1.0)
        } else {
            48_000.0
        };
        Self {
            sr,
            phase: 0.0,
            wave: LfoWave::Triangle,
            rng,
            held,
            age_frames: 0.0,
            delay_frames: 0.0,
            fade_rate: 1e30,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = if sample_rate.is_finite() {
            sample_rate.max(1.0)
        } else {
            48_000.0
        };
    }

    pub fn set_wave(&mut self, wave: LfoWave) {
        self.wave = wave;
    }

    /// Sets delay and fade-in times in seconds.
    pub fn set_delay_fade(&mut self, delay_s: f32, fade_s: f32) {
        let delay_s = if delay_s.is_finite() { delay_s.max(0.0) } else { 0.0 };
        let fade_s = if fade_s.is_finite() { fade_s.max(0.0) } else { 0.0 };
        self.delay_frames = delay_s * self.sr;
        self.fade_rate = if fade_s > 1e-6 { 1.0 / (fade_s * self.sr) } else { 1e30 };
    }

    /// Resets phase and delay/fade-in timer (for key-on reset).
    pub fn reset(&mut self, phase0: f32) {
        let p = phase0 - crate::simd::lane0(vfloor(splat(phase0)));
        self.phase = if (0.0..1.0).contains(&p) { p } else { 0.0 };
        self.age_frames = 0.0;
        self.held = self.rng.next_f32();
    }

    /// Advances by `frames` samples (1 for audio-rate, `N` for control-rate) at `rate_hz`
    /// and returns the LFO output in `[-1, 1]` scaled by its delay/fade-in envelope.
    #[inline]
    pub fn advance(&mut self, rate_hz: f32, frames: usize) -> f32 {
        let n = frames as f32;
        self.age_frames += n;
        let inc = if rate_hz.is_finite() {
            (rate_hz / self.sr).max(0.0) * n
        } else {
            0.0
        };
        self.phase += inc;
        if !self.phase.is_finite() {
            self.phase = 0.0;
        } else if self.phase >= 1.0 {
            let p = self.phase - crate::simd::lane0(vfloor(splat(self.phase)));
            self.phase = if (0.0..1.0).contains(&p) { p } else { 0.0 };
            if self.wave == LfoWave::SampleAndHold {
                self.held = self.rng.next_f32();
            }
        }
        let ph = self.phase;
        let q = ph + 0.25;
        let tri = 1.0 - 4.0 * (q - crate::simd::lane0(vfloor(splat(q))) - 0.5).abs();
        let v = match self.wave {
            LfoWave::Saw => {
                if ph < 0.5 {
                    2.0 * ph
                } else {
                    2.0 * ph - 2.0
                }
            }
            LfoWave::Square => {
                if ph < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            LfoWave::Triangle => tri,
            LfoWave::Sine => {
                let x2 = tri * tri;
                let p = x2 * (x2 * -4.6817e-3 + 7.96926e-2) - 0.645964;
                tri * (x2 * p + FRAC_PI_2)
            }
            LfoWave::SampleAndHold => self.held,
        };
        let r = 1.0 - ((self.age_frames - self.delay_frames) * self.fade_rate).clamp(0.0, 1.0);
        v * (1.0 - r * r)
    }

    /// Convenience for single-sample advance.
    #[inline]
    pub fn tick(&mut self, rate_hz: f32) -> f32 {
        self.advance(rate_hz, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfo_all_waves_bounded() {
        for wave in [
            LfoWave::Saw,
            LfoWave::Square,
            LfoWave::Triangle,
            LfoWave::Sine,
            LfoWave::SampleAndHold,
        ] {
            let mut lfo = Lfo::new(48_000.0, 42);
            lfo.set_wave(wave);
            for _ in 0..1000 {
                let y = lfo.advance(5.0, 16);
                assert!((-1.001..=1.001).contains(&y), "{wave:?}: {y}");
            }
        }
        // Zero/NaN sample rates and non-finite resets/rates must never poison phase.
        let mut lfo = Lfo::new(0.0, 1);
        lfo.reset(f32::NAN);
        assert!(lfo.advance(f32::NAN, 16).is_finite());
        assert!(lfo.advance(f32::INFINITY, 16).is_finite());
        lfo.set_sample_rate(48_000.0);
        assert!(lfo.advance(5.0, 16).is_finite());
    }
}
