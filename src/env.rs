// SPDX-License-Identifier: AGPL-3.0-or-later
//! Analog-style exponential envelopes:
//! - [`step_coef`]: high-precision `2^x` for `x <= 0` (avoids polynomial drift on long envelope segments).
//! - [`env_step_simd`]: 4-voice SIMD envelope kernel (attack toward 1.5 stopping at 1, exponential decay & release).
//! - [`Adsr`]: ergonomic scalar exponential ADSR for voice-per-struct / semi-modular synths.
use crate::simd::{and0, exp2s, fma, ge, lt, sel, splat, vmax, V};

/// High-precision `2^x` for `x <= 0`.
///
/// Uses a degree-7 `f64` Taylor series near `x = 0` so long envelope times (tens of seconds)
/// never suffer from single-precision polynomial drift, falling back to `exp2s` for `x < -0.5`.
#[inline(always)]
pub fn step_coef(x: f32) -> f32 {
    if x < -0.5 {
        return exp2s(x);
    }
    let y = f64::from(x) * core::f64::consts::LN_2;
    (1.0 + y
        * (1.0 + y / 2.0 * (1.0 + y / 3.0 * (1.0 + y / 4.0 * (1.0 + y / 5.0 * (1.0 + y / 6.0 * (1.0 + y / 7.0)))))))
        as f32
}

/// Advances a SIMD lane of exponential envelopes by one control step.
///
/// - Stage `< 0.5`: Attack — charges toward `1.5`, clamping to `1.0` and advancing stage by `+1` on hit.
/// - Stage `< 1.5`: Decay — decays exponentially toward `sustain`.
/// - Stage `>= 1.5`: Release — decays toward `-release_end` (using `krl` when `low_flag > 0.5`, else `kr`), clamped at `0.0`.
///
/// Returns `(new_level, new_stage)`.
#[inline(always)]
pub fn env_step_simd(lvl: V, stage: V, release_end: V, low_flag: V, [ka, kd, kr, krl]: [V; 4], sustain: f32) -> (V, V) {
    let atk = lt(stage, splat(0.5));
    let dec = lt(stage, splat(1.5));
    let low = lt(splat(0.5), low_flag);
    let t = sel(atk, splat(1.5), sel(dec, splat(sustain), splat(0.0) - release_end));
    let k = sel(atk, ka, sel(dec, kd, sel(low, krl, kr)));
    let lvl = fma(lvl - t, k, t);
    let one = splat(1.0);
    let hit = and0(atk, and0(ge(lvl, one), one));
    (vmax(lvl - hit * (lvl - one), splat(0.0)), stage + hit)
}

/// Stage of [`Adsr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EnvStage {
    #[default]
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// Ergonomic analog-style exponential ADSR envelope generator.
///
/// Attack charges toward `1.5` (classic RC analog curve reaching `1.0` in `attack_s` seconds);
/// decay and release approach their targets exponentially with a slight overshoot so release
/// reaches exact `0.0` cleanly. A sustain level changed while it is held glides over about 25 ms.
#[derive(Clone, Copy, Debug)]
pub struct Adsr {
    sr: f32,
    stage: EnvStage,
    level: f32,
    attack_k: f32,
    decay_k: f32,
    release_k: f32,
    sustain_k: f32,
    sustain: f32,
}

impl Adsr {
    pub fn new(sample_rate: f32) -> Self {
        let mut env = Self {
            sr: sample_rate,
            stage: EnvStage::Idle,
            level: 0.0,
            attack_k: 0.0,
            decay_k: 0.0,
            release_k: 0.0,
            sustain_k: 0.0,
            sustain: 1.0,
        };
        env.set_params(0.005, 0.2, 0.7, 0.3);
        env
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = sample_rate;
    }

    /// Sets attack, decay, release times (in seconds) and sustain level (`0.0..=1.0`).
    pub fn set_params(&mut self, attack_s: f32, decay_s: f32, sustain: f32, release_s: f32) {
        // Attack target is 1.5: reaching 1.0 takes ln(3) time constants (~1.0986).
        // Decay/release reach ~99.5% in 5.3 time constants.
        // A held sustain level follows its knob with a 5 ms time constant.
        const SUSTAIN_TAU: f32 = 0.005;
        const LN2_INV: f32 = core::f32::consts::LOG2_E;
        let inv_sr = 1.0 / self.sr.max(1.0);
        let a_tau = (attack_s.max(0.0002)) / 1.098_612_3;
        let d_tau = (decay_s.max(0.0002)) / 5.3;
        let r_tau = (release_s.max(0.0002)) / 5.3;
        self.attack_k = step_coef(-inv_sr * LN2_INV / a_tau);
        self.decay_k = step_coef(-inv_sr * LN2_INV / d_tau);
        self.release_k = step_coef(-inv_sr * LN2_INV / r_tau);
        self.sustain_k = step_coef(-inv_sr * LN2_INV / SUSTAIN_TAU);
        #[allow(clippy::manual_clamp)]
        {
            self.sustain = sustain.max(0.0).min(1.0);
        }
    }

    /// Triggers note-on (analog retrigger from current level, preventing clicks).
    pub fn gate_on(&mut self) {
        self.stage = EnvStage::Attack;
    }

    /// Triggers note-on from zero.
    pub fn retrigger_zero(&mut self) {
        self.level = 0.0;
        self.stage = EnvStage::Attack;
    }

    /// Triggers note-off.
    pub fn gate_off(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    pub fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    pub fn stage(&self) -> EnvStage {
        self.stage
    }

    pub fn level(&self) -> f32 {
        self.level
    }

    pub fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    /// Advances one sample and returns the envelope level in `[0, 1]`.
    #[inline]
    pub fn tick(&mut self) -> f32 {
        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                self.level = 1.5 + (self.level - 1.5) * self.attack_k;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
                self.level
            }
            EnvStage::Decay | EnvStage::Sustain => {
                let target = self.sustain;
                let k = if self.stage == EnvStage::Decay {
                    self.decay_k
                } else {
                    self.sustain_k
                };
                self.level = target + (self.level - target) * k;
                if (self.level - target).abs() < 1e-5 {
                    self.level = target;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Release => {
                const END: f32 = -0.002;
                self.level = END + (self.level - END) * self.release_k;
                if self.level <= 0.0 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
                self.level
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_coef_accuracy() {
        for &x in &[-10.0f32, -1.0, -0.5, -0.1, -1e-4, -1e-7, 0.0] {
            let got = step_coef(x);
            let want = crate::math::F32::exp2_(x);
            assert!((got - want).abs() < 3e-4, "step_coef({x}): got {got}, want {want}");
        }
    }

    #[test]
    fn adsr_full_cycle() {
        let mut env = Adsr::new(48_000.0);
        env.set_params(0.01, 0.05, 0.5, 0.02);
        env.gate_on();
        let mut reached_peak = false;
        for _ in 0..4800 {
            let y = env.tick();
            assert!((0.0..=1.0).contains(&y));
            if (y - 1.0).abs() < 1e-6 {
                reached_peak = true;
            }
        }
        assert!(reached_peak);
        assert!((env.level() - 0.5).abs() < 0.02);
        env.gate_off();
        for _ in 0..4800 {
            env.tick();
        }
        assert_eq!(env.stage(), EnvStage::Idle);
        assert_eq!(env.level(), 0.0);
        env.set_params(f32::NAN, f32::NAN, f32::NAN, f32::NAN);
        env.gate_on();
        for _ in 0..256 {
            let y = env.tick();
            assert!(y.is_finite() && (0.0..=1.0).contains(&y), "y={y}");
        }
    }

    #[test]
    fn sustain_changes_glide_without_a_click() {
        for sr in [44_100.0f32, 48_000.0, 192_000.0] {
            let mut env = Adsr::new(sr);
            env.set_params(0.001, 0.01, 0.2, 0.05);
            env.gate_on();
            for _ in 0..(sr * 0.1) as usize {
                env.tick();
            }
            assert_eq!(env.stage(), EnvStage::Sustain);
            assert_eq!(env.level(), 0.2);
            for target in [0.9f32, 0.0, 1.0] {
                env.set_params(0.001, 0.01, target, 0.05);
                let mut prev = env.level();
                for _ in 0..(sr * 0.1) as usize {
                    let y = env.tick();
                    assert!((y - prev).abs() < 0.006, "sr={sr} target={target}: {prev} -> {y}");
                    assert!((y - target).abs() <= (prev - target).abs(), "moves away from {target}");
                    prev = y;
                }
                assert_eq!(env.stage(), EnvStage::Sustain);
                assert!(
                    (prev - target).abs() < 1e-4,
                    "sr={sr}: settled at {prev}, want {target}"
                );
            }
        }
    }
}
