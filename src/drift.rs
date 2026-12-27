// SPDX-License-Identifier: AGPL-3.0-or-later
//! Deterministic analog thermal pitch drift generator (`#![no_std]`, zero allocations).
//!
//! Produces slow, organic, uncorrelated per-oscillator pitch wander (~±1 cent) by combining
//! two incommensurate ultra-slow thermal cycles with a 1-pole filtered deterministic random walk.
//! Zero trig calls per sample (parabolic sine approximation), 100% deterministic from `new`/`reset`.

use crate::math::one_pole;
use crate::rng::xorshift;

/// Incommensurate primary/secondary thermal drift rates (Hz) per channel.
const RATES_A: [f32; 4] = [0.071, 0.097, 0.113, 0.139];
const RATES_B: [f32; 4] = [0.193, 0.229, 0.269, 0.311];
/// Deterministic initial phases so voices bloom immediately without starting in lockstep.
const INIT_PHASE_A: [f32; 4] = [0.11, 0.37, 0.64, 0.83];
const INIT_PHASE_B: [f32; 4] = [0.52, 0.19, 0.77, 0.41];
/// Distinct deterministic PRNG seeds per oscillator.
const INIT_SEEDS: [u32; 4] = [0x5448_4501, 0x5448_4502, 0x5448_4503, 0x5448_4504];

/// Fast smooth parabolic sine approximation for phase `p` in `[0, 1)` (peak `±1.0`, `C^1`).
#[inline(always)]
fn fast_sine(p: f32) -> f32 {
    let x = p * 2.0 - 1.0;
    let y = 4.0 * x * (1.0 - x.abs());
    y * (0.225 * y.abs() + 0.775)
}

/// 4-channel deterministic analog thermal drift generator.
#[derive(Clone, Copy, Debug)]
pub struct AnalogDrift {
    phase_a: [f32; 4],
    phase_b: [f32; 4],
    rng: [u32; 4],
    walk: [f32; 4],
    inv_sr: f32,
    walk_k: f32,
}

impl AnalogDrift {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            phase_a: INIT_PHASE_A,
            phase_b: INIT_PHASE_B,
            rng: INIT_SEEDS,
            walk: [0.0; 4],
            inv_sr: 1.0 / sr,
            walk_k: one_pole(0.35, f64::from(sr)),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8_000.0);
        self.inv_sr = 1.0 / sr;
        self.walk_k = one_pole(0.35, f64::from(sr));
    }

    pub fn reset(&mut self) {
        self.phase_a = INIT_PHASE_A;
        self.phase_b = INIT_PHASE_B;
        self.rng = INIT_SEEDS;
        self.walk = [0.0; 4];
    }

    /// Advances all 4 thermal drift channels by one sample and returns normalized drift in `~[-1, 1]`.
    #[inline]
    pub fn tick(&mut self) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let mut pa = self.phase_a[i] + RATES_A[i] * self.inv_sr;
            if pa >= 1.0 {
                pa -= 1.0;
            }
            self.phase_a[i] = pa;

            let mut pb = self.phase_b[i] + RATES_B[i] * self.inv_sr;
            if pb >= 1.0 {
                pb -= 1.0;
            }
            self.phase_b[i] = pb;

            let r = (xorshift(&mut self.rng[i]) as i32) as f32 * (1.0 / i32::MAX as f32);
            self.walk[i] += self.walk_k * (r - self.walk[i]);

            out[i] = (0.55 * fast_sine(pa) + 0.30 * fast_sine(pb) + 0.45 * self.walk[i]).clamp(-1.15, 1.15);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_is_deterministic_bounded_and_uncorrelated() {
        let mut a = AnalogDrift::new(48_000.0);
        let mut b = AnalogDrift::new(48_000.0);
        let mut mins = [10.0f32; 4];
        let mut maxs = [-10.0f32; 4];
        for _ in 0..720_000 {
            let da = a.tick();
            let db = b.tick();
            assert_eq!(da, db);
            for i in 0..4 {
                assert!(da[i].abs() <= 1.16);
                mins[i] = mins[i].min(da[i]);
                maxs[i] = maxs[i].max(da[i]);
            }
        }
        for i in 0..4 {
            assert!(
                maxs[i] - mins[i] > 0.6,
                "channel {i} should wander organically: {}..{}",
                mins[i],
                maxs[i]
            );
        }
        assert_ne!(mins[0], mins[1]);
    }
}
