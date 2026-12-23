// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fast audio-thread xorshift32 PRNG (no locks, no allocation).

/// Advances a 32-bit xorshift state (never 0 from a non-zero state).
#[inline(always)]
pub fn xorshift(r: &mut u32) -> u32 {
    *r ^= *r << 13;
    *r ^= *r >> 17;
    *r ^= *r << 5;
    *r
}

/// Uniform sample in `[-1, 1)` from a xorshift32 state.
#[inline(always)]
pub fn unit_rand(r: &mut u32) -> f32 {
    (xorshift(r) >> 8) as f32 * (2.0 / 16_777_216.0) - 1.0
}

/// Stateful xorshift32 PRNG for voice noise, S&H LFOs, and analog drift.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u32,
}

impl Default for Rng {
    fn default() -> Self {
        Self::new(0x9e37_79b9)
    }
}

impl Rng {
    /// Creates a new generator with a non-zero seed (0 is replaced with the golden-ratio constant).
    #[inline]
    pub const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9e37_79b9 } else { seed },
        }
    }

    /// Next raw `u32`.
    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        xorshift(&mut self.state)
    }

    /// Next uniform `f32` in `[-1, 1)`.
    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        unit_rand(&mut self.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_rand_stays_in_range() {
        let mut rng = Rng::new(0);
        for _ in 0..10_000 {
            let x = rng.next_f32();
            assert!((-1.0..1.0).contains(&x), "out of range: {x}");
        }
    }
}
