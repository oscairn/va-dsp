// SPDX-License-Identifier: AGPL-3.0-or-later
//! Small portable SIMD vector type: NEON (`aarch64`) or SSE2 (`x86_64`, 4 voices a lane),
//! or scalar (1 voice a lane). `W` is the lane width; the backend is chosen at compile time.
use core::f32::consts::{FRAC_PI_2, LN_2, LOG2_E, PI};

#[cfg(all(target_arch = "aarch64", not(feature = "scalar")))]
mod neon;
#[cfg(all(target_arch = "aarch64", not(feature = "scalar")))]
pub use neon::*;

#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
mod sse2;
#[cfg(all(target_arch = "x86_64", not(feature = "scalar")))]
pub use sse2::*;

#[cfg(any(feature = "scalar", not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
mod scalar;
#[cfg(any(feature = "scalar", not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub use scalar::*;

/// A lane's values in memory, aligned for `load` and `store`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Lanes(pub [f32; W]);

impl Lanes {
    /// A lane of `f(voice)`.
    #[inline(always)]
    pub fn from_fn(f: impl FnMut(usize) -> f32) -> V {
        let l = Lanes(core::array::from_fn(f));
        // SAFETY: `l` is an aligned lane
        unsafe { load(l.0.as_ptr()) }
    }

    #[inline(always)]
    pub fn of(x: V) -> Lanes {
        let mut l = Lanes([0.0; W]);
        // SAFETY: `l` is an aligned lane
        unsafe { store(l.0.as_mut_ptr(), x) };
        l
    }
}

/// The first voice's value.
#[inline(always)]
pub fn lane0(x: V) -> f32 {
    Lanes::of(x).0[0]
}

/// `x` clamped to `[-1, 1]`.
#[inline(always)]
pub fn unit(x: V) -> V {
    vmax(vmin(x, splat(1.0)), splat(-1.0))
}

/// `2 x^2` on `[0, 0.5]`, then `1 - 2 (1 - x)^2` on `[0.5, 1]`.
#[inline(always)]
pub fn smooth_step(x: V) -> V {
    let y = splat(1.0) - x;
    sel(
        lt(x, splat(0.5)),
        splat(2.0) * x * x,
        fma(splat(-2.0) * y, y, splat(1.0)),
    )
}

/// `2^x`, `x` clamped to `+-30` (degree-5 polynomial on the fraction: 1.6e-4 relative, 0.3 cent). Control rate.
#[inline(always)]
pub fn exp2v(x: V) -> V {
    let x = vmax(vmin(x, splat(30.0)), splat(-30.0));
    let n = vfloor(x);
    let f = x - n;
    let p = fma(f, splat(1.3333558e-3), splat(9.6181291e-3));
    let p = fma(p, f, splat(5.5504109e-2));
    let p = fma(p, f, splat(2.4022650e-1));
    let p = fma(p, f, splat(LN_2));
    let p = fma(p, f, splat(1.0));
    ldexpi(p, n)
}

#[inline(always)]
pub fn exp2s(x: f32) -> f32 {
    lane0(exp2v(splat(x)))
}

/// `log2(x)` for `x > 0` normal (degree-6 polynomial on the mantissa, 4e-6). Control rate.
#[inline(always)]
pub fn log2v(x: V) -> V {
    let (e, m) = vsplit(x);
    let t = m - splat(1.0);
    let p = fma(t, splat(-0.0260663), splat(0.12191414));
    let p = fma(p, t, splat(-0.27736505));
    let p = fma(p, t, splat(0.45689417));
    let p = fma(p, t, splat(-0.71789838));
    let p = fma(p, t, splat(1.44251703));
    fma(p, t, e)
}

/// `acos(x)`, `|x| <= 1` (Abramowitz-Stegun 4.4.45: 7e-5 rad). Control rate.
#[inline(always)]
pub fn acosv(x: V) -> V {
    let a = vabs(x);
    let p = fma(a, splat(-0.0187293), splat(0.0742610));
    let p = fma(p, a, splat(-0.2121144));
    let p = fma(p, a, splat(1.5707288));
    let p = p * vsqrt(vmax(splat(1.0) - a, splat(0.0)));
    sel(lt(x, splat(0.0)), splat(PI) - p, p)
}

/// `cos(x)` for `0 <= x <= pi`: `sin(pi/2 - x)` by its odd polynomial (9e-5 absolute). Control rate.
#[inline(always)]
pub fn cosv(x: V) -> V {
    let y = splat(FRAC_PI_2) - x;
    let y2 = y * y;
    y * fma(
        y2,
        fma(
            y2,
            fma(y2, splat(-1.9515296e-4), splat(8.3321608e-3)),
            splat(-0.16666654),
        ),
        splat(1.0),
    )
}

/// `asin(x)`, `0 <= x <= 1`: series under 0.5 (1e-4 relative), `pi/2 - acos` above.
#[inline(always)]
pub fn asinv(x: V) -> V {
    let x2 = x * x;
    let p = fma(x2, splat(35.0 / 1152.0), splat(15.0 / 336.0));
    let s = x * fma(x2, fma(x2, fma(x2, p, splat(3.0 / 40.0)), splat(1.0 / 6.0)), splat(1.0));
    let small = lt(x, splat(0.5));
    if all(small) {
        return s;
    }
    sel(small, s, splat(FRAC_PI_2) - acosv(x))
}

/// `-ln(1 - u)` for `0 <= u < 1`: series under 0.25 (1e-7 relative), `log2` above.
#[inline(always)]
pub fn nlog1m(u: V) -> V {
    let p = (1..=8)
        .rev()
        .fold(splat(1.0 / 9.0), |p, k| fma(p, u, splat(1.0 / k as f32)));
    let small = lt(u, splat(0.25));
    if all(small) {
        return u * p;
    }
    sel(small, u * p, log2v(splat(1.0) - u) * splat(-LN_2))
}

/// `1 - e^-x` for `x >= 0`: series under 0.25, `exp2` above.
#[inline(always)]
pub fn omexp(x: V) -> V {
    let one = splat(1.0);
    let p = (2..=7).rev().fold(one, |p, k| one - x * splat(1.0 / k as f32) * p);
    let small = lt(x, splat(0.25));
    if all(small) {
        return x * p;
    }
    sel(small, x * p, one - exp2v(x * splat(-LOG2_E)))
}

/// `sinh(x)` for small `x >= 0` (Taylor series).
#[inline(always)]
pub fn sinhv(x: V) -> V {
    let x2 = x * x;
    x * fma(
        x2,
        fma(x2, fma(x2, splat(1.0 / 5040.0), splat(1.0 / 120.0)), splat(1.0 / 6.0)),
        splat(1.0),
    )
}

/// `sin(x)` for `0 <= x <= pi/2`.
#[inline(always)]
pub fn sinv(x: V) -> V {
    cosv(splat(FRAC_PI_2) - x)
}

/// `asinh(x)` for `x >= 0`: series under 0.5, `log2` above.
#[inline(always)]
pub fn asinhv(x: V) -> V {
    let x2 = x * x;
    let s = x * fma(
        x2,
        fma(x2, fma(x2, splat(-5.0 / 112.0), splat(3.0 / 40.0)), splat(-1.0 / 6.0)),
        splat(1.0),
    );
    sel(lt(x, splat(0.5)), s, log2v(x + vsqrt(x2 + splat(1.0))) * splat(LN_2))
}

/// Denormals flushed to zero while this guard lives (`FPCR.FZ` on aarch64, `MXCSR.FTZ|DAZ` on x86_64).
pub struct Ftz(#[allow(dead_code)] u64);

impl Default for Ftz {
    fn default() -> Self {
        Self::new()
    }
}

impl Ftz {
    pub fn new() -> Ftz {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: sets FPCR's FZ bit; `drop` restores the register
        unsafe {
            let old: u64;
            core::arch::asm!("mrs {}, fpcr", out(reg) old, options(nomem, nostack));
            core::arch::asm!("msr fpcr, {}", in(reg) old | 1 << 24, options(nomem, nostack));
            Ftz(old)
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: sets MXCSR's FTZ and DAZ bits; `drop` restores the register
        unsafe {
            let mut old = 0u32;
            core::arch::asm!("stmxcsr [{}]", in(reg) &mut old, options(nostack));
            let new = old | 0x8040;
            core::arch::asm!("ldmxcsr [{}]", in(reg) &new, options(nostack));
            Ftz(old.into())
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Ftz(0)
    }
}

impl Drop for Ftz {
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: restores the register as `new` found it
        unsafe {
            core::arch::asm!("msr fpcr, {}", in(reg) self.0, options(nomem, nostack))
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: restores the register as `new` found it
        unsafe {
            let old = self.0 as u32;
            core::arch::asm!("ldmxcsr [{}]", in(reg) &old, options(nostack));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_of_gathers_is_two_gathers() {
        let table: [f32; 64] = core::array::from_fn(|i| i as f32);
        let low = core::array::from_fn(|voice| table[3 * voice..].as_ptr());
        let at = Lanes::from_fn(|voice| (7 * voice) as f32);
        // SAFETY: at most 3 * 3 + 7 * 3 + 20 + 1 = 51
        let ((a0, a1), (b0, b1)) = unsafe { gather2_pair(&low, 20, at) };
        for (got, first) in [(a0, 20), (a1, 21), (b0, 0), (b1, 1)] {
            assert_eq!(Lanes::of(got).0, core::array::from_fn(|v| (first + 10 * v) as f32));
        }
    }

    #[test]
    fn all_needs_every_voice() {
        for odd in 0..W {
            assert!(!all(lt(Lanes::from_fn(|v| (v == odd) as u8 as f32), splat(0.5))));
        }
        assert!(all(lt(splat(0.0), splat(0.5))) && !all(none()));
    }

    #[test]
    fn transcendental_accuracy() {
        for &x in &[-5.0f32, -1.25, 0.0, 0.5, 3.7] {
            let got = exp2s(x);
            let want = crate::math::F32::exp2_(x);
            assert!((got - want).abs() / want < 3e-4, "exp2s({x}): got {got}, want {want}");
        }
        for &x in &[0.01f32, 0.1, 0.5, 2.0] {
            let got = lane0(omexp(splat(x)));
            let want = 1.0 - crate::math::F32::exp_(-x);
            assert!((got - want).abs() < 3e-4, "omexp({x}): got {got}, want {want}");
        }
    }
}
