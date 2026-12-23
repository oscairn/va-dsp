// SPDX-License-Identifier: AGPL-3.0-or-later
//! Scalar: one voice a lane, for targets without a vector back end (and `--features scalar`).
use crate::math::F32;
use core::ops::{Add, Div, Mul, Sub};

pub const W: usize = 1;
pub const IMPL: &str = "scalar";

#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct V(f32);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct M(bool);

impl Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, b: V) -> V {
        V(self.0 + b.0)
    }
}
impl Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, b: V) -> V {
        V(self.0 - b.0)
    }
}
impl Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, b: V) -> V {
        V(self.0 * b.0)
    }
}
impl Div for V {
    type Output = V;
    #[inline(always)]
    fn div(self, b: V) -> V {
        V(self.0 / b.0)
    }
}

#[inline(always)]
pub fn splat(x: f32) -> V {
    V(x)
}
/// # Safety
/// `p` points at a float.
#[inline(always)]
pub unsafe fn load(p: *const f32) -> V {
    V(unsafe { *p })
}
/// # Safety
/// `p` points at a float.
#[inline(always)]
pub unsafe fn store(p: *mut f32, a: V) {
    unsafe { *p = a.0 }
}
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    V(a.0 * b.0 + c.0)
}
#[inline(always)]
pub fn vmin(a: V, b: V) -> V {
    V(if a.0 < b.0 { a.0 } else { b.0 })
}
#[inline(always)]
pub fn vmax(a: V, b: V) -> V {
    V(if a.0 > b.0 { a.0 } else { b.0 })
}
#[inline(always)]
pub fn lt(a: V, b: V) -> M {
    M(a.0 < b.0)
}
#[inline(always)]
pub fn ge(a: V, b: V) -> M {
    M(a.0 >= b.0)
}
/// No voice.
#[inline(always)]
pub fn none() -> M {
    M(false)
}
/// Whether it holds for every voice.
#[inline(always)]
pub fn all(m: M) -> bool {
    m.0
}
/// `a` where `m`, else `b`.
#[inline(always)]
pub fn sel(m: M, a: V, b: V) -> V {
    if m.0 {
        a
    } else {
        b
    }
}
/// `a` where `m`, else 0.
#[inline(always)]
pub fn and0(m: M, a: V) -> V {
    V(if m.0 { a.0 } else { 0.0 })
}
#[inline(always)]
pub fn vfloor(a: V) -> V {
    let t = a.0 as i32 as f32;
    V(if t > a.0 { t - 1.0 } else { t })
}
#[inline(always)]
pub fn vabs(a: V) -> V {
    V(a.0.abs())
}
/// a * 2^n, n whole.
#[inline(always)]
pub fn ldexpi(a: V, n: V) -> V {
    V(f32::from_bits(
        a.0.to_bits().wrapping_add((n.0 as i32).wrapping_mul(1 << 23) as u32),
    ))
}
#[inline(always)]
pub fn hsum(a: V) -> f32 {
    a.0
}
/// `t[i]` and `t[i + 1]`; `i` holds a non-negative whole number.
///
/// # Safety
/// `i` and `i + 1` are inside the table at `t`.
#[inline(always)]
pub unsafe fn gather2(t: *const f32, i: V) -> (V, V) {
    unsafe {
        let p = t.offset(i.0 as isize);
        (V(*p), V(*p.add(1)))
    }
}
/// `gather2` from two tables a voice at once: `low[voice]`, and `stride` floats past it. The upper one's pair comes first.
///
/// # Safety
/// Every `i` and `i + 1` is inside both of the voice's tables.
#[inline(always)]
pub unsafe fn gather2_pair(low: &[*const f32; W], stride: usize, i: V) -> ((V, V), (V, V)) {
    unsafe { (gather2(low[0].add(stride), i), gather2(low[0], i)) }
}
/// A uniform value in [-1, 1) from a xorshift state (advanced in place).
#[inline(always)]
pub fn uniform_step(s: &mut [u32; W]) -> V {
    V(crate::rng::unit_rand(&mut s[0]))
}
#[inline(always)]
pub fn vsqrt(a: V) -> V {
    V(a.0.sqrt_())
}
/// 1 / sqrt(a)
#[inline(always)]
pub fn vrsqrt(a: V) -> V {
    V(1.0 / a.0.sqrt_())
}
/// x = m 2^e with m in [1, 2), for x > 0 (normal): (e, m).
#[inline(always)]
pub fn vsplit(x: V) -> (V, V) {
    let b = x.0.to_bits();
    let e = ((b as i32) >> 23) - 127;
    (V(e as f32), V(f32::from_bits((b & 0x7fffff) | 0x3f800000)))
}
