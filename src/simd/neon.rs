// SPDX-License-Identifier: AGPL-3.0-or-later
//! NEON: four voices a lane, fused multiply-adds.
use core::arch::aarch64::*;
use core::ops::{Add, Div, Mul, Sub};

pub const W: usize = 4;
pub const IMPL: &str = "neon";

#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct V(float32x4_t);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct M(uint32x4_t);

// SAFETY (every block here): NEON is part of the aarch64 baseline; pointers as each function says.

impl Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, b: V) -> V {
        V(unsafe { vaddq_f32(self.0, b.0) })
    }
}
impl Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, b: V) -> V {
        V(unsafe { vsubq_f32(self.0, b.0) })
    }
}
impl Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, b: V) -> V {
        V(unsafe { vmulq_f32(self.0, b.0) })
    }
}
impl Div for V {
    type Output = V;
    #[inline(always)]
    fn div(self, b: V) -> V {
        V(unsafe { vdivq_f32(self.0, b.0) })
    }
}

#[inline(always)]
pub fn splat(x: f32) -> V {
    V(unsafe { vdupq_n_f32(x) })
}
/// # Safety
/// `p` points at `W` floats aligned to 16 bytes.
#[inline(always)]
pub unsafe fn load(p: *const f32) -> V {
    V(unsafe { vld1q_f32(p) })
}
/// # Safety
/// `p` points at `W` floats aligned to 16 bytes.
#[inline(always)]
pub unsafe fn store(p: *mut f32, a: V) {
    unsafe { vst1q_f32(p, a.0) }
}
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    V(unsafe { vfmaq_f32(c.0, a.0, b.0) })
}
#[inline(always)]
pub fn vmin(a: V, b: V) -> V {
    V(unsafe { vminq_f32(a.0, b.0) })
}
#[inline(always)]
pub fn vmax(a: V, b: V) -> V {
    V(unsafe { vmaxq_f32(a.0, b.0) })
}
#[inline(always)]
pub fn lt(a: V, b: V) -> M {
    M(unsafe { vcltq_f32(a.0, b.0) })
}
#[inline(always)]
pub fn ge(a: V, b: V) -> M {
    M(unsafe { vcgeq_f32(a.0, b.0) })
}
/// No voice.
#[inline(always)]
pub fn none() -> M {
    M(unsafe { vdupq_n_u32(0) })
}
/// Whether it holds for every voice.
#[inline(always)]
pub fn all(m: M) -> bool {
    unsafe { vminvq_u32(m.0) != 0 }
}
/// `a` where `m`, else `b`.
#[inline(always)]
pub fn sel(m: M, a: V, b: V) -> V {
    V(unsafe { vbslq_f32(m.0, a.0, b.0) })
}
/// `a` where `m`, else 0.
#[inline(always)]
pub fn and0(m: M, a: V) -> V {
    V(unsafe { vreinterpretq_f32_u32(vandq_u32(m.0, vreinterpretq_u32_f32(a.0))) })
}
#[inline(always)]
pub fn vfloor(a: V) -> V {
    V(unsafe { vrndmq_f32(a.0) })
}
#[inline(always)]
pub fn vabs(a: V) -> V {
    V(unsafe { vabsq_f32(a.0) })
}
/// a * 2^n, n whole.
#[inline(always)]
pub fn ldexpi(a: V, n: V) -> V {
    V(unsafe {
        vreinterpretq_f32_s32(vaddq_s32(
            vreinterpretq_s32_f32(a.0),
            vshlq_n_s32::<23>(vcvtq_s32_f32(n.0)),
        ))
    })
}
#[inline(always)]
pub fn hsum(a: V) -> f32 {
    unsafe { vaddvq_f32(a.0) }
}
/// `t[i]` and `t[i + 1]` per voice; `i` holds non-negative whole numbers (one 8-byte load a voice).
///
/// # Safety
/// Every `i` and `i + 1` is inside the table at `t`.
#[inline(always)]
pub unsafe fn gather2(t: *const f32, i: V) -> (V, V) {
    unsafe {
        let n = vcvtq_s32_f32(i.0);
        let a = vld1_f32(t.offset(vgetq_lane_s32::<0>(n) as isize));
        let b = vld1_f32(t.offset(vgetq_lane_s32::<1>(n) as isize));
        let c = vld1_f32(t.offset(vgetq_lane_s32::<2>(n) as isize));
        let d = vld1_f32(t.offset(vgetq_lane_s32::<3>(n) as isize));
        let u = vuzpq_f32(vcombine_f32(a, b), vcombine_f32(c, d));
        (V(u.0), V(u.1))
    }
}
/// `gather2` from two tables a voice at once: `low[voice]`, and `stride` floats past it. The upper one's pair comes first.
///
/// # Safety
/// Every `i` and `i + 1` is inside both of the voice's tables.
#[inline(always)]
pub unsafe fn gather2_pair(low: &[*const f32; W], stride: usize, i: V) -> ((V, V), (V, V)) {
    unsafe {
        let n = vcvtq_s32_f32(i.0);
        let p = [
            low[0].offset(vgetq_lane_s32::<0>(n) as isize),
            low[1].offset(vgetq_lane_s32::<1>(n) as isize),
            low[2].offset(vgetq_lane_s32::<2>(n) as isize),
            low[3].offset(vgetq_lane_s32::<3>(n) as isize),
        ];
        let pairs = |at: usize| {
            let [a, b, c, d] = p.map(|p| vld1_f32(p.add(at)));
            let u = vuzpq_f32(vcombine_f32(a, b), vcombine_f32(c, d));
            (V(u.0), V(u.1))
        };
        (pairs(stride), pairs(0))
    }
}
/// `W` uniform values in [-1, 1) from `W` xorshift states (advanced in place).
#[inline(always)]
pub fn uniform_step(s: &mut [u32; W]) -> V {
    V(unsafe {
        let mut x = vld1q_u32(s.as_ptr());
        x = veorq_u32(x, vshlq_n_u32::<13>(x));
        x = veorq_u32(x, vshrq_n_u32::<17>(x));
        x = veorq_u32(x, vshlq_n_u32::<5>(x));
        vst1q_u32(s.as_mut_ptr(), x);
        vsubq_f32(
            vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<8>(x)), 2.0 / 16777216.0),
            vdupq_n_f32(1.0),
        )
    })
}
#[inline(always)]
pub fn vsqrt(a: V) -> V {
    V(unsafe { vsqrtq_f32(a.0) })
}
/// 1 / sqrt(a), an estimate refined twice.
#[inline(always)]
pub fn vrsqrt(a: V) -> V {
    V(unsafe {
        let y = vrsqrteq_f32(a.0);
        let y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(a.0, y), y));
        vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(a.0, y), y))
    })
}
/// x = m 2^e with m in [1, 2), for x > 0 (normal): (e, m).
#[inline(always)]
pub fn vsplit(x: V) -> (V, V) {
    unsafe {
        let b = vreinterpretq_s32_f32(x.0);
        let e = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32::<23>(b), vdupq_n_s32(127)));
        let m = vorrq_s32(vandq_s32(b, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f800000));
        (V(e), V(vreinterpretq_f32_s32(m)))
    }
}
