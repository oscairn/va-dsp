// SPDX-License-Identifier: AGPL-3.0-or-later
//! SSE2: four voices a lane; a multiply-add is two roundings.
use core::arch::x86_64::*;
use core::ops::{Add, Div, Mul, Sub};

pub const W: usize = 4;
pub const IMPL: &str = "sse2";

#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct V(__m128);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct M(__m128);

// SAFETY (every block here): SSE2 is part of the x86_64 baseline; pointers as each function says.

impl Add for V {
    type Output = V;
    #[inline(always)]
    fn add(self, b: V) -> V {
        V(unsafe { _mm_add_ps(self.0, b.0) })
    }
}
impl Sub for V {
    type Output = V;
    #[inline(always)]
    fn sub(self, b: V) -> V {
        V(unsafe { _mm_sub_ps(self.0, b.0) })
    }
}
impl Mul for V {
    type Output = V;
    #[inline(always)]
    fn mul(self, b: V) -> V {
        V(unsafe { _mm_mul_ps(self.0, b.0) })
    }
}
impl Div for V {
    type Output = V;
    #[inline(always)]
    fn div(self, b: V) -> V {
        V(unsafe { _mm_div_ps(self.0, b.0) })
    }
}

#[inline(always)]
pub fn splat(x: f32) -> V {
    V(unsafe { _mm_set1_ps(x) })
}
/// # Safety
/// `p` points at `W` floats aligned to 16 bytes.
#[inline(always)]
pub unsafe fn load(p: *const f32) -> V {
    V(unsafe { _mm_load_ps(p) })
}
/// # Safety
/// `p` points at `W` floats aligned to 16 bytes.
#[inline(always)]
pub unsafe fn store(p: *mut f32, a: V) {
    unsafe { _mm_store_ps(p, a.0) }
}
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    V(unsafe { _mm_add_ps(_mm_mul_ps(a.0, b.0), c.0) })
}
#[inline(always)]
pub fn vmin(a: V, b: V) -> V {
    V(unsafe { _mm_min_ps(a.0, b.0) })
}
#[inline(always)]
pub fn vmax(a: V, b: V) -> V {
    V(unsafe { _mm_max_ps(a.0, b.0) })
}
#[inline(always)]
pub fn lt(a: V, b: V) -> M {
    M(unsafe { _mm_cmplt_ps(a.0, b.0) })
}
#[inline(always)]
pub fn ge(a: V, b: V) -> M {
    M(unsafe { _mm_cmpge_ps(a.0, b.0) })
}
/// No voice.
#[inline(always)]
pub fn none() -> M {
    M(unsafe { _mm_setzero_ps() })
}
/// Whether it holds for every voice.
#[inline(always)]
pub fn all(m: M) -> bool {
    unsafe { _mm_movemask_ps(m.0) == 0xf }
}
/// `a` where `m`, else `b`.
#[inline(always)]
pub fn sel(m: M, a: V, b: V) -> V {
    V(unsafe { _mm_or_ps(_mm_and_ps(m.0, a.0), _mm_andnot_ps(m.0, b.0)) })
}
/// `a` where `m`, else 0.
#[inline(always)]
pub fn and0(m: M, a: V) -> V {
    V(unsafe { _mm_and_ps(m.0, a.0) })
}
#[inline(always)]
pub fn vabs(a: V) -> V {
    V(unsafe { _mm_andnot_ps(_mm_set1_ps(-0.0), a.0) })
}
#[inline(always)]
pub fn vfloor(a: V) -> V {
    V(unsafe {
        let t = _mm_cvtepi32_ps(_mm_cvttps_epi32(a.0));
        _mm_sub_ps(t, _mm_and_ps(_mm_cmpgt_ps(t, a.0), _mm_set1_ps(1.0)))
    })
}
/// a * 2^n, n whole.
#[inline(always)]
pub fn ldexpi(a: V, n: V) -> V {
    V(unsafe {
        _mm_castsi128_ps(_mm_add_epi32(
            _mm_castps_si128(a.0),
            _mm_slli_epi32::<23>(_mm_cvttps_epi32(n.0)),
        ))
    })
}
#[inline(always)]
pub fn hsum(a: V) -> f32 {
    unsafe {
        let s = _mm_add_ps(a.0, _mm_movehl_ps(a.0, a.0));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    }
}
/// `t[i]` and `t[i + 1]` per voice; `i` holds non-negative whole numbers (one 8-byte load a voice).
///
/// # Safety
/// Every `i` and `i + 1` is inside the table at `t`.
#[inline(always)]
pub unsafe fn gather2(t: *const f32, i: V) -> (V, V) {
    unsafe {
        let n = _mm_cvttps_epi32(i.0);
        let pair = |k: i32| _mm_castsi128_ps(_mm_loadl_epi64(t.offset(k as isize).cast()));
        let ab = _mm_movelh_ps(
            pair(_mm_cvtsi128_si32(n)),
            pair(_mm_cvtsi128_si32(_mm_shuffle_epi32::<1>(n))),
        );
        let cd = _mm_movelh_ps(
            pair(_mm_cvtsi128_si32(_mm_shuffle_epi32::<2>(n))),
            pair(_mm_cvtsi128_si32(_mm_shuffle_epi32::<3>(n))),
        );
        (
            V(_mm_shuffle_ps::<0b10_00_10_00>(ab, cd)),
            V(_mm_shuffle_ps::<0b11_01_11_01>(ab, cd)),
        )
    }
}
/// `gather2` from two tables a voice at once: `low[voice]`, and `stride` floats past it. The upper one's pair comes first.
///
/// # Safety
/// Every `i` and `i + 1` is inside both of the voice's tables.
#[inline(always)]
pub unsafe fn gather2_pair(low: &[*const f32; W], stride: usize, i: V) -> ((V, V), (V, V)) {
    unsafe {
        let n = _mm_cvttps_epi32(i.0);
        let p = [
            low[0].offset(_mm_cvtsi128_si32(n) as isize),
            low[1].offset(_mm_cvtsi128_si32(_mm_shuffle_epi32::<1>(n)) as isize),
            low[2].offset(_mm_cvtsi128_si32(_mm_shuffle_epi32::<2>(n)) as isize),
            low[3].offset(_mm_cvtsi128_si32(_mm_shuffle_epi32::<3>(n)) as isize),
        ];
        let pairs = |at: usize| {
            let [a, b, c, d] = p.map(|p| _mm_castsi128_ps(_mm_loadl_epi64(p.add(at).cast())));
            let (ab, cd) = (_mm_movelh_ps(a, b), _mm_movelh_ps(c, d));
            (
                V(_mm_shuffle_ps::<0b10_00_10_00>(ab, cd)),
                V(_mm_shuffle_ps::<0b11_01_11_01>(ab, cd)),
            )
        };
        (pairs(stride), pairs(0))
    }
}
/// `W` uniform values in [-1, 1) from `W` xorshift states (advanced in place).
#[inline(always)]
pub fn uniform_step(s: &mut [u32; W]) -> V {
    V(unsafe {
        let mut x = _mm_loadu_si128(s.as_ptr().cast());
        x = _mm_xor_si128(x, _mm_slli_epi32::<13>(x));
        x = _mm_xor_si128(x, _mm_srli_epi32::<17>(x));
        x = _mm_xor_si128(x, _mm_slli_epi32::<5>(x));
        _mm_storeu_si128(s.as_mut_ptr().cast(), x);
        _mm_sub_ps(
            _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32::<8>(x)), _mm_set1_ps(2.0 / 16777216.0)),
            _mm_set1_ps(1.0),
        )
    })
}
#[inline(always)]
pub fn vsqrt(a: V) -> V {
    V(unsafe { _mm_sqrt_ps(a.0) })
}
/// 1 / sqrt(a), an estimate refined once.
#[inline(always)]
pub fn vrsqrt(a: V) -> V {
    V(unsafe {
        let y = _mm_rsqrt_ps(a.0);
        _mm_mul_ps(
            _mm_mul_ps(_mm_set1_ps(0.5), y),
            _mm_sub_ps(_mm_set1_ps(3.0), _mm_mul_ps(_mm_mul_ps(a.0, y), y)),
        )
    })
}
/// x = m 2^e with m in [1, 2), for x > 0 (normal): (e, m).
#[inline(always)]
pub fn vsplit(x: V) -> (V, V) {
    unsafe {
        let b = _mm_castps_si128(x.0);
        let e = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32::<23>(b), _mm_set1_epi32(127)));
        let m = _mm_or_si128(_mm_and_si128(b, _mm_set1_epi32(0x7fffff)), _mm_set1_epi32(0x3f800000));
        (V(e), V(_mm_castsi128_ps(m)))
    }
}
