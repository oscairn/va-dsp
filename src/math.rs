// SPDX-License-Identifier: AGPL-3.0-or-later
//! Main-thread transcendental math functions from `std` or, without it, from `libm`,
//! plus basic scalar DSP math helpers. The trailing underscore keeps trait methods
//! separate from `std`'s inherent methods.
#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("va-dsp needs the `std` or the `libm` feature");

macro_rules! math {
    ($trait:ident, $t:ty, $($name:ident($($a:ident),*) = $std:ident, $libm:path;)*) => {
        pub trait $trait: Sized { $(fn $name(self $(, $a: Self)*) -> Self;)* }
        impl $trait for $t { $(
            #[inline]
            fn $name(self $(, $a: Self)*) -> Self {
                #[cfg(feature = "std")]
                { <$t>::$std(self $(, $a)*) }
                #[cfg(not(feature = "std"))]
                { $libm(self $(, $a)*) }
            }
        )* }
    };
}

math!(F64, f64,
    sin_() = sin, libm::sin;
    cos_() = cos, libm::cos;
    tan_() = tan, libm::tan;
    tanh_() = tanh, libm::tanh;
    exp_() = exp, libm::exp;
    exp2_() = exp2, libm::exp2;
    ln_() = ln, libm::log;
    log2_() = log2, libm::log2;
    log10_() = log10, libm::log10;
    pow_(y) = powf, libm::pow;
    sqrt_() = sqrt, libm::sqrt;
    round_() = round, libm::round;
);

math!(F32, f32,
    sqrt_() = sqrt, libm::sqrtf;
    exp2_() = exp2, libm::exp2f;
    exp_() = exp, libm::expf;
    sin_() = sin, libm::sinf;
    cos_() = cos, libm::cosf;
    tan_() = tan, libm::tanf;
    tanh_() = tanh, libm::tanhf;
);

/// Linear gain from decibels: `10^(db / 20)`.
#[inline]
pub fn db(x: f64) -> f64 {
    10f64.pow_(x / 20.0)
}

/// Linear gain from decibels (`f32` input, `f64` output).
#[inline]
pub fn gain_db(level_db: f32) -> f64 {
    10f64.pow_(f64::from(level_db / 20.0))
}

/// One-pole low-pass coefficient `1 - exp(-2 * pi * hz / sr)`.
#[inline]
pub fn one_pole(hz: f64, sr: f64) -> f32 {
    (1.0 - (-core::f64::consts::TAU * hz / sr).exp_()) as f32
}

/// Piecewise-linear interpolation between knots `(xs, ys)`, clamped at the ends.
#[inline]
pub fn interpolate(xs: &[f32], ys: &[f32], x: f32) -> f32 {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 || !x.is_finite() || x <= xs[0] {
        return ys[0];
    }
    match xs[..n].iter().position(|&k| x <= k) {
        Some(0) => ys[0],
        Some(i) => {
            let dx = xs[i] - xs[i - 1];
            if dx.abs() <= f32::EPSILON {
                ys[i - 1]
            } else {
                ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / dx
            }
        }
        None => ys[n - 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_and_interpolate_basics() {
        assert!((db(0.0) - 1.0).abs() < 1e-12);
        assert!((db(-6.020599913279624) - 0.5).abs() < 1e-9);
        let xs = [0.0, 10.0, 20.0];
        let ys = [0.0, 1.0, 3.0];
        assert_eq!(interpolate(&xs, &ys, -5.0), 0.0);
        assert_eq!(interpolate(&xs, &ys, 5.0), 0.5);
        assert_eq!(interpolate(&xs, &ys, 15.0), 2.0);
        assert_eq!(interpolate(&xs, &ys, 99.0), 3.0);
    }

    #[test]
    fn interpolate_handles_degenerate_slices_and_duplicate_knots() {
        assert_eq!(interpolate(&[], &[], 1.0), 0.0);
        assert_eq!(interpolate(&[0.0, 1.0], &[], 0.5), 0.0);
        assert_eq!(interpolate(&[0.0, 1.0, 2.0], &[10.0, 20.0], 1.5), 20.0);
        let y = interpolate(&[0.0, 5.0, 5.0, 10.0], &[0.0, 1.0, 2.0, 4.0], 5.0);
        assert!(y.is_finite(), "duplicate knot produced non-finite {y}");
    }
}
