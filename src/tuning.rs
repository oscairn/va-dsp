// SPDX-License-Identifier: AGPL-3.0-or-later
//! Pitch, frequency, decibel, pulse-width, and panning conversion helpers.
use crate::math::{F32, F64};
use core::f32::consts::FRAC_PI_2;

/// Converts MIDI note number (with fractional cents) to frequency in Hz (`A4 = 69 -> 440 Hz`).
#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * ((midi - 69.0) * (1.0 / 12.0)).exp2_()
}

/// Converts frequency in Hz to semitones relative to 1 Hz (`12 * log2(hz)`).
#[inline]
pub fn hz_to_semi(hz: f64) -> f64 {
    12.0 * hz.log2_()
}

/// Converts semitones relative to 1 Hz back to Hz (`2^(semi / 12)`).
#[inline]
pub fn semi_to_hz(semi: f32) -> f32 {
    (semi * (1.0 / 12.0)).exp2_()
}

/// Converts MIDI note number to normalized phase increment (`freq_hz / sample_rate`).
#[inline]
pub fn midi_to_inc(midi: f32, sample_rate: f32) -> f32 {
    midi_to_hz(midi) / sample_rate
}

/// Converts cents offset to a frequency ratio (`2^(cents / 1200)`).
#[inline]
pub fn cents_to_ratio(cents: f32) -> f32 {
    (cents * (1.0 / 1200.0)).exp2_()
}

/// Converts decibels to linear gain (`10^(db / 20)`).
#[inline]
pub fn db_to_gain(db: f32) -> f32 {
    crate::math::db(f64::from(db)) as f32
}

/// Converts linear gain (`> 0`) to decibels (`20 * log10(gain)`).
#[inline]
pub fn gain_to_db(gain: f32) -> f32 {
    (20.0 * f64::from(gain.max(1e-12)).log10_()) as f32
}

/// Constant-power stereo pan law for `pan` in `[-1, 1]` (`-1` = hard left, `0` = center, `+1` = hard right).
/// Returns `(left_gain, right_gain)` with `left^2 + right^2 == 1`.
#[inline]
pub fn equal_power_pan(pan: f32) -> (f32, f32) {
    let angle = (pan.clamp(-1.0, 1.0) * 0.5 + 0.5) * FRAC_PI_2;
    (angle.cos_(), angle.sin_())
}

/// Maps 8-bit raw pulse width (`0..=255`) to duty cycle in `[0.01, 0.99]`.
#[inline]
pub fn pulse_width(raw: f32) -> f32 {
    let w = if raw >= 255.0 { 0.99 } else { 0.01 + 0.98 * raw / 256.0 };
    w.clamp(0.01, 0.99)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_and_pan_conversions() {
        assert!((midi_to_hz(69.0) - 440.0).abs() < 1e-4);
        assert!((midi_to_hz(57.0) - 220.0).abs() < 1e-4);
        assert!((cents_to_ratio(1200.0) - 2.0).abs() < 1e-5);
        let (l, r) = equal_power_pan(0.0);
        assert!((l * l + r * r - 1.0).abs() < 1e-5);
        assert!((l - r).abs() < 1e-5);
        assert!((db_to_gain(-6.0206) - 0.5).abs() < 1e-4);
        assert!((gain_to_db(0.5) + 6.0206).abs() < 1e-3);
    }
}
