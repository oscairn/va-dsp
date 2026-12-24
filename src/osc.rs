// SPDX-License-Identifier: AGPL-3.0-or-later
//! Band-limited quarter-octave mipmapped wavetables, SIMD table lookup, scalar `Oscillator`
//! (saw, saw2, square, pulse with PWM, triangle, sine, hard sync, phase FM, ring mod), and `NoiseGen`.
use crate::math::{db, F64};
use crate::rng::Rng;
use crate::simd::{and0, fma, gather2_pair, ge, lt, splat, vfloor, V, W};
use core::cell::UnsafeCell;
use core::f64::consts::PI;
use core::sync::atomic::{AtomicU8, Ordering};

/// Samples per table level (plus one guard sample).
pub const TAB_N: usize = 2048;
/// Quarter-octave mipmap levels per waveform.
pub const LEVELS: usize = 41;
/// Reference Nyquist-bandlimit frequency (Hz) for level selection: `u = 4 * log2(TAB_F / f0)`.
pub const TAB_F: f64 = 18_530.0;
/// Largest `|sample|` of any band-limited table.
pub const TAB_PEAK: f32 = 1.281;
/// Peak amplitude of the sine table (`2 / pi * 1.832`): unit reference for ring modulation and shaper scaling.
pub const SINE_PEAK: f32 = 1.16628;

// Gentle analog high-frequency harmonic roll-off (dB at 0.5 .. 17.5 kHz, extended linearly above).
const ROLL_DB: [f32; 18] = [
    0.01, -0.03, -0.07, -0.14, -0.23, -0.33, -0.44, -0.56, -0.69, -0.83, -0.97, -1.09, -1.21, -1.32, -1.44, -1.54,
    -1.63, -1.69,
];

fn rolloff_db(f: f64) -> f64 {
    let x = f / 1000.0 - 0.5;
    if x <= 0.0 {
        return 0.0;
    }
    let i = (x as usize).min(16);
    let from = if x >= 17.0 { 17 } else { i };
    f64::from(ROLL_DB[from]) + f64::from(ROLL_DB[i + 1] - ROLL_DB[i]) * (x - from as f64)
}

type Level = [f32; TAB_N + 1];

/// Table set indices in [`WaveTables`].
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveSet {
    Saw = 0,
    Square = 1,
    Triangle = 2,
    Saw2 = 3,
}

/// Process-wide band-limited wavetables: 4 mipmapped sets (saw, square, triangle, saw2) + 1-level sine.
/// `_pad` guarantees one readable float past `sine[TAB_N]` for branchless `gather2_pair` at phase 1.0.
#[repr(C)]
pub struct WaveTables {
    sets: [[Level; LEVELS]; 4],
    sine: Level,
    _pad: f32,
}

impl WaveTables {
    /// Builds all band-limited mipmap levels in place (main thread, tens of milliseconds).
    pub fn build(&mut self) {
        const MASK: usize = TAB_N - 1;
        let sn: [f64; TAB_N] = core::array::from_fn(|k| (2.0 * PI * k as f64 / TAB_N as f64).sin_());
        let [saw, square, triangle, saw2] = &mut self.sets;
        for n in 0..LEVELS {
            let octaves = (n as f64 / 4.0).exp2_();
            let top = ((octaves + 1e-9) as usize).min(TAB_N / 2 - 1);
            let f0 = TAB_F / octaves;
            let r0 = rolloff_db(f0);
            let mut c = [0f64; TAB_N / 2];
            let mut g = [0f64; TAB_N / 2];
            for h in 1..=top {
                c[h] = -2.0 / (PI * h as f64) * db(rolloff_db(h as f64 * f0));
            }
            for h in (1..=top).step_by(2) {
                let sign = if (h >> 1) & 1 != 0 { -1.0 } else { 1.0 };
                let h2 = h as f64 * h as f64;
                g[h] = c[1] * 1.496 * sign / h2 * db(rolloff_db(h as f64 * f0) - r0);
            }
            let (t, tri, s2) = (&mut saw[n], &mut triangle[n], &mut saw2[n]);
            for k in 0..TAB_N {
                let mut y = 0.0;
                for (h, &c) in c.iter().enumerate().take(top + 1).skip(1) {
                    y += c * sn[(h * k) & MASK];
                }
                t[k] = y as f32;
                y = 0.0;
                for h in (1..=top).step_by(2) {
                    y += g[h] * sn[(h * k) & MASK];
                }
                tri[k] = y as f32;
                s2[k] = (1.148 * f64::from(t[k]) + (1.493 - 1.148) * c[1] * sn[k]) as f32;
            }
            for w in [&mut *t, tri, s2] {
                w[TAB_N] = w[0];
            }
            for (k, y) in square[n].iter_mut().enumerate() {
                *y = t[k] - t[(k + TAB_N / 2) & MASK];
            }
        }
        for (k, y) in self.sine.iter_mut().enumerate() {
            *y = (-2.0 / PI * 1.832 * sn[k & MASK]) as f32;
        }
        self._pad = 0.0;
    }

    /// Returns `(base_ptr, level_stride)` for raw waveform index `0..=4` (0=saw, 1=saw2, 2=pulse/square, 3=tri, 4=sine).
    #[inline]
    pub fn table_ptr(&self, wave: i32, square: bool) -> (*const f32, f32) {
        let set = match wave {
            1 => WaveSet::Saw2,
            2 if square => WaveSet::Square,
            3 => WaveSet::Triangle,
            4 => return (self.sine.as_ptr(), 0.0),
            _ => WaveSet::Saw,
        };
        (self.sets[set as usize].as_flattened().as_ptr(), (TAB_N + 1) as f32)
    }

    /// Every table's samples in order (`saw`, `square`, `triangle`, `saw2`, `sine`), excluding `_pad`.
    pub fn as_slice(&self) -> &[f32] {
        let len = (4 * LEVELS + 1) * (TAB_N + 1);
        // SAFETY: `WaveTables` is `repr(C)` floats only and starts with `sets` followed by `sine`.
        unsafe { core::slice::from_raw_parts((self as *const Self).cast(), len) }
    }
}

struct SharedWaves(UnsafeCell<WaveTables>);
// SAFETY: written once by the single thread moving STATE EMPTY -> BUILDING, read-only once READY.
unsafe impl Sync for SharedWaves {}
// SAFETY: plain floats; all zeros is valid.
static WAVES: SharedWaves = SharedWaves(UnsafeCell::new(unsafe { core::mem::zeroed() }));
const EMPTY: u8 = 0;
const BUILDING: u8 = 1;
const READY: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(EMPTY);

/// Builds the process-wide band-limited wavetables unless already built; returns `true` if this call built them.
pub fn build_wave_tables() -> bool {
    if STATE.load(Ordering::Acquire) == READY {
        return false;
    }
    if STATE
        .compare_exchange(EMPTY, BUILDING, Ordering::Acquire, Ordering::Acquire)
        .is_err()
    {
        while STATE.load(Ordering::Acquire) != READY {
            core::hint::spin_loop();
        }
        return false;
    }
    // SAFETY: exclusive writer before READY.
    let w = unsafe { &mut *WAVES.0.get() };
    w.build();
    STATE.store(READY, Ordering::Release);
    true
}

/// Returns a reference to the process-wide band-limited wavetables (building them lazily if needed).
#[inline]
pub fn wave_tables() -> &'static WaveTables {
    if STATE.load(Ordering::Acquire) != READY {
        build_wave_tables();
    }
    // SAFETY: READY means immutable for the rest of the process.
    unsafe { &*WAVES.0.get() }
}

/// Convenience wrapper for [`WaveTables::table_ptr`] on the global tables.
#[inline]
pub fn wave_table(wave: i32, square: bool) -> (*const f32, f32) {
    wave_tables().table_ptr(wave, square)
}

/// Every band-limited table's samples in order (`saw`, `square`, `triangle`, `saw2`, `sine`).
#[inline]
pub fn band_tables() -> &'static [f32] {
    wave_tables().as_slice()
}

/// Two adjacent mipmap levels per SIMD lane: pointer to the lower level and float stride to the upper level.
#[derive(Clone, Copy)]
pub struct Levels {
    pub low: [*const f32; W],
    pub stride: usize,
}

/// Linearly interpolates a SIMD lane across samples and between adjacent mipmap levels (`w` weights the upper level).
///
/// # Safety
/// Every pointer in `t.low` must point into a [`WaveTables`] level with `0 <= x <= TAB_N`.
#[inline(always)]
pub unsafe fn tab_read(t: &Levels, x: V, w: V) -> V {
    let fl = vfloor(x);
    let fr = x - fl;
    // SAFETY: caller guarantees valid table pointers and `0 <= x <= TAB_N`.
    let ((a0, a1), (b0, b1)) = unsafe { gather2_pair(&t.low, t.stride, fl) };
    let ya = fma(fr, a1 - a0, a0);
    let yb = fma(fr, b1 - b0, b0);
    fma(w, ya - yb, yb)
}

/// Wraps a SIMD phase in `[0, 2)` back to `[0, 1)`.
#[inline(always)]
pub fn wrap(p: V) -> V {
    p - and0(ge(p, splat(1.0)), splat(1.0))
}

/// Wraps a SIMD phase in `[-1, 1)` back to `[0, 1)`.
#[inline(always)]
pub fn wrap_neg(p: V) -> V {
    p + and0(lt(p, splat(0.0)), splat(1.0))
}

/// Wraps a scalar phase to `[0, 1]`; a phase with no usable fraction (NaN, infinite, huge) becomes 0.
#[inline(always)]
fn wrap_scalar(p: f32) -> f32 {
    let p = p - crate::simd::lane0(vfloor(splat(p)));
    if (0.0..=1.0).contains(&p) {
        p
    } else {
        0.0
    }
}

/// Ergonomic waveform selector for [`Oscillator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OscWave {
    #[default]
    Saw,
    Saw2,
    Square,
    Pulse,
    Triangle,
    Sine,
}

/// Ergonomic scalar band-limited oscillator with PWM, hard sync, phase FM, and ring modulation.
/// Ideal for voice-per-struct and semi-modular synths (e.g. Moog Matriarch's 4 analog VCOs).
#[derive(Clone, Copy, Debug)]
pub struct Oscillator {
    phase: f32,
    slave_phase: f32,
    sr: f32,
    tab_u: f32,
    wave: OscWave,
}

// Unlike `clamp`, `max` then `min` turns a NaN into the lower bound.
#[allow(clippy::manual_clamp)]
impl Oscillator {
    /// Creates a new band-limited oscillator for `sample_rate` Hz (ensuring the global wavetables are built).
    pub fn new(sample_rate: f32) -> Self {
        build_wave_tables();
        let tab_u = (4.0 * (TAB_F / f64::from(sample_rate)).log2_()) as f32;
        Self {
            phase: 0.0,
            slave_phase: 0.0,
            sr: sample_rate,
            tab_u,
            wave: OscWave::Saw,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sr = sample_rate;
        self.tab_u = (4.0 * (TAB_F / f64::from(sample_rate)).log2_()) as f32;
    }

    pub fn set_wave(&mut self, wave: OscWave) {
        self.wave = wave;
    }

    pub fn wave(&self) -> OscWave {
        self.wave
    }

    pub fn reset(&mut self, phase: f32) {
        self.phase = wrap_scalar(phase);
        self.slave_phase = 0.0;
    }

    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Reads one interpolated scalar sample from `base` + `stride` at `phase` in `[0, 1)` and mipmap weight `w`.
    #[inline(always)]
    fn sample_table(base: *const f32, stride: usize, level: usize, w: f32, phase: f32) -> f32 {
        let x = phase * (TAB_N as f32);
        let idx = (x as usize).min(TAB_N - 1);
        let frac = x - idx as f32;
        let off_lo = level * stride + idx;
        let off_hi = off_lo + stride;
        // SAFETY: `base` points to `WaveTables` with `LEVELS` levels of `TAB_N + 1` samples (or stride == 0 for sine).
        unsafe {
            let b0 = *base.add(off_lo);
            let b1 = *base.add(off_lo + 1);
            let a0 = *base.add(off_hi);
            let a1 = *base.add(off_hi + 1);
            let yb = b0 + frac * (b1 - b0);
            let ya = a0 + frac * (a1 - a0);
            yb + w * (ya - yb)
        }
    }

    #[inline(always)]
    fn level_and_weight(&self, inc: f32) -> (usize, f32) {
        let lg = crate::simd::lane0(crate::simd::log2v(splat(inc.max(1e-7))));
        let u = (self.tab_u - 4.0 * lg).max(0.0).min((LEVELS - 1) as f32);
        let m = (u as usize).min(LEVELS - 2);
        let w = (u - m as f32).clamp(0.0, 1.0);
        (m, w)
    }

    #[inline(always)]
    fn table_for_wave(&self) -> (*const f32, usize, bool) {
        let (raw, square, pulsed) = match self.wave {
            OscWave::Saw => (0, false, false),
            OscWave::Saw2 => (1, false, false),
            OscWave::Square => (2, true, false),
            OscWave::Pulse => (2, false, true),
            OscWave::Triangle => (3, false, false),
            OscWave::Sine => (4, false, false),
        };
        let (ptr, stride) = wave_table(raw, square);
        (ptr, stride as usize, pulsed)
    }

    /// Advances one sample at `freq_hz`, pulse width `pw` (in `[0.01, 0.99]`, used for `OscWave::Pulse`),
    /// and optional phase modulation `pm_cycles` (in cycles).
    #[inline]
    pub fn tick(&mut self, freq_hz: f32, pw: f32, pm_cycles: f32) -> f32 {
        let inc = (freq_hz / self.sr).max(0.0).min(0.45);
        self.phase += inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let p = wrap_scalar(self.phase + pm_cycles);
        let (base, stride, pulsed) = self.table_for_wave();
        let (m, w) = if stride == 0 {
            (0, 0.0)
        } else {
            self.level_and_weight(inc)
        };
        let mut y = Self::sample_table(base, stride, m, w, p);
        if pulsed {
            let mut q = p - pw.max(0.01).min(0.99);
            if q < 0.0 {
                q += 1.0;
            }
            y -= Self::sample_table(base, stride, m, w, q);
        }
        y
    }

    /// Advances one sample with hard sync: `master_freq_hz` sets the reset rate, `sync_ratio >= 1.0`
    /// sets the slave pitch ratio, and `pw` sets pulse width for `OscWave::Pulse`.
    #[inline]
    pub fn tick_sync(&mut self, master_freq_hz: f32, sync_ratio: f32, pw: f32) -> f32 {
        let inc = (master_freq_hz / self.sr).max(0.0).min(0.45);
        let ratio = sync_ratio.max(1.0).min(0.45 / inc.max(1e-7));
        self.phase += inc;
        let wrapped = self.phase >= 1.0;
        if wrapped {
            self.phase -= 1.0;
            self.slave_phase = self.phase * ratio;
        } else {
            self.slave_phase += inc * ratio;
        }
        self.slave_phase = wrap_scalar(self.slave_phase);

        // Anti-click smoothstep window around the master wrap.
        let edge = (4.0 * self.phase.min(1.0 - self.phase)).min(1.0);
        let window = if edge < 0.5 {
            2.0 * edge * edge
        } else {
            let u = 1.0 - edge;
            1.0 - 2.0 * u * u
        };

        let (base, stride, pulsed) = self.table_for_wave();
        let (m, w) = if stride == 0 {
            (0, 0.0)
        } else {
            self.level_and_weight(inc * ratio)
        };
        let mut y = Self::sample_table(base, stride, m, w, self.slave_phase);
        if pulsed {
            let mut q = self.slave_phase - pw.max(0.01).min(0.99);
            if q < 0.0 {
                q += 1.0;
            }
            y -= Self::sample_table(base, stride, m, w, q);
        }
        y * window
    }
}

/// White noise generator with a first-order tilt/shelf tone filter.
#[derive(Clone, Copy, Debug)]
pub struct NoiseGen {
    rng: Rng,
    lp: f32,
}

impl NoiseGen {
    pub const fn new(seed: u32) -> Self {
        Self {
            rng: Rng::new(seed),
            lp: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.lp = 0.0;
    }

    /// Raw uniform white noise in `[-1, 1)`.
    #[inline(always)]
    pub fn tick_white(&mut self) -> f32 {
        self.rng.next_f32()
    }

    /// White noise shaped by a 1-pole shelf: `high * x + (low - high) * lp(x)` with corner coefficient `k`.
    #[inline(always)]
    pub fn tick_shelf(&mut self, k: f32, low_gain: f32, high_gain: f32) -> f32 {
        let x = self.rng.next_f32();
        self.lp += k * (x - self.lp);
        high_gain * x + (low_gain - high_gain) * self.lp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_tables_build_and_stay_bounded() {
        build_wave_tables();
        let peak = band_tables().iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak > 0.9 && peak <= TAB_PEAK, "unexpected table peak: {peak}");
    }

    #[test]
    fn scalar_oscillator_waves_are_finite_and_bounded() {
        let waves = [
            OscWave::Saw,
            OscWave::Saw2,
            OscWave::Square,
            OscWave::Pulse,
            OscWave::Triangle,
            OscWave::Sine,
        ];
        for wave in waves {
            let mut osc = Oscillator::new(48_000.0);
            osc.set_wave(wave);
            let mut max_abs = 0.0f32;
            for _ in 0..480 {
                let y = osc.tick(440.0, 0.25, 0.0);
                assert!(y.is_finite());
                max_abs = max_abs.max(y.abs());
            }
            assert!(max_abs > 0.5 && max_abs < 3.0, "{wave:?} peak={max_abs}");
        }
    }

    #[test]
    fn hard_sync_is_bounded() {
        let mut osc = Oscillator::new(48_000.0);
        osc.set_wave(OscWave::Saw);
        for _ in 0..480 {
            let y = osc.tick_sync(110.0, 2.75, 0.5);
            assert!(y.is_finite() && y.abs() < 2.0);
        }
    }

    #[test]
    fn oscillator_recovers_from_non_finite_input() {
        const BAD: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for wave in [OscWave::Saw, OscWave::Pulse, OscWave::Sine] {
            for bad in BAD {
                let mut osc = Oscillator::new(48_000.0);
                osc.set_wave(wave);
                let bounded = |y: f32| assert!(y.abs() < 3.0, "{wave:?} bad={bad}: {y}");
                bounded(osc.tick(bad, 0.5, 0.0));
                bounded(osc.tick(440.0, bad, 0.0));
                bounded(osc.tick(440.0, 0.5, bad));
                bounded(osc.tick_sync(bad, 2.0, 0.5));
                bounded(osc.tick_sync(110.0, bad, 0.5));
                bounded(osc.tick_sync(110.0, 2.0, bad));
                osc.reset(bad);
                assert!((0.0..=1.0).contains(&osc.phase()));
                // Still oscillates afterwards.
                let peak = (0..480).fold(0.0f32, |m, _| m.max(osc.tick(440.0, 0.25, 0.0).abs()));
                assert!(peak > 0.5 && peak < 3.0, "{wave:?} bad={bad} peak={peak}");
            }
            for sr in [f32::NAN, -1.0, 0.0] {
                let mut osc = Oscillator::new(sr);
                osc.set_wave(wave);
                assert!(osc.tick(440.0, 0.5, 0.0).abs() < 3.0);
                assert!(osc.tick_sync(440.0, 2.0, 0.5).abs() < 3.0);
            }
        }
    }
}
