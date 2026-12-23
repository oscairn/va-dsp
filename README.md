# Oscairn VA DSP (`va-dsp`)

Reusable `no_std` analog synthesizer DSP primitives shared across [Oscairn](https://github.com/oscairn/oscairn) virtual-analog instruments (`oscairn/va`, `oscairn/matriarch`, and embedded targets).

License: GNU Affero General Public License v3.0 or later (`LICENSE`).

## Design

- **`#![no_std]`**, zero heap allocation, zero locks, zero panics on the audio path.
- **Portable 4-wide SIMD** (`va_dsp::simd`): NEON (`aarch64`), SSE2 (`x86_64`), and scalar fallback (`--features scalar` or other architectures), plus a flush-to-zero RAII guard (`Ftz`).
- **Dual-layer API**: low-level SIMD primitives for high-density polyphonic voice kernels (`oscairn/va`) alongside ergonomic scalar structs (`Oscillator`, `NoiseGen`, `SvfFilter`, `LadderFilter`, `Adsr`, `Lfo`, `FilterSaturator`, `AmpSaturator`) for semi-modular and voice-per-struct instruments (`oscairn/matriarch`).

## Modules

| Module | Contents |
| --- | --- |
| `simd` | `V`, `M`, `W`, `IMPL`, `Lanes`, NEON/SSE2/scalar ops, control-rate transcendentals (`exp2v`, `log2v`, `cosv`, `sinv`, `acosv`, `asinv`, `sinhv`, `asinhv`, `nlog1m`, `omexp`), `smooth_step`, `unit`, `Ftz` |
| `math` | `F64` / `F32` `no_std` math traits (`std` or `libm`), `db`, `gain_db`, `interpolate`, `one_pole` |
| `rng` | `xorshift`, `unit_rand`, `Rng` |
| `osc` | Band-limited quarter-octave mipmapped wavetables (`TAB_N`, `LEVELS`, `WaveTables`, `build_wave_tables`, `wave_table`, `band_tables`, `Levels`, `tab_read`), scalar `Oscillator` (saw, saw2, square, pulse/PWM, triangle, sine, hard sync, phase FM, ring mod), `NoiseGen` (white + 1-pole tilt shelf) |
| `filter` | Multi-mode SVF + 1-pole primitives (`Part`, `FilterKind`, `KINDS`, `match_poles`, `hold_band`, `resonant_peak`, `SvfFilter`, `OnePole`) and 24 dB/oct ZDF transistor `LadderFilter` (LP24/LP18/LP12/LP6/HP24/BP12, drive, self-oscillation) |
| `env` | High-precision `step_coef`, `env_step_simd`, and analog-style exponential `Adsr` |
| `lfo` | `LFO_MAX_RATE`, `LfoWave` (saw, square, triangle, sine, S&H), `lfo_eval_simd`, and scalar `Lfo` with delay & fade-in |
| `shaper` | 5th-order polynomial + quadratic soft-clipper waveshaper (`SHAPER_COEF`, `shape_simd`, `shape_scalar`) |
| `saturator` | Asymmetric filter saturator (`FilterSaturator`, `saturate_filter_sample`) and amp saturator (`AmpSaturator`, `saturate_amp_sample`) with DC blocking, plus fast `tanh_approx` / `soft_clip` |
| `tuning` | `midi_to_hz`, `hz_to_semi`, `semi_to_hz`, `semi_to_inc`, `cents_to_ratio`, `db_to_gain`, `gain_to_db`, `equal_power_pan`, `pulse_width` |

## Features

- `std` *(default)*: uses the Rust standard library for main-thread transcendentals.
- `libm`: `no_std` fallback using `libm` (`--no-default-features --features libm`).
- `scalar`: forces 1-voice-per-lane scalar SIMD even on `aarch64` / `x86_64`.

## Build and test

```sh
cargo test
cargo test --features scalar
cargo test --no-default-features --features libm
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
