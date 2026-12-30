# RFC: Post-1.0 ACB-Style Nonlinear Circuit Solvers & 4-Voice NEON Contract

*Refs: `oscairn/va-dsp#3` — Status: Draft (Post-1.0 Roadmap)*

## 1. Goal & Architecture Split

`oscairn/va-dsp` will host reusable `#![no_std]` component-level nonlinear circuit-modeling DSP primitives so focused per-synth CLAP plugins can achieve Analog Circuit Behavior (ACB) fidelity while keeping `org.oscairn.va` lean and high-polyphony:

| Tier | Crate / Plugin | Target Role | Voice Budget (Cortex-A53) |
| --- | --- | --- | --- |
| Behavioral / ABM / AN-X | `org.oscairn.va` | High-polyphony workhorse driven by `.ova-model` packs | 16–32 voices @ 1x |
| Component-level ACB | `va-dsp` + dedicated per-synth CLAP plugins (e.g. `oscairn/matriarch` pattern) | Circuit-accurate filters, audio-rate XMOD, strict `oscairn.voice-budget` caps | 8–16 voices @ 2x, 4–8 voices @ 4x |

## 2. Shared Nonlinear Primitives

All primitives live in `va-dsp`, remain `#![no_std]` with zero audio-thread heap allocation, and compile cleanly for `aarch64-unknown-none` and `thumbv7em-none-eabihf`.

### 2.1 Oversampled Nonlinear ZDF / WDF Filter Topologies
- **IR3109 4-pole OTA ladder**: per-stage `tanh` OTA transconductance nonlinearity, feedback path soft-limiting, and cutoff-dependent passband compensation.
- **Transistor ladder** (extending `AnalogLadder`): differential-pair input saturation + per-stage thermal-voltage (`V_T`) transistor nonlinearity solved via fixed-iteration damped Newton-Raphson in zero-delay-feedback (ZDF) form.
- **Diode ladder**: coupled 4-stage ladder with asymmetric diode clipping and resonant bass drop modeled via trapezoidal TPT / WDF scattering junctions.
- **SSM2040 / CEM3320**: 4-pole active integrator cascades with configurable pole-mixing taps (LP/BP/HP) and per-integrator clipping.

### 2.2 Auxiliary Circuit Primitives
- **Oversampling**: zero-alloc polyphase half-band IIR (`2x` and `4x` cascaded stages) decimators/interpolators with flat passband (< 0.05 dB to 20 kHz) and > 80 dB stopband rejection.
- **Audio-rate modulation & analog imperfections**: audio-rate XMOD / filter FM evaluated inside the oversampled loop, VCA control-voltage bleed, and envelope-capacitor droop.

## 3. 4-Voice ARM NEON (`float32x4_t`) SIMD Contract

To hit real-time budgets on embedded ARM64 (i.MX 8M Cortex-A53, 48 kHz), nonlinear solvers pack 4 independent voices across the lanes of `va_dsp::simd::V` (`W = 4` on NEON/SSE2, `W = 1` with `--features scalar`):

1. **Structure-of-Arrays (SoA) state**: each filter stage state (`s0..s3`), cutoff coefficient `g`, resonance `k`, and drive `d` is stored as `V` (`[f32; 4]`), avoiding horizontal shuffles in the inner sample loop.
2. **Branchless fixed-iteration solvers**: nonlinear ZDF Newton steps run a fixed iteration count (2–3 iterations) using `va_dsp::simd` FMA and rational Padé `tanh` approximations—no data-dependent convergence loops or lane divergence.
3. **Flush-to-Zero (FTZ)**: callers enter an `Ftz` RAII guard per audio block so decaying integrator tails never trigger subnormal traps on Cortex-A53.
4. **Oversampling inner loop**: upsample → `2x` or `4x` SIMD solver ticks → polyphase half-band decimate, keeping all working registers hot in NEON `v0..v31`.

## 4. Data-Driven Model Tables Rule

`va-dsp` solvers **never** hardcode vendor-specific voicing tables or named synth presets. Every circuit parameter—component tolerances, thermal scaling, saturation curves, pole-mixing weights, feedback limits, and calibration knots—is passed in as plain numeric `Copy` model structs loaded by the host plugin from its model data.

## 5. Verification Gates

Before promoting any post-1.0 nonlinear solver out of experimental status:
- **Numerical safety**: DC, impulse, NaN/Inf input, and extreme-parameter stability tests at 44.1 / 48 / 96 kHz.
- **SIMD parity**: bit-compatible or `< 1e-5` parity between NEON (`W = 4`), SSE2 (`W = 4`), and `--features scalar` (`W = 1`).
- **`no_std` targets**: clean `cargo build --release --no-default-features --features libm` on `aarch64-unknown-none` and `thumbv7em-none-eabihf`.
- **Cortex-A53 benchmark**: measured voice count within budget at `2x` and `4x` oversampling before converter (`oscairn/converter`) targeting.
