// SPDX-License-Identifier: AGPL-3.0-or-later
//! Reusable `no_std` analog synthesizer DSP primitives: portable SIMD (NEON, SSE2, scalar),
//! band-limited wavetable oscillators, multi-mode SVF & 24 dB transistor ladder filters,
//! exponential ADSR envelopes, LFOs, polynomial waveshaper, asymmetric saturators, and tuning helpers.
//!
//! No plugin API, OS calls, threads, files, or heap allocation.
#![no_std]
#[cfg(feature = "std")]
extern crate std;

pub mod env;
pub mod filter;
pub mod lfo;
pub mod math;
pub mod osc;
pub mod rng;
pub mod saturator;
pub mod shaper;
pub mod simd;
pub mod tuning;

/// The active vector backend name (`"neon"`, `"sse2"`, or `"scalar"`) and lane width (`4` or `1`).
pub use simd::{Ftz, IMPL, W};
