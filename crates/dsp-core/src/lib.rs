//! koto-dsp-core: deterministic, real-time compositional acoustic-physics engine.
//!
//! A scene is a flat list of *voices*. Each voice chains a physical exciter, an
//! optional resonant body (modal bank / digital waveguide), a state-variable
//! filter, automation curves and a 3-D spatialiser; voices share an FDN room and a
//! BS.1770 mastering stage. Output is 48 kHz stereo `f32`, bit-exact for a given
//! `(scene, seed)` on every target (all transcendentals go through `libm`).
#![forbid(unsafe_code)]
pub mod bubble;
pub mod curve;
pub mod engine;
pub mod exciter;
pub mod fdn;
pub mod filter;
pub mod master;
pub mod modal;
pub mod rng;
pub mod spatial;
pub mod util;
pub mod waveguide;

pub use engine::{render_json, render_scene, KotoError, Rendered, SceneSpec, SAMPLE_RATE};
pub use master::{analyze, Analysis};

/// FNV-1a hash of the raw f32 bits; used to assert cross-target determinism.
pub fn audio_hash(left: &[f32], right: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for s in left.iter().chain(right.iter()) {
        for b in s.to_bits().to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x0100_0000_01b3); }
    }
    h
}
