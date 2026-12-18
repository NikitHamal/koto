# KOTO status log

Clean-room, Apache-2.0 real-time text-to-SFX / compositional procedural audio engine.
Every line (DSP, DSL, tokenizer, data generator, model) is original work from first principles.

## Environment notes
- Sandbox: 4 vCPU, ~3 GB RAM, no GPU. Rust stable + wasm32 + wasm-pack + maturin installed in-session.
- MoLab GPU box (shared with another agent training a TTS model): see "GPU sharing" below.

## Phase 1 - Rust DSP core: DONE
- `crates/dsp-core`: ChaCha8 PRNG (reference-vector tested), automation curves (linear/exponential/ease_in_out/s_curve),
  exciters (impulse, noise burst w/ white-pink-brown, stick-slip friction, Poisson/jittered granular, turbulence, osc w/ PolyBLEP + FM + unison, Minnaert bubbles),
  modal banks (metal/glass/wood/stone/membrane/bell/bar/plastic from bar/plate/membrane theory), digital waveguides (string/pipe),
  TPT state-variable filter, 3-D spatialiser (Cartesian or az/el/dist, Doppler via propagation delay, air absorption, ITD/ILD),
  8-line Householder FDN room, BS.1770-4 LUFS/LRA, 4x true-peak limiter, loop crossfade.
- All transcendentals via `libm` => bit-identical native / Python / WASM.
- Tests: 19 unit + 6 integration (stability over extreme params, determinism, Doppler, RTF).
- Measured RTF (5 voices, Doppler, FDN, mastering): ~0.012 (12 ms per audio-second) on 4 shared vCPUs.

## Phase 2 - PyO3 bindings, Scene Graph DSL, presets, audit: DONE
- `crates/dsp-py` built with maturin (abi3, zero PyTorch at runtime). `python/koto`: Pydantic v2 DSL (anchors, repeats w/ jitter,
  automation curves, spatial paths, notes), compiler (cycle detection, anchor point start/end), 22 physics-recipe presets, audit scorecard.
- 6 demo cues in `demo/` (wav + scene json + audit json); all pass the perceptual audit. 34 pytest tests pass.
