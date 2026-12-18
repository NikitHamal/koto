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

## Phase 3 - curriculum + 19.6M constrained planner: DONE (training run recorded below)
- Exact FSM grammar over quantised program tokens (`planner/lang.py`), codec, tokenizer, RoPE/SwiGLU transformer (19.64M), KV-cache constrained decoder.
- Generator: 600k train / 2k val examples (seeds 1 / 999). Dataset v1 (150k) backed up privately: ModelScope `nikithamal/koto-planner-data`.
- 100-step CPU smoke: loss 6.59 -> 1.57, constrained decode validity 1.0. Full run on shared MoLab GPU (RTX PRO 6000, capped at 12 GB, ~3.4 GB used) alongside the TTS agent.

## Phase 4 - MCP, WASM, studio: DONE
- `koto-mcp` (stdio JSON-RPC, 6 tools) verified end-to-end by `tests/test_agents_and_wasm.py`.
- `crates/dsp-wasm` -> `web/pkg` (289 KB); bit-exact vs native for all six demos (FNV hash of f32 bits).
- `web/` studio: AudioWorklet runtime, waveform + spectrogram, scorecard cells, `koto studio` server for plan/compile.
