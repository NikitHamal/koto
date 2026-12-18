# koto

A clean-room, Apache-2.0, real-time **text-to-SFX and compositional procedural-audio engine** for AI-generated motion video, games and
agent workflows. Nothing is sampled or looked up: every sound is synthesised from physics (excitation -> resonant body -> space) by a
deterministic Rust core, controlled by a typed Scene Graph that a small, grammar-constrained neural planner (or an AI agent) writes.

| Pillar | What ships |
|---|---|
| Compositional acoustic physics | exciters (impulse, noise bursts, stick-slip friction, Poisson granular, turbulence, band-limited oscillators, Minnaert bubbles), modal resonators (metal, glass, wood, stone, membrane, bell, bar, plastic), digital waveguides (string, pipe), automation curves, 3-D spatialiser with Doppler + air absorption + ITD/ILD, 8-line FDN room, BS.1770-4 mastering |
| Rust core + bindings | `crates/dsp-core` (deterministic, `#![forbid(unsafe_code)]`), `crates/dsp-py` (PyO3/maturin, no PyTorch), `crates/dsp-wasm` + `web/runtime/koto-audio.js` (AudioWorklet) |
| Scene DSL + planner | Pydantic v2 DSL (anchors, repeats, curves, notes), 22 physics presets, 19.6M-parameter RoPE/SwiGLU planner with an **exact FSM grammar** over quantised tokens: invalid JSON or out-of-range physics is unrepresentable |
| Agent audit + MCP | structured scorecard (true peak, clipping, DC, click score, pre-onset, LUFS, LRA, centroid trajectory, onset sharpness, stereo correlation) and a dependency-free stdio MCP server `koto-mcp` |

## Quick start

```bash
pip install maturin numpy pydantic && maturin develop --release     # builds the Rust extension
python -m koto.demos demo/                                            # six reference cues + audits
koto studio                                                           # web studio on :8765
```

```python
import koto
scene = {"seed": 7, "room": {"rt60_s": 0.9}, "events": [
  {"id": "steps", "sound": "footstep", "params": {"surface": "concrete"},
   "repeat": {"count": 6, "interval_s": 0.5, "jitter": 0.02}},
  {"id": "slam", "sound": "door", "params": {"action": "slam"},
   "anchor": {"event_id": "steps", "point": "end", "offset_s": 0.4}}]}
audio = koto.render(scene)                      # 48 kHz float32 stereo
card = koto.audit_audio(audio.stereo)           # JSON scorecard for agents
koto.write_wav("out.wav", audio.stereo)
```

## Measured results (4 shared vCPU sandbox, release build)

* Core benchmark scene (5 voices, Doppler, FDN, mastering): **~11-13 ms of CPU per second of audio (RTF ~0.012)**; `cargo test --release` asserts RTF < 0.015.
* Six demo cues end-to-end through Python (compile + render + JSON): RTF 0.0037 to 0.0135 (best of 5).
* Bit-exact determinism: same `(scene, seed)` gives identical audio on native, Python and WASM (all transcendentals use `libm`); verified for all six demos by `tests/test_agents_and_wasm.py`.
* Rust: 19 unit + 6 integration tests (stability across extreme parameters, Doppler, LUFS reference, true-peak ceiling, ChaCha8 vector). Python: 42 tests.

## Layout

`crates/` Rust workspace | `python/koto/` DSL, compiler, presets, audit, planner, MCP, studio | `web/` WASM studio | `configs/` training config |
`demo/` rendered cues + scenes + audit JSON | `docs/` architecture, DSL, agents, training | `KOTO_STATUS.md` build log | `MODEL_CARD.md`

## Honest scope

koto synthesises sound effects, ambiences, UI feedback and tuned stingers. It does not do speech, singing or animal vocalisation; the planner
emits an explicit `unsupported` refusal for those. The planner is trained on a procedural curriculum (see `docs/training.md`) and is
validated on in-distribution held-out prompts; unseen phrasing generalises less well than the grammar guarantees validity.

### Browser showcase

[Open Koto Studio](https://nikithamal.github.io/koto/) to audition six procedural scenes, inspect their waveforms and spectra, edit the render graph and export stereo WAV files. Audio is synthesized locally, without sending the graph to a server. For the scene compiler and optional text planner, start `koto studio` from a source checkout.

After rebuilding `web/pkg` or editing the studio, run `python scripts/sync_studio.py` with the native bindings installed, then run `pytest` with Node available. This regenerates the peak previews and the Pages bundle in `docs/` and checks binary parity across all demos.
