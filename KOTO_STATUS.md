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

## Phase 5 — Session 2
No Phase 5 checklist was present in the previous ledger. Priorities: verify the shipped browser renderer, improve contact synthesis, publish a static studio and preserve the finished planner.

- GitHub public; Pages configured from main:/docs.
- Shared MoLab snapshot: RTX PRO 6000 Blackwell, 14840 MiB used / 82413 MiB free, /tmp reports 7.3G used (virtual filesystem). No `koto.planner.train` PID. FINAL_DONE exists; no restart, no shared workload changes. No separate Koto audio training run identified.
- `/tmp/koto/runs/train.log`: completed 6000 steps, 2540.3 s, 3.39 GB, last loss 0.2817, validation loss 0.322064, token accuracy 91.014%, greedy exact match 27.333%, decode validity 100%.
- `runs/planner_20m/final_eval.json` (600 prompts): 25.5% exact tokens; 100% structure, sound sequence, enum accuracy, schema validity, compile success and refusal precision/recall. Mean absolute numeric bin error 4.135, 79.61% within 8 bins. Next planner priority: numeric accuracy, not grammar validity.
- model.pt 78,586,811 bytes, ckpt.pt 235,773,919 bytes. No gated dataset encountered (synthetic curriculum).
- ModelScope `nikithamal/koto-planner-20m` private visibility verified. Downloaded weights match MoLab SHA-256: model `5927711977c232b878b3ec8a6545d73ace2f0d41b67b54ce67cad33a36c762a0`, checkpoint `dfe3979dee0ad6faaca1681229ab6df0cf90e1cc704dc6d682b4c297f775cbd5`.
- Dense bubble fields now recycle the quietest resonance. Instantaneous chirp limited to 0.45 × sample rate. PyO3 and web WASM rebuilt; parity tests now load the browser binary directly via Node.
- Grass and snow footsteps add a weight-dependent sole compression pulse between the heel and toe contacts. Run Rust release tests serially on shared CPUs; the unchanged 0.015 RTF limit failed under concurrent compilation and passed serially.
- Reproduced the exact MoLab 600k train / 2k validation JSONL splits locally, SHA-256 `46fc18db5c20d7b34f4887ba6ac18ed23cd7b8bab4c81dc9b539cd5947ef7462` / `9054f9921f48aa25b716f3ddf08d167142b0819c4dd667f6204597903bda351e`. ModelScope `nikithamal/koto-planner-data` private, verified `koto_planner_data_v2.tar.gz` 33,409,421 bytes alongside v1.
- Hugging Face `NikitHamal/koto-planner-20m` private repo: upload blocked by HTTP 403 private storage limit. No completed secondary copy. Do not publish to work around quota.
- Static studio at https://nikithamal.github.io/koto/ uses the same render graph, WASM and AudioWorklet as `koto studio`; editable scene compilation and prompts remain local-only. Chromium smoke passed playback, output switch, scene change, render and WAV download, widths 320–1440. Run `python scripts/sync_studio.py` after changes to web assets or demos.
- Kaggle `iamnikithamal/koto-planner-6000` created private, status ready, seven expanded files listed at matching sizes. Backup order: verified ModelScope, attempted Hugging Face (quota), then Kaggle.
- Evaluation now excludes refusals from scene denominators and reports field-level bin errors. Historical 100% compile rate above includes refusals by the original scoring convention.
- MCP edits reject invalid indices, malformed non-root pointers and missing replacement targets. Use `add` for new optional fields. Static Pages root returned HTTP 200.
- `scripts/backup_modelscope.py` requires `MS_NAMESPACE` and `MODELSCOPE_API_TOKEN`, verifies private visibility and uploads only the five named model artifacts from a run folder. For datasets pass explicit archive files. No shared notebook files modified.
- Future `bash scripts/box_finalize.sh` runs only after training exits and final-step evidence exists. CPU-only, locked, preserves completed runs, fails on missing artifacts, evaluation or upload failure. Requires Linux `flock` and the backup environment above. Not rerun on the finished shared box.
- Independent CPU rerun on the verified model and validation split reproduced all original aggregate metrics. `docs/planner_6000_eval.json`: 555/555 scenes compiled and 45 correct refusals, 4,056 aligned numeric tokens. Largest high-volume opportunities: distance (MAE 5.50, n=382) and repeat jitter (7.32, n=260). Wind strength MAE 17.14 (n=44).
- Worklet resets after completion, releases the module URL and clamps seek offsets. Regression suite covers stereo sample export, loops and seek behavior. Run `bash scripts/check_release.sh` after native and browser builds.

### Session 2 handoff
- Final MoLab observation: no `koto.planner.train` PID, 15,806 MiB GPU used / 81,447 MiB free, 7.1G used on `/tmp`. No training resumed and no shared processes changed. No gated upstream data used.
- Release gate: 21 Rust unit + 6 integration, 59 pytest including MCP, browser worklet/WAV and six-demo WASM parity. Pages deployed the showcase (`4fab57d`); live HTML and WASM matched that release. Later rapid pushes canceled intermediate deploys; verify the latest deployment against `main` before assuming new worklet changes are live.
- Next session: `git pull --ff-only origin main`; check GitHub Pages latest build and compare `runtime/koto-audio.js` with `docs/runtime/koto-audio.js`. Recreate a Python environment with maturin, numpy, Pydantic v2, pytest and optional CPU torch. Build via `maturin develop --release`; run `bash scripts/check_release.sh` with Node available. Rebuild the web target using `cargo build -p koto-dsp-wasm --release --target wasm32-unknown-unknown`, then `wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/koto_dsp_wasm.wasm` with CLI version matching Cargo.lock, then `python scripts/sync_studio.py`.
- Restore from private ModelScope first; verify the four SHA-256 values above. After private Hugging Face capacity is available, retry the model and curriculum under private visibility only, verify file sizes and record repo IDs. Kaggle's verified private copy is already ready. No secrets, weights or dataset payloads are tracked.
- Before any new training check shared GPU, disk, existing Koto PID and checkpoint status again. Keep step 6000 intact; use a separate run directory for any numeric-accuracy experiment and rerun the same 600 prompts. Do not alter concurrent TTS processes or shared files.
