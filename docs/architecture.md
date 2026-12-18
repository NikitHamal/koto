# Architecture

```
text prompt --> planner (19.6M, FSM-constrained) --\
                                                    >-- Scene Graph (JSON) --> compiler --> flat render graph --> Rust core --> 48 kHz stereo
agent / human --------------------------------------/        |                (anchors, repeats,         |            (native | PyO3 | WASM)
                                                           audit <------------ automation, presets)     +--> LUFS/true-peak master
```

## Render graph (what the Rust core consumes)

`{sample_rate:48000, seed, duration_s?, voices[], room?, master{preset|target_lufs|ceiling_dbtp|loop_xfade_s}, analyze?}`.
A **voice** is `exciter -> body? -> filter? -> amplitude automation -> (pan | spatial)` plus an FDN send:

* **Exciters** `impulse`, `noise_burst` (white/pink/brown), `friction` (phase-accumulating stick-slip with random slip energy), `granular`
  (Poisson <-> periodic via `jitter`), `turbulence` (gusting band-pass noise), `osc` (sine/saw/square/triangle/FM, PolyBLEP, unison),
  `bubbles` (Minnaert `f0 = 3.26/r`, damping `0.043 f + 0.0014 f^1.5`, upward chirp, log-uniform radii).
* **Bodies** `modal` (2nd-order resonators, exact pole placement, `|z| <= 0.99999`; ratio tables from free-bar, circular-membrane and bell-partial theory;
  frequency-dependent T60) and `waveguide` (fractional delay loop, loop low-pass with group-delay compensation, `string` = +1 reflection, `pipe` = -1).
* **Automation** `gain_db`, `pitch_st` (retunes oscillators, modal banks, waveguides, bubbles), `cutoff_hz`, `resonance`; breakpoints with
  `linear | exponential | ease_in_out | s_curve` segments evaluated at control rate (16 samples) with per-sample gain ramps.
* **Spatial** azimuth/elevation/distance or Cartesian path; Doppler is physical propagation delay `(d(t) - d_min)/c` read with linear interpolation
  (causal, closest approach on time); air absorption `fc = 20 kHz / (1 + 0.05 d)`; constant-power pan + ITD (<= 0.66 ms) + far-ear shadow; static sources are computed once.
* **Room** 8 mutually-prime delay lines, Householder feedback (orthogonal => lossless prototype), per-line RT60 gains, damping, decorrelated stereo taps, pre-delay.
* **Master** BS.1770-4 K-weighting + gating (400 ms blocks, -70 abs / -10 rel), LRA (3 s blocks, 10-95 percentile), 4x polyphase true-peak estimate,
  look-ahead limiter (2 ms min-filter + boxcar, provably <= required gain at every sample), presets `game -16/-1`, `film -24/-2`, `web -16/-1`, `mobile -14/-1`,
  equal-power loop cross-fade.

## Numerical safety and determinism

ChaCha8 PRNG (reference-vector tested) seeded per voice from `(seed, voice_index)` so voice order never changes other voices. Recursive state is
flushed below 1e-18, every voice sample passes `sane()` (NaN/Inf -> 0, clamp +-64), user parameters are clamped on entry. Tests drive every exciter x body x filter x room
with `{-5, 0, 1, 20, 20000, 1e7, 1e30}` and require finite, bounded output. `libm` is used for all transcendentals so WASM equals native bit for bit.

## Performance notes

`f32::floor` is a libm call on baseline x86-64, so hot paths use integer truncation; sines use a branch-light Taylor kernel (error < 6e-8);
exciter decay coefficients are cached; granular/bubble pools use bitmasks. The loudness report can be skipped (`analyze:false`, used by the Python wrapper).
