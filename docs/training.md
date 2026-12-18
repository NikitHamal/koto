# Planner training

**Task.** prompt text -> program tokens -> Scene Graph. The program language (`python/koto/planner/lang.py`) has ~720 tokens: structure tokens, sound/enum tokens,
note tokens, `REFi` anchors and 128 quantised-bin tokens `Q0..Q127` (15 for repeat counts). A bin's meaning is fixed by the preceding field, so a value outside the
physical range cannot be expressed. `Grammar.allowed()` returns the exact legal next-token set (canonical field order, per-sound parameter sets, anchors only to earlier events,
<= 8 events, 1-6 notes); decoding masks all other logits to -inf. A property test walks 3000 random programs and checks every completed one decodes, validates and compiles.

**Model.** 19.64M parameters: d=512, 6 layers, 8 heads, SwiGLU d_ff=1408, RoPE, RMSNorm, tied embeddings, KV-cache decode (`planner/model.py`).

**Data.** `python -m koto.data_gen.gen out.jsonl N SEED` draws multi-clause prompts (1-5 events; relative timing "3 seconds later / while that happens / 2 seconds after X starts";
counts, intervals, irregularity, spatial motion, room/master/loop, gain adverbs) and labels from the same random draw, plus 7% refusals (speech, singing, animals, full songs).
Reference run: 600,000 train / 2,000 val (seeds 1 / 999), backed up privately on ModelScope.

**Run.** `python -m koto.planner.train --config configs/planner_20m.json --out runs/planner_20m` (resumable, bf16 autocast, `gpu_mem_fraction` cap so it can share a GPU,
`grad_checkpointing` for <= 6 GB). `--smoke` runs 100 steps anywhere. Peak VRAM at micro-batch 64 is ~3.4 GB in bf16.
Evaluation reports val loss, token accuracy, **constrained-greedy exact match**, and decode validity (always 1.0 by construction).

### Held-out evaluation

Run `python -m koto.planner.evaluate runs/planner_20m data/val.jsonl 600 runs/planner_20m/eval.json` to measure greedy decoding on the first 600 validation prompts. Since Phase 5, `scene_count` excludes refusals; schema and compile rates use this denominator and are null when no scenes were predicted. Earlier reports counted every refusal as a successful compile. `bin_errors_by_field` compares numeric tokens only when the masked structure is identical, attributing each bin to the grammar's active argument. Compare sample counts as well as mean error: ranges and bin counts differ by field.

### 6,000-step reference checkpoint

[CPU evaluation report](planner_6000_eval.json) — first 600 validation rows (seed 999), greedy decode, 555 compiled scenes and 45 correct refusals. All original aggregate scores reproduced on CPU. Of 4,056 aligned numeric tokens, 79.61% were within eight bins of the target. Exact programs: 25.5%. Offsets (631 observations), azimuth (382), repeat count and interval (260 each) had zero bin error.

For the next experiment, separate explicit numeric prompts from descriptive ranges. Distance had 5.50 bins mean absolute error over 382 observations, repeat jitter 7.32 over 260. Wind strength was less frequent but less accurate (17.14 over 44). Track both sample counts and deviations before changing the decoding policy. Compare the same held-out rows and preserve the original validation split.
