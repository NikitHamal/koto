# Agent guide (MCP + audit)

Configure any MCP client with a stdio server:

```json
{"mcpServers": {"koto": {"command": "koto-mcp", "env": {"KOTO_PLANNER_DIR": "/path/to/planner_20m", "KOTO_OUT_DIR": "/tmp/koto_out"}}}}
```

Tools: `describe_dsl`, `plan_scene`, `render_scene`, `edit_scene_diff`, `render_variants`, `audit_audio`. Tool errors that an agent can repair
(`invalid_scene`, `bad_patch`) are returned as data. `plan_scene` never falls back to heuristics: without planner weights it reports `planner weights not found`.

## Refinement loop

1. `describe_dsl` once; `plan_scene` (or write a scene yourself).
2. `render_scene` -> `wav_path` + scorecard. Read `issues` (must be empty) and `warnings`.
3. Tune with `edit_scene_diff` (RFC 6902 ops, e.g. `{"op":"replace","path":"/events/2/params/hardness","value":0.9}`); the response includes a perceptual delta
   (LUFS, centroid, score, duration) so you can tell whether the edit did what you intended.
4. `render_variants` for N seeds (micro-timing / grain / noise realisations), pick `best_seed`.

## Scorecard fields

`signal`: `true_peak_dbtp`, `sample_peak_db`, `clipped_samples`, `dc_offset`, `click_score` (0..1 second-difference outliers vs local activity), `pre_onset_silence_ms`, `tail_silence_ms`.
`perceptual`: `integrated_lufs`, `loudness_range_lu`, `short_term_max_lufs`, `momentary_max_lufs`, `spectral_centroid{mean_hz,trend,slope_oct_per_s,trajectory_hz[8]}`,
`onset_rise_ms`, `onset_steepness_db_per_ms`, `stereo_correlation`, `stereo_width`.
`expect` relaxes checks that are intentional: `{"transient": false}` makes clicks failures, `{"max_pre_onset_ms": 1500}` for risers/flybys, `{"loop": true}` checks the seam, `{"lufs_target": -16}`.

### Patch behavior

Use `add` for an absent optional property, such as an event's first `gain_db`. `replace` and `remove` require existing targets. Array indices are zero-based; `add` permits an index equal to the length or `-` to append. Use `~1` for a slash and `~0` for a tilde inside a field name. Only non-root paths are supported. Invalid operations return `bad_patch` without changing the input scene.
