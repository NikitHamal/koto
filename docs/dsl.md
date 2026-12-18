# Scene Graph DSL

Authoritative schema: `python -c "import koto,json;print(json.dumps(koto.Scene.model_json_schema()))"` (also returned by the MCP `describe_dsl` tool).
Unknown fields are rejected (`extra="forbid"`), so agents get precise validation errors.

```json
{
  "seed": 8, "duration_s": null, "loop": false,
  "tracks": [{"id": "main", "gain_db": 0, "send_db": null, "mute": false}],
  "events": [
    {"id": "toll", "sound": "bell", "pitch": "D3", "at_s": 0,
     "repeat": {"count": 2, "interval_s": 2.6, "jitter": 0.0, "gain_jitter_db": 0.5},
     "spatial": {"az_deg": -10, "dist_m": 30}},
    {"id": "chord", "sound": "stinger", "notes": ["D3","F3","A3","D4"],
     "params": {"timbre": "bell", "spread_s": 0.11, "decay_s": 5.5},
     "anchor": {"event_id": "toll", "point": "end", "offset_s": -4.5}}
  ],
  "room": {"rt60_s": 4.2, "size": 3.2, "wet_db": -9, "damping": 0.5, "predelay_ms": 35},
  "master": {"preset": "film"}
}
```

* **Timing**: `at_s` (absolute) or `anchor {event_id, point: start|end, offset_s}`. Anchoring to an event with `repeat` uses its first start / last end.
  Cycles and unknown ids raise errors. `repeat.jitter` is a Gaussian std-dev in seconds; `gain_jitter_db` / `pitch_jitter_st` humanise each hit. All randomness derives from `(scene.seed, event key, occurrence)`.
* **Pitch**: note name (`"D3"`, `"F#4"`), MIDI number (<= 127) or Hz. `notes` gives chords/arpeggios for `stinger`.
* **Automation** (`gain_db`, `pitch_st`, `cutoff_hz`, `resonance`): number or `[{t, v, shape}]` with event-relative time; summed with a preset's own gain/pitch curves.
* **Spatial**: `az_deg` (0 front, +90 right), `el_deg`, `dist_m`, or Cartesian `x` (right) `y` (front) `z` (up); each a number or curve. Moving sources get physical Doppler.
* **Loops**: `loop:true` + `duration_s` gives an equal-power cross-faded seamless loop of exactly `duration_s`.
* **Refusal**: `{"unsupported": {"reason": "human_speech|singing|animal_vocalization|music_track|other"}}` raises `UnsupportedRequest`.

Sounds: run `koto presets`. Each preset is a recipe over the physics graph, e.g. `impact(material,size,hardness)`, `footstep(surface,weight)`, `door(action)`,
`whoosh(speed,tone)`, `ui(kind)`, `rain(surface,intensity)`, `bell(timbre)`, `stinger(notes,timbre,spread_s,decay_s)`, `riser(octaves)`, `sub_drop`, `zap`, `explosion(size)`, `water(kind)`, `fire`, `thunder`, `pluck(kind)`.
