"""Six reference cues expressed in the Scene Graph DSL. `python -m koto.demos demo/` renders + audits them."""
from __future__ import annotations

import json
import os
import sys
import time

from . import audit_audio, render, write_wav

DEMOS: dict[str, dict] = {
    "doppler_flyby": {
        "seed": 11, "duration_s": 3.2, "room": {"rt60_s": 0.55, "wet_db": -22, "size": 2.0}, "master": {"preset": "game"},
        "events": [
            {"id": "air", "sound": "whoosh", "at_s": 0.0, "duration_s": 3.0, "params": {"speed": 0.9, "tone": 0.48}, "gain_db": -1,
             "spatial": {"x": [{"t": 0, "v": -55}, {"t": 3, "v": 55}], "y": 5.5, "z": 2.5}},
            {"id": "engine", "sound": "mechanical", "at_s": 0.0, "duration_s": 3.0, "pitch": 135, "params": {"kind": "motor"}, "gain_db": -3,
             "spatial": {"x": [{"t": 0, "v": -55}, {"t": 3, "v": 55}], "y": 5.5, "z": 2.5}},
        ]},
    "footsteps_to_door_slam": {
        "seed": 5, "duration_s": None, "room": {"rt60_s": 0.9, "wet_db": -16, "size": 1.4}, "master": {"preset": "game"},
        "events": [
            {"id": "steps", "sound": "footstep", "at_s": 0.0, "params": {"surface": "concrete", "weight": 1.1},
             "repeat": {"count": 6, "interval_s": 0.52, "jitter": 0.02, "gain_jitter_db": 1.5},
             "spatial": {"az_deg": [{"t": 0, "v": -50}, {"t": 3, "v": 0}], "dist_m": [{"t": 0, "v": 9}, {"t": 3, "v": 2.5}]}},
            {"id": "creak", "sound": "door", "params": {"action": "creak"}, "anchor": {"event_id": "steps", "offset_s": 0.25}, "duration_s": 1.1, "gain_db": -4,
             "spatial": {"az_deg": 20, "dist_m": 2.5}},
            {"id": "slam", "sound": "door", "params": {"action": "slam"}, "anchor": {"event_id": "creak", "point": "end", "offset_s": 0.35}, "gain_db": 3,
             "spatial": {"az_deg": 20, "dist_m": 2.5}},
        ]},
    "rain_on_metal_loop": {
        "seed": 21, "duration_s": 8.0, "loop": True, "loop_xfade_s": 0.6, "room": {"rt60_s": 1.0, "wet_db": -18}, "master": {"preset": "game"},
        "events": [
            {"id": "rain", "sound": "rain", "at_s": 0.0, "duration_s": 9.0, "params": {"surface": "metal", "intensity": 0.7}},
            {"id": "gust", "sound": "wind", "at_s": 0.0, "duration_s": 9.0, "params": {"strength": 0.3}, "gain_db": -14},
        ]},
    "ui_interaction_pack": {
        "seed": 3, "room": {"rt60_s": 0.35, "wet_db": -26, "size": 0.6}, "master": {"preset": "web"},
        "events": [
            {"id": "hover", "sound": "ui", "at_s": 0.0, "params": {"kind": "hover"}},
            {"id": "tick", "sound": "ui", "anchor": {"event_id": "hover", "offset_s": 0.4}, "params": {"kind": "tick"}},
            {"id": "toggle", "sound": "ui", "anchor": {"event_id": "tick", "offset_s": 0.4}, "params": {"kind": "toggle"}},
            {"id": "confirm", "sound": "ui", "anchor": {"event_id": "toggle", "offset_s": 0.5}, "params": {"kind": "confirm"}},
            {"id": "notify", "sound": "ui", "anchor": {"event_id": "confirm", "offset_s": 0.9}, "params": {"kind": "notify"}, "pitch": "E6"},
            {"id": "error", "sound": "ui", "anchor": {"event_id": "notify", "offset_s": 1.1}, "params": {"kind": "error"}, "pitch": "A5"},
        ]},
    "d_minor_church_bell": {
        "seed": 8, "room": {"rt60_s": 4.2, "size": 3.2, "wet_db": -9, "damping": 0.5, "predelay_ms": 35}, "master": {"preset": "film"},
        "events": [
            {"id": "toll", "sound": "bell", "at_s": 0.0, "pitch": "D3", "params": {"timbre": "bell"}, "gain_db": 0,
             "repeat": {"count": 2, "interval_s": 2.6, "jitter": 0.0, "gain_jitter_db": 0.5}, "spatial": {"az_deg": -10, "dist_m": 30}},
            {"id": "chord", "sound": "stinger", "anchor": {"event_id": "toll", "point": "end", "offset_s": -4.5}, "notes": ["D3", "F3", "A3", "D4", "F4"],
             "params": {"timbre": "bell", "spread_s": 0.11, "decay_s": 5.5}, "gain_db": -3},
        ]},
    "scifi_riser_sub_drop": {
        "seed": 99, "room": {"rt60_s": 1.8, "wet_db": -15, "size": 2.0}, "master": {"preset": "film"},
        "events": [
            {"id": "rise", "sound": "riser", "at_s": 0.0, "duration_s": 3.2, "pitch": 98, "params": {"octaves": 3.0}},
            {"id": "drop", "sound": "sub_drop", "anchor": {"event_id": "rise", "point": "end", "offset_s": 0.0}, "gain_db": 2},
            {"id": "hit", "sound": "explosion", "anchor": {"event_id": "rise", "point": "end", "offset_s": 0.0}, "params": {"size": 0.8}, "gain_db": -5},
            {"id": "zaps", "sound": "zap", "anchor": {"event_id": "rise", "point": "end", "offset_s": 0.8}, "pitch": 3200,
             "repeat": {"count": 4, "interval_s": 0.22, "jitter": 0.01, "pitch_jitter_st": 3}, "gain_db": -8,
             "spatial": {"az_deg": [{"t": 0, "v": -60}, {"t": 1, "v": 60}], "dist_m": 4}},
        ]},
}
EXPECT = {"rain_on_metal_loop": {"loop": True, "transient": False}, "doppler_flyby": {"transient": False, "max_pre_onset_ms": 700}, "scifi_riser_sub_drop": {"max_pre_onset_ms": 1500}}


def main(outdir: str = "demo") -> int:
    os.makedirs(outdir, exist_ok=True)
    rows, bad = [], 0
    for name, scene in DEMOS.items():
        scene = {k: v for k, v in scene.items() if v is not None}
        t0 = time.perf_counter()
        a = render(scene)
        dt = time.perf_counter() - t0
        card = audit_audio(a.stereo, expect=EXPECT.get(name))
        card["render"] = {"wall_ms": round(dt * 1000, 1), "rtf": round(dt / a.duration_s, 5), "sha": a.hash_hex}
        write_wav(f"{outdir}/{name}.wav", a.stereo)
        with open(f"{outdir}/{name}.scene.json", "w") as f:
            json.dump(scene, f, indent=1)
        with open(f"{outdir}/{name}.audit.json", "w") as f:
            json.dump(card, f, indent=1)
        bad += card["verdict"] != "pass"
        p = card["perceptual"]
        rows.append(f"{name:<26} {card['verdict']:<5} score={card['score']:.2f} dur={card['signal']['duration_s']:.2f}s "
                    f"LUFS={p['integrated_lufs']:.1f} LRA={p['loudness_range_lu']:.1f} TP={card['signal']['true_peak_dbtp']:.1f} "
                    f"cent={p['spectral_centroid']['mean_hz']:.0f}Hz({p['spectral_centroid']['trend']}) corr={p['stereo_correlation']:.2f} "
                    f"rtf={card['render']['rtf']} {card['issues'] or ''}")
    print("\n".join(rows))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "demo"))
