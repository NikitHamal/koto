"""Scene Graph -> flat render graph: resolves anchors, repeats, tracks, automation, spatial paths."""
from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np

from . import presets_a, presets_b  # noqa: F401  (register presets)
from .presets_core import REGISTRY, Ctx, note_hz
from .scene import Event, Scene, UnsupportedRequest


def _pts(c: Any) -> list[dict] | float:
    if isinstance(c, (int, float)):
        return float(c)
    return [p if isinstance(p, dict) else p.model_dump() for p in c]


def eval_curve(c: Any, t: float) -> float:
    c = _pts(c)
    if isinstance(c, float):
        return c
    if t <= c[0]["t"]:
        return c[0]["v"]
    if t >= c[-1]["t"]:
        return c[-1]["v"]
    for a, b in zip(c, c[1:]):
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / max(b["t"] - a["t"], 1e-9)
            sh = a.get("shape", "linear")
            if sh == "exponential" and a["v"] * b["v"] > 0:
                return a["v"] * (b["v"] / a["v"]) ** u
            w = {"ease_in_out": 0.5 - 0.5 * math.cos(math.pi * u), "s_curve": u * u * u * (u * (6 * u - 15) + 10)}.get(sh, u)
            return a["v"] + (b["v"] - a["v"]) * w
    return c[-1]["v"]


def shift_curve(c: Any, offset: float) -> Any:
    """Re-express an event-relative curve in voice-local time (voice starts `offset` s into the event)."""
    c = _pts(c)
    if isinstance(c, float) or offset == 0:
        return c
    out = [{"t": 0.0, "v": eval_curve(c, offset), "shape": "linear"}]
    out += [{**p, "t": p["t"] - offset} for p in c if p["t"] - offset > 1e-6]
    return out if len(out) > 1 else out[0]["v"]


def add_curves(a: Any, b: Any) -> Any:
    a, b = _pts(a), _pts(b)
    if isinstance(a, float) and isinstance(b, float):
        return a + b
    ts = set()
    for c in (a, b):
        if not isinstance(c, float):
            for p, q in zip(c, c[1:]):
                n = 1 if p.get("shape", "linear") == "linear" else 12
                ts.update(p["t"] + (q["t"] - p["t"]) * i / n for i in range(n))
            ts.add(c[-1]["t"])
    return [{"t": round(t, 6), "v": eval_curve(a, t) + eval_curve(b, t), "shape": "linear"} for t in sorted(ts)]


def _spatial(sp: Any, offset: float) -> dict:
    d = {k: shift_curve(_pts(v), offset) for k, v in sp.model_dump(exclude_none=True).items() if k != "doppler"}
    d = {k: (_pts(v) if not isinstance(v, (int, float)) else float(v)) for k, v in d.items()}
    d["doppler"] = sp.doppler
    return d


def _rng(seed: int, key: str, k: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode()), k])


def compile_scene(scene: Scene | dict) -> dict:
    if not isinstance(scene, Scene):
        scene = Scene.model_validate(scene)
    if scene.unsupported:
        raise UnsupportedRequest(scene.unsupported.reason, scene.unsupported.message)
    tracks = {t.id: t for t in scene.tracks}
    ev_by_id = {e.id: e for e in scene.events if e.id}
    span: dict[int, tuple[float, float, list[tuple[float, dict, float]]]] = {}
    busy: set[int] = set()

    def occurrences(e: Event, idx: int):
        if idx in span:
            return span[idx]
        if idx in busy:
            raise ValueError(f"anchor cycle through event {e.id or idx}")
        busy.add(idx)
        if e.sound not in REGISTRY:
            raise ValueError(f"unknown sound {e.sound!r}; available: {sorted(REGISTRY)}")
        base = e.at_s or 0.0
        if e.anchor:
            ref = ev_by_id.get(e.anchor.event_id)
            if ref is None:
                raise ValueError(f"anchor references unknown event {e.anchor.event_id!r}")
            rs, re_, _ = occurrences(ref, scene.events.index(ref))
            base = (rs if e.anchor.point == "start" else re_) + e.anchor.offset_s
        base = max(base, 0.0)
        key = e.id or f"{e.sound}#{idx}"
        rep = e.repeat
        n = rep.count if rep else 1
        occ, end = [], base
        for k in range(n):
            r = _rng(scene.seed, key, k)
            t = base + (k * rep.interval_s + (r.normal(0, rep.jitter) if rep and k else 0.0) if rep else 0.0)
            t = max(t, 0.0)
            pitch = note_hz(e.pitch) if e.pitch is not None else None
            gdb = float(r.normal(0, rep.gain_jitter_db)) if rep and rep.gain_jitter_db else 0.0
            if pitch and rep and rep.pitch_jitter_st:
                pitch *= 2 ** (float(r.normal(0, rep.pitch_jitter_st)) / 12)
            ctx = Ctx(dict(e.params), r, pitch, [note_hz(x) for x in e.notes or []], e.duration_s)
            voices, length = REGISTRY[e.sound][0](ctx)
            occ.append((t, {"voices": voices}, gdb))
            end = max(end, t + (e.duration_s or length))
        busy.discard(idx)
        span[idx] = (base, end, occ)
        return span[idx]

    out: list[dict] = []
    for idx, e in enumerate(scene.events):
        tr = tracks.get(e.track)
        if tr and tr.mute:
            continue
        _, _, occ = occurrences(e, idx)
        for k, (t0, pack, gdb) in enumerate(occ):
            for j, v in enumerate(pack["voices"]):
                v = {**v}
                off = v["start_s"]
                v["start_s"] = round(t0 + off, 6)
                v["gain_db"] = v["gain_db"] + e.gain_db + gdb + (tr.gain_db if tr else 0.0)
                if tr and tr.send_db is not None:
                    v["send_db"] = v["send_db"] + tr.send_db
                v["id"] = f"{e.id or e.sound}.{k}.{j}"
                auto = dict(v.get("auto", {}))
                for name, c in e.automation.items():
                    c = shift_curve(c, off)
                    if name in ("gain_db", "pitch_st") and name in auto:
                        auto[name] = add_curves(auto[name], c)
                    else:
                        auto[name] = _pts(c)
                if auto:
                    v["auto"] = auto
                if e.spatial:
                    v["spatial"] = _spatial(e.spatial, off)
                out.append(v)
    graph: dict[str, Any] = {"sample_rate": 48000, "seed": scene.seed, "voices": out}
    if scene.room:
        graph["room"] = scene.room.model_dump()
    graph["master"] = scene.master.model_dump(exclude_none=True)
    if scene.duration_s:
        graph["duration_s"] = scene.duration_s
    if scene.loop:
        graph["master"]["loop_xfade_s"] = scene.loop_xfade_s
        if not scene.duration_s:
            raise ValueError("loop scenes must set duration_s")
        graph["duration_s"] = scene.duration_s + scene.loop_xfade_s
    return graph
