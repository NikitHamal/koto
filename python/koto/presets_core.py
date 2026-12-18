"""Preset framework. A preset is a *recipe over the physics graph*: it returns flat voices
(exciter -> body -> filter -> automation) plus a nominal length. No samples, no lookup audio."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

_NOTE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_hz(p: Any, default: float = 440.0) -> float:
    """'D4' -> 293.66, MIDI number (<=127) -> Hz, larger numbers are taken as Hz."""
    if p is None:
        return default
    if isinstance(p, str):
        m = _NOTE.match(p.strip())
        if not m:
            try:
                return float(p)
            except ValueError as e:
                raise ValueError(f"bad pitch {p!r}") from e
        n = _SEMI[m.group(1).upper()] + {"#": 1, "b": -1, "": 0}[m.group(2)] + 12 * (int(m.group(3)) + 1)
        return 440.0 * 2 ** ((n - 69) / 12)
    p = float(p)
    return 440.0 * 2 ** ((p - 69) / 12) if p <= 127 else p


def curve(*pts: tuple, shape: str = "linear") -> list[dict]:
    """curve((0, -20), (0.5, 0, 's_curve'), (1, -40)) -> breakpoints."""
    out = []
    for p in pts:
        out.append({"t": float(p[0]), "v": float(p[1]), "shape": p[2] if len(p) > 2 else shape})
    return out


def voice(exciter: dict, *, start: float = 0.0, dur: float = 0.2, tail: float = 0.0, gain: float = 0.0,
          body: dict | None = None, filt: dict | None = None, auto: dict | None = None, send: float = -16.0,
          spatial: dict | None = None, vid: str = "") -> dict:
    v: dict[str, Any] = {"id": vid, "start_s": start, "dur_s": dur, "tail_s": tail, "gain_db": gain,
                         "exciter": exciter, "send_db": send}
    if body:
        v["body"] = body
    if filt:
        v["filter"] = filt
    if auto:
        v["auto"] = auto
    if spatial:
        v["spatial"] = spatial
    return v


@dataclass
class Ctx:
    params: dict[str, Any]
    rng: np.random.Generator
    pitch: float | None = None
    notes: list[float] = field(default_factory=list)
    duration: float | None = None

    def p(self, name: str, default: Any) -> Any:
        return self.params.get(name, default)

    def f(self, name: str, default: float, lo: float, hi: float) -> float:
        return float(np.clip(float(self.params.get(name, default)), lo, hi))

    def jit(self, amount: float) -> float:
        """Multiplicative variation in [1-amount, 1+amount]."""
        return 1.0 + amount * float(self.rng.uniform(-1, 1))


Recipe = Callable[[Ctx], tuple[list[dict], float]]
REGISTRY: dict[str, tuple[Recipe, str, dict]] = {}


def preset(name: str, doc: str, **param_doc: str):
    def deco(fn: Recipe) -> Recipe:
        REGISTRY[name] = (fn, doc, param_doc)
        return fn

    return deco


def wide(vs: list[dict]) -> list[dict]:
    """Decorrelated stereo bed: each voice is duplicated on both sides (independent RNG streams, no Doppler/air filter)."""
    out = []
    for v in vs:
        for side, pan in (("L", -0.8), ("R", 0.8)):
            w = {**v, "id": f"{v.get('id', '')}{side}", "gain_db": v["gain_db"] - 3.0, "pan": pan}
            out.append(w)
    return out
