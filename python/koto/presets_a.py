"""Presets A: impacts, footsteps, doors, scrapes, mechanical foley, rustle."""
from __future__ import annotations

import numpy as np

from .presets_core import Ctx, curve, preset, voice

NOISE = lambda decay, color="white", amp=1.0, attack=0.0: {"type": "noise_burst", "color": color, "decay_s": decay, "attack_s": attack, "amp": amp}
MODAL = lambda mat, hz, t60, modes=10, bright=0.5: {"type": "modal", "material": mat, "hz": hz, "t60_s": t60, "modes": modes, "brightness": bright}


@preset("impact", "Struck object: physical exciter + material modal body.",
        material="metal|glass|wood|stone|plastic|membrane|bar|bell", size="0.1..3 (bigger = lower, longer ring)",
        hardness="0..1 (brightness of strike)")
def impact(c: Ctx):
    mat = c.p("material", "metal")
    size = c.f("size", 1.0, 0.1, 3.0)
    hard = c.f("hardness", 0.6, 0.0, 1.0)
    base = {"metal": 520, "glass": 1400, "wood": 330, "stone": 260, "plastic": 420, "membrane": 120, "bar": 640, "bell": 400}.get(mat, 500)
    t60 = {"metal": 1.6, "glass": 1.1, "wood": 0.22, "stone": 0.12, "plastic": 0.1, "membrane": 0.35, "bar": 1.8, "bell": 4.0}.get(mat, 0.5)
    hz = (c.pitch or base) / size ** 0.7 * c.jit(0.04)
    t60 = t60 * size ** 0.5 * c.jit(0.05)
    vs = [voice({"type": "impulse", "amp": 1.0}, dur=0.002, tail=t60, gain=-6, body=MODAL(mat, hz, t60, 12, hard), send=-12),
          voice(NOISE(0.004 + 0.01 * (1 - hard), "white", 0.5 * hard + 0.1), dur=0.03, gain=-12,
                filt={"mode": "highpass", "cutoff_hz": 1500 + 4000 * hard, "q": 0.7}, send=-18)]
    return vs, t60 + 0.05


@preset("footstep", "Single footstep; heel-toe two-stage contact.", surface="concrete|wood|gravel|grass|snow|metal|tile",
        weight="0.3..2 (body mass)")
def footstep(c: Ctx):
    s, w = c.p("surface", "concrete"), c.f("weight", 1.0, 0.3, 2.0)
    j = c.jit(0.08)
    thump = {"concrete": ("stone", 150), "wood": ("wood", 140), "tile": ("glass", 260), "metal": ("metal", 210)}.get(s)
    vs = []
    for k, (t0, g) in enumerate([(0.0, 0.0), (0.075 / w ** 0.3, -5.0)]):
        if thump:
            mat, hz = thump
            vs.append(voice({"type": "impulse", "amp": 1.0}, start=t0, dur=0.002, tail=0.25 if s == "metal" else 0.12, gain=g - 2 - 6 * (s == "metal"),
                            body=MODAL(mat, hz * j * (1.25 if k else 1.0) / w ** 0.3, 0.25 if s == "metal" else 0.1, 8, 0.4), send=-14))
            vs.append(voice(NOISE(0.02, "pink", 0.3), start=t0, dur=0.04, gain=g - 8, filt={"mode": "bandpass", "cutoff_hz": 2200 * j, "q": 0.8}))
        elif s == "gravel":
            vs.append(voice({"type": "granular", "rate": 900, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.006}, start=t0, dur=0.11,
                            gain=g - 14, filt={"mode": "bandpass", "cutoff_hz": 3000 * j, "q": 0.6}, auto={"gain_db": curve((0, -6), (0.03, 0), (0.11, -30), shape="exponential")}))
        else:  # grass / snow: soft filtered noise crunch
            hz = 1800 if s == "snow" else 900
            vs.append(voice(NOISE(0.07, "pink", 0.8, 0.008), start=t0, dur=0.12, gain=g - 8, filt={"mode": "bandpass", "cutoff_hz": hz * j, "q": 0.5}))
            if s == "snow":
                vs.append(voice({"type": "granular", "rate": 600, "jitter": 1.0, "grain_s": 0.003}, start=t0, dur=0.12, gain=g - 16, filt={"mode": "highpass", "cutoff_hz": 4000, "q": 0.7}))
    if s in ("grass", "snow"):
        # Sole loading between heel and toe: a muffled compaction pulse
        # that darkens as the substrate compresses under the foot.
        load = w ** 0.3
        span = 0.095 / load
        center = (480 if s == "snow" else 330) * j / load
        vs.append(voice(NOISE(0.045, "pink", 0.8, 0.012), start=0.018 / load,
                        dur=span, gain=-15 + 6 * (w - 1), send=-22,
                        filt={"mode": "bandpass", "cutoff_hz": center, "q": 0.85},
                        auto={"cutoff_hz": curve((0, center), (span, center * 0.45)),
                              "gain_db": curve((0, -12), (span * 0.35, 0), (span, -60))}))
    return vs, 0.35


@preset("door", "Door: slam, close, creak, knock.", action="slam|close|creak|knock", wood="true|false (wooden vs metal)")
def door(c: Ctx):
    a = c.p("action", "slam")
    mat = "wood" if c.p("wood", True) else "metal"
    if a == "creak":
        d = c.duration or 1.2
        hz = (c.pitch or 310) * c.jit(0.05)
        return [voice({"type": "friction", "velocity": curve((0, 0.1), (d * 0.5, 0.9, "ease_in_out"), (d, 0.15)), "pressure": 0.7, "roughness": 0.6, "grain_hz": 55, "amp": 0.8},
                      dur=d, tail=0.3, gain=-10, body=MODAL(mat, hz, 0.35, 7, 0.55), send=-16)], d + 0.3
    if a == "knock":
        return [voice({"type": "impulse"}, start=0.14 * k, dur=0.002, tail=0.25, gain=-4 - 2 * k, body=MODAL("wood", 190 * c.jit(0.03), 0.2, 8, 0.5), send=-12) for k in range(3)], 0.7
    big = a == "slam"
    vs = [voice({"type": "impulse", "amp": 1.0}, dur=0.002, tail=0.9 if big else 0.4, gain=-4, body=MODAL("membrane" if mat == "wood" else "metal", 62 * c.jit(0.05), 0.7 if big else 0.3, 8, 0.4), send=-8),
          voice(NOISE(0.05, "brown", 1.0), dur=0.08, gain=-6 if big else -14, filt={"mode": "lowpass", "cutoff_hz": 900, "q": 0.7}),
          voice({"type": "impulse"}, start=0.004, dur=0.002, tail=0.3, gain=-10, body=MODAL(mat, 240 * c.jit(0.04), 0.25, 8, 0.8), send=-10)]
    if big:  # latch rattle
        vs.append(voice({"type": "granular", "rate": 90, "jitter": 1.0, "amp_var": 0.8, "grain_s": 0.004}, start=0.03, dur=0.18, gain=-22, body=MODAL("metal", 2400, 0.08, 5, 0.7)))
    return vs, 1.1 if big else 0.6


@preset("scrape", "Friction scrape of an object across a surface.", material="metal|glass|wood|stone|plastic", pressure="0..1",
        speed="0..2")
def scrape(c: Ctx):
    d = c.duration or 0.9
    sp, pr = c.f("speed", 1.0, 0.05, 2.0), c.f("pressure", 0.6, 0.0, 1.0)
    mat = c.p("material", "metal")
    hz = (c.pitch or {"metal": 1200, "glass": 2100, "wood": 480, "stone": 700, "plastic": 900}.get(mat, 900)) * c.jit(0.05)
    return [voice({"type": "friction", "velocity": curve((0, 0.0), (d * 0.2, sp), (d * 0.8, sp * 0.8), (d, 0.0), shape="ease_in_out"), "pressure": pr, "roughness": 0.7, "grain_hz": 420, "amp": 0.5},
                  dur=d, tail=0.25, gain=-14, body=MODAL(mat, hz, 0.15, 8, 0.6), send=-18)], d + 0.25


@preset("mechanical", "Foley machinery.", kind="click|latch|servo|motor|gear|switch")
def mechanical(c: Ctx):
    k = c.p("kind", "click")
    d = c.duration or 0.6
    if k in ("click", "switch", "latch"):
        n = 2 if k != "latch" else 3
        return [voice({"type": "impulse"}, start=0.025 * i * (1 + (k == "latch")), dur=0.001, tail=0.08, gain=-4 - 3 * i,
                      body=MODAL("plastic" if k != "latch" else "metal", (1800 if k == "click" else 950) * c.jit(0.04) * (1.2 if i else 1), 0.05, 6, 0.8), send=-20) for i in range(n)], 0.3
    if k == "servo":
        f0 = (c.pitch or 380) * c.jit(0.03)
        pit = curve((0, 0), (0.08, 7, "s_curve"), (d * 0.8, 7), (d, 1, "ease_in_out"))
        return [voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 3, "detune_cents": 6, "amp": 0.5}, dur=d, gain=-12, filt={"mode": "bandpass", "cutoff_hz": f0 * 3, "q": 3},
                      auto={"pitch_st": pit, "gain_db": curve((0, -30), (0.05, 0), (d * 0.85, -2), (d, -40), shape="exponential")}),
                voice(NOISE(d, "pink", 0.2), dur=d, gain=-20, filt={"mode": "highpass", "cutoff_hz": 3000, "q": 0.7})], d + 0.05
    f0 = (c.pitch or (60 if k == "motor" else 140)) * c.jit(0.03)
    vs = [voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 2, "detune_cents": 9, "amp": 0.5}, dur=d, gain=-12, filt={"mode": "lowpass", "cutoff_hz": 900, "q": 1.4}),
          voice({"type": "granular", "rate": f0 * 2, "jitter": 0.1, "grain_s": 0.002}, dur=d, gain=-24, body=MODAL("metal", 1800, 0.05, 4, 0.6))]
    return vs, d + 0.1


@preset("rustle", "Cloth / leaves / paper rustling.", material="cloth|leaves|paper", intensity="0..1")
def rustle(c: Ctx):
    d, it = c.duration or 0.8, c.f("intensity", 0.5, 0.0, 1.0)
    hz = {"cloth": 3500, "leaves": 5500, "paper": 4500}.get(c.p("material", "cloth"), 4000)
    return [voice({"type": "granular", "rate": 40 + 260 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.008}, dur=d, gain=-12, filt={"mode": "bandpass", "cutoff_hz": hz, "q": 0.5},
                  auto={"gain_db": curve((0, -12), (d * 0.3, 0), (d, -20), shape="ease_in_out")})], d + 0.05
