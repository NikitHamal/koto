"""Presets A: impacts, footsteps, doors, scrapes, mechanical foley, rustle."""
from __future__ import annotations

from .presets_core import Ctx, curve, preset, voice

NOISE = lambda decay, color="white", amp=1.0, attack=0.0: {
    "type": "noise_burst", "color": color, "decay_s": decay, "attack_s": attack, "amp": amp
}
MODAL = lambda mat, hz, t60, modes=10, bright=0.5: {
    "type": "modal", "material": mat, "hz": hz, "t60_s": t60, "modes": modes, "brightness": bright
}


@preset("impact", "Struck object: physical exciter + material modal body.",
        material="metal|glass|wood|stone|plastic|membrane|bar|bell", size="0.1..3 (bigger = lower, longer ring)",
        hardness="0..1 (brightness of strike)")
def impact(c: Ctx):
    mat = c.p("material", "metal")
    size = c.f("size", 1.0, 0.1, 3.0)
    hard = c.f("hardness", 0.6, 0.0, 1.0)
    base = {"metal": 480, "glass": 1350, "wood": 290, "stone": 230, "plastic": 410, "membrane": 105, "bar": 620, "bell": 390}.get(mat, 480)
    t60 = {"metal": 1.65, "glass": 1.05, "wood": 0.24, "stone": 0.14, "plastic": 0.11, "membrane": 0.38, "bar": 1.85, "bell": 4.2}.get(mat, 0.5)
    hz = (c.pitch or base) / (size ** 0.72) * c.jit(0.04)
    t60 = t60 * (size ** 0.52) * c.jit(0.05)
    sub_hz = max(48.0, min(140.0, hz * 0.28))
    vs = [
        # Structural body thud
        voice({"type": "impulse", "amp": 0.9}, dur=0.002, tail=min(0.28, t60 * 0.6 + 0.08), gain=-7 + 2 * (1 - hard),
              body=MODAL("membrane", sub_hz, 0.14 * size ** 0.4, 5, 0.25), send=-14),
        # Primary material modal resonance
        voice({"type": "impulse", "amp": 1.0}, dur=0.002, tail=t60, gain=-5,
              body=MODAL(mat, hz, t60, 14, 0.25 + 0.7 * hard), send=-11),
        # Contact transient slap / surface crack
        voice(NOISE(0.004 + 0.014 * (1 - hard), "pink" if hard < 0.5 else "white", 0.55 * hard + 0.18),
              dur=0.032, gain=-10,
              filt={"mode": "bandpass", "cutoff_hz": 1200 + 4200 * hard, "q": 0.75}, send=-17),
    ]
    if mat in ("metal", "glass", "bell", "bar"):
        # Slight detuned secondary modal layer for realistic acoustic beating
        vs.append(voice({"type": "impulse", "amp": 0.45}, start=0.0004, dur=0.002, tail=t60 * 0.9, gain=-12,
                        body=MODAL(mat, hz * 1.0035, t60 * 0.88, 10, 0.35 + 0.6 * hard), send=-11))
    return vs, t60 + 0.08


@preset("footstep", "Single footstep; heel-toe two-stage contact.", surface="concrete|wood|gravel|grass|snow|metal|tile",
        weight="0.3..2 (body mass)")
def footstep(c: Ctx):
    s, w = c.p("surface", "concrete"), c.f("weight", 1.0, 0.3, 2.0)
    j = c.jit(0.07)
    thump = {"concrete": ("stone", 165, 0.085), "wood": ("wood", 130, 0.16), "tile": ("glass", 290, 0.09), "metal": ("metal", 215, 0.28)}.get(s)
    vs = []
    # Heel at 0.0s, toe roll at ~0.078s (scaled by body weight)
    toe_t = 0.078 / (w ** 0.28)
    for k, (t0, g) in enumerate([(0.0, 0.0), (toe_t, -4.5)]):
        if thump:
            mat, hz, ring = thump
            # Deep floor/sole weight thump (gives footsteps real physical mass)
            vs.append(voice({"type": "impulse", "amp": 1.0}, start=t0, dur=0.002, tail=0.14,
                            gain=g - 3 + 2.5 * (w - 1),
                            body=MODAL("membrane", (72 if k == 0 else 88) * j / (w ** 0.22), 0.09, 5, 0.22), send=-14))
            # Surface resonance
            vs.append(voice({"type": "impulse", "amp": 0.9}, start=t0 + 0.001, dur=0.002, tail=ring + 0.05,
                            gain=g - (8 if s == "metal" else 5),
                            body=MODAL(mat, hz * j * (1.22 if k else 1.0) / (w ** 0.25), ring, 9, 0.38 if s == "wood" else 0.48), send=-13))
            # Sole grit / leather scuff transient
            vs.append(voice(NOISE(0.024 if k == 0 else 0.032, "pink", 0.45, 0.003), start=t0, dur=0.055,
                            gain=g - 9, filt={"mode": "bandpass", "cutoff_hz": (1600 if s == "wood" else 2400) * j, "q": 0.75}, send=-18))
            if s in ("concrete", "tile"):
                vs.append(voice({"type": "granular", "rate": 420, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.003},
                                start=t0 + 0.004, dur=0.045, gain=g - 19,
                                filt={"mode": "bandpass", "cutoff_hz": 3600 * j, "q": 0.9}, send=-20))
        elif s == "gravel":
            # Weight thud underneath the loose stones
            vs.append(voice({"type": "impulse", "amp": 0.8}, start=t0, dur=0.002, tail=0.1, gain=g - 7 + 2 * (w - 1),
                            body=MODAL("membrane", 82 * j, 0.08, 4, 0.2), send=-16))
            # Coarse pebble shift + fine stone scatter
            vs.append(voice({"type": "granular", "rate": 480, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.007}, start=t0, dur=0.13,
                            gain=g - 11, body=MODAL("stone", 1350 * j, 0.035, 6, 0.55),
                            auto={"gain_db": curve((0, -8), (0.028, 0), (0.13, -34), shape="exponential")}, send=-16))
            vs.append(voice({"type": "granular", "rate": 950, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.0035}, start=t0 + 0.006, dur=0.12,
                            gain=g - 14, filt={"mode": "bandpass", "cutoff_hz": 3800 * j, "q": 0.65},
                            auto={"gain_db": curve((0, -6), (0.03, 0), (0.12, -32), shape="exponential")}, send=-18))
        else:  # grass / snow: soft filtered noise crunch + granular detail
            hz = 1900 if s == "snow" else 1050
            vs.append(voice(NOISE(0.068, "pink", 0.85, 0.008), start=t0, dur=0.13, gain=g - 7,
                            filt={"mode": "bandpass", "cutoff_hz": hz * j, "q": 0.55}, send=-18))
            if s == "snow":
                vs.append(voice({"type": "granular", "rate": 720, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.003},
                                start=t0, dur=0.13, gain=g - 14, filt={"mode": "highpass", "cutoff_hz": 3800, "q": 0.7}, send=-20))
            else:
                vs.append(voice({"type": "granular", "rate": 240, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.005},
                                start=t0 + 0.01, dur=0.12, gain=g - 18, filt={"mode": "bandpass", "cutoff_hz": 4400 * j, "q": 0.7}, send=-20))
    if s in ("grass", "snow"):
        # Sole loading between heel and toe: a muffled compaction pulse
        # that darkens as the substrate compresses under the foot.
        load = w ** 0.3
        span = 0.095 / load
        center = (480 if s == "snow" else 330) * j / load
        vs.append(voice(NOISE(0.045, "pink", 0.8, 0.012), start=0.018 / load,
                        dur=span, gain=-14 + 6 * (w - 1), send=-22,
                        filt={"mode": "bandpass", "cutoff_hz": center, "q": 0.85},
                        auto={"cutoff_hz": curve((0, center), (span, center * 0.45)),
                              "gain_db": curve((0, -12), (span * 0.35, 0), (span, -60))}))
    return vs, 0.36


@preset("door", "Door: slam, close, creak, knock.", action="slam|close|creak|knock", wood="true|false (wooden vs metal)")
def door(c: Ctx):
    a = c.p("action", "slam")
    mat = "wood" if c.p("wood", True) else "metal"
    if a == "creak":
        d = c.duration or 1.2
        hz = (c.pitch or 290) * c.jit(0.05)
        vel = curve((0, 0.08), (d * 0.28, 0.75, "ease_in_out"), (d * 0.55, 0.95, "ease_in_out"), (d * 0.82, 0.45), (d, 0.1))
        return [
            # Wooden door body resonance
            voice({"type": "friction", "velocity": vel, "pressure": 0.72, "roughness": 0.62, "grain_hz": 52, "amp": 0.85},
                  dur=d, tail=0.3, gain=-9, body=MODAL(mat, hz, 0.32, 8, 0.52), send=-14),
            # Metal hinge squeak overtone
            voice({"type": "friction", "velocity": vel, "pressure": 0.55, "roughness": 0.45, "grain_hz": 125, "amp": 0.45},
                  dur=d, tail=0.22, gain=-17, body=MODAL("metal", hz * 3.1, 0.16, 6, 0.7), send=-16),
        ], d + 0.32
    if a == "knock":
        vs = []
        for k in range(3):
            t0 = 0.145 * k + (0.015 if k == 2 else 0.0)
            g = -4 - 1.5 * k
            vs.append(voice({"type": "impulse", "amp": 1.0}, start=t0, dur=0.002, tail=0.24, gain=g,
                            body=MODAL("wood", 175 * c.jit(0.03), 0.22, 9, 0.48), send=-12))
            vs.append(voice({"type": "impulse", "amp": 0.75}, start=t0, dur=0.002, tail=0.14, gain=g - 4,
                            body=MODAL("membrane", 88 * c.jit(0.04), 0.11, 5, 0.25), send=-14))
            vs.append(voice(NOISE(0.012, "pink", 0.35), start=t0, dur=0.022, gain=g - 11,
                            filt={"mode": "bandpass", "cutoff_hz": 1400, "q": 0.9}, send=-16))
        return vs, 0.72
    big = a == "slam"
    hit = 0.042 if big else 0.025
    vs = [
        # Pre-impact air displacement whoosh as door swings shut
        voice({"type": "turbulence", "center_hz": 260, "q": 0.9, "gust": 0.3, "amp": 0.7},
              start=0.0, dur=hit + 0.015, gain=-14 if big else -22,
              filt={"mode": "lowpass", "cutoff_hz": 550, "q": 0.7},
              auto={"gain_db": curve((0, -24), (hit, 0, "exponential"), (hit + 0.015, -36))}, send=-18),
        # Heavy frame sub-impact
        voice({"type": "impulse", "amp": 1.0}, start=hit, dur=0.002, tail=0.85 if big else 0.42, gain=-3 if big else -7,
              body=MODAL("membrane" if mat == "wood" else "metal", 58 * c.jit(0.05), 0.65 if big else 0.3, 9, 0.38), send=-8),
        # Low-end air/wood punch
        voice(NOISE(0.065 if big else 0.04, "brown", 1.0, 0.002), start=hit, dur=0.11, gain=-5 if big else -13,
              filt={"mode": "lowpass", "cutoff_hz": 850 if big else 650, "q": 0.75}, send=-11),
        # Door panel mid-body clap
        voice({"type": "impulse", "amp": 0.95}, start=hit + 0.003, dur=0.002, tail=0.32, gain=-8 if big else -11,
              body=MODAL(mat, 215 * c.jit(0.04), 0.24, 9, 0.72), send=-10),
        # Crisp metal latch bolt snap
        voice({"type": "impulse", "amp": 0.8}, start=hit + 0.007, dur=0.001, tail=0.09, gain=-12 if big else -10,
              body=MODAL("metal", 1850 * c.jit(0.05), 0.065, 6, 0.78), send=-16),
    ]
    if big:  # frame & hardware rattle after slam
        vs.append(voice({"type": "granular", "rate": 85, "jitter": 1.0, "amp_var": 0.85, "grain_s": 0.0045},
                        start=hit + 0.028, dur=0.19, gain=-20, body=MODAL("metal", 2200, 0.08, 5, 0.68),
                        auto={"gain_db": curve((0, 0), (0.19, -28, "exponential"))}, send=-16))
    return vs, 1.15 if big else 0.62


@preset("scrape", "Friction scrape of an object across a surface.", material="metal|glass|wood|stone|plastic", pressure="0..1",
        speed="0..2")
def scrape(c: Ctx):
    d = c.duration or 0.9
    sp, pr = c.f("speed", 1.0, 0.05, 2.0), c.f("pressure", 0.6, 0.0, 1.0)
    mat = c.p("material", "metal")
    hz = (c.pitch or {"metal": 1150, "glass": 2050, "wood": 460, "stone": 680, "plastic": 880}.get(mat, 900)) * c.jit(0.05)
    vel = curve((0, 0.0), (d * 0.18, sp), (d * 0.82, sp * 0.85), (d, 0.0), shape="ease_in_out")
    return [
        voice({"type": "friction", "velocity": vel, "pressure": pr, "roughness": 0.68, "grain_hz": 380, "amp": 0.55},
              dur=d, tail=0.25, gain=-12, body=MODAL(mat, hz, 0.16, 9, 0.6), send=-16),
        voice({"type": "granular", "rate": 140 + 280 * sp, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.003},
              dur=d, gain=-21 + 4 * pr, filt={"mode": "bandpass", "cutoff_hz": hz * 2.2, "q": 0.9},
              auto={"gain_db": curve((0, -18), (d * 0.2, 0), (d * 0.85, -3), (d, -26))}, send=-18),
    ], d + 0.25


@preset("mechanical", "Foley machinery.", kind="click|latch|servo|motor|gear|switch")
def mechanical(c: Ctx):
    k = c.p("kind", "click")
    d = c.duration or 0.6
    if k in ("click", "switch", "latch"):
        n = 2 if k != "latch" else 3
        vs = []
        for i in range(n):
            t0 = 0.022 * i * (1 + (k == "latch"))
            vs.append(voice({"type": "impulse"}, start=t0, dur=0.001, tail=0.075, gain=-4 - 3 * i,
                            body=MODAL("plastic" if k != "latch" else "metal", (1750 if k == "click" else 980) * c.jit(0.04) * (1.22 if i else 1), 0.048, 7, 0.78), send=-19))
            vs.append(voice({"type": "impulse", "amp": 0.6}, start=t0, dur=0.001, tail=0.05, gain=-11 - 2 * i,
                            body=MODAL("membrane", 220 * c.jit(0.05), 0.04, 4, 0.3), send=-20))
        return vs, 0.3
    if k == "servo":
        f0 = (c.pitch or 360) * c.jit(0.03)
        pit = curve((0, 0), (0.09, 7, "s_curve"), (d * 0.78, 7), (d, 1, "ease_in_out"))
        env = curve((0, -30), (0.05, 0), (d * 0.85, -2), (d, -42), shape="exponential")
        return [
            voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 3, "detune_cents": 7, "amp": 0.5}, dur=d, gain=-11,
                  filt={"mode": "bandpass", "cutoff_hz": f0 * 2.8, "q": 2.4}, auto={"pitch_st": pit, "gain_db": env}, send=-18),
            voice({"type": "granular", "rate": f0 * 0.5, "jitter": 0.12, "grain_s": 0.002}, dur=d, gain=-21,
                  body=MODAL("metal", 2100, 0.03, 5, 0.65), auto={"gain_db": env}, send=-20),
            voice(NOISE(d, "pink", 0.2), dur=d, gain=-21, filt={"mode": "highpass", "cutoff_hz": 2800, "q": 0.7}),
        ], d + 0.05
    f0 = (c.pitch or (62 if k == "motor" else 135)) * c.jit(0.03)
    env = curve((0, -18), (0.08, 0, "ease_in_out"), (d * 0.9, 0), (d, -26, "ease_in_out"))
    vs = [
        voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 3, "detune_cents": 11, "amp": 0.55}, dur=d, gain=-10,
              filt={"mode": "lowpass", "cutoff_hz": 850, "q": 1.3}, auto={"gain_db": env}, send=-18),
        voice({"type": "osc", "wave": "triangle", "hz": f0 * 2.0, "unison": 2, "detune_cents": 6, "amp": 0.35}, dur=d, gain=-15,
              filt={"mode": "bandpass", "cutoff_hz": f0 * 5, "q": 1.8}, auto={"gain_db": env}, send=-18),
        voice({"type": "granular", "rate": f0 * 2, "jitter": 0.12, "grain_s": 0.0025}, dur=d, gain=-22,
              body=MODAL("metal", 1750, 0.05, 5, 0.6), auto={"gain_db": env}, send=-20),
        voice({"type": "turbulence", "center_hz": 420, "q": 0.9, "gust": 0.25, "amp": 0.35}, dur=d, gain=-20,
              auto={"gain_db": env}, send=-20),
    ]
    return vs, d + 0.1


@preset("rustle", "Cloth / leaves / paper rustling.", material="cloth|leaves|paper", intensity="0..1")
def rustle(c: Ctx):
    d, it = c.duration or 0.8, c.f("intensity", 0.5, 0.0, 1.0)
    mat = c.p("material", "cloth")
    hz = {"cloth": 2800, "leaves": 4800, "paper": 3900}.get(mat, 3500)
    env = curve((0, -16), (d * 0.28, 0), (d * 0.72, -3), (d, -24), shape="ease_in_out")
    return [
        voice({"type": "granular", "rate": 45 + 240 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.009}, dur=d, gain=-11,
              filt={"mode": "bandpass", "cutoff_hz": hz, "q": 0.55}, auto={"gain_db": env}, send=-18),
        voice({"type": "turbulence", "center_hz": hz * 0.45, "q": 0.8, "gust": 0.65, "amp": 0.45}, dur=d, gain=-18 + 4 * it,
              auto={"gain_db": env}, send=-20),
    ], d + 0.05
