"""Presets B: whooshes, UI, weather beds, tuned bells/stingers, sci-fi, water, fire, thunder."""
from __future__ import annotations

import math

from .presets_a import MODAL, NOISE
from .presets_core import Ctx, curve, note_hz, preset, voice, wide


@preset("whoosh", "Air movement past the listener; pair with a spatial trajectory for a flyby.", speed="0..1", tone="0..1 (dark..bright)")
def whoosh(c: Ctx):
    d = c.duration or (0.95 - 0.5 * c.f("speed", 0.5, 0, 1))
    tone = c.f("tone", 0.5, 0, 1)
    f0, f1 = 220 + 680 * tone, 1300 + 4400 * tone
    env = curve((0, -38), (d * 0.48, 0, "s_curve"), (d, -42, "ease_in_out"))
    return [
        # Deep air-pressure displacement core
        voice({"type": "turbulence", "center_hz": 240 + 180 * tone, "q": 1.1, "gust": 0.45, "amp": 1.0}, dur=d, gain=-6,
              filt={"mode": "lowpass", "cutoff_hz": 180 + 250 * tone, "q": 1.1},
              auto={"cutoff_hz": curve((0, 180 + 220 * tone), (d * 0.5, 650 + 650 * tone, "ease_in_out"), (d, 160 + 180 * tone)),
                    "gain_db": env}, send=-16),
        # High-velocity air shear sweep
        voice({"type": "turbulence", "center_hz": 900, "q": 1.4, "gust": 0.35, "amp": 0.9}, dur=d, gain=-7,
              filt={"mode": "bandpass", "cutoff_hz": f0, "q": 1.25},
              auto={"cutoff_hz": curve((0, f0), (d * 0.52, f1, "ease_in_out"), (d, f0 * 0.75)),
                    "gain_db": env}, send=-17),
    ], d + 0.06


@preset("ui", "UI feedback sounds from tuned resonators.", kind="tick|confirm|error|toggle|notify|swipe|hover", pitch="note")
def ui(c: Ctx):
    k = c.p("kind", "tick")
    f = c.pitch or 1318.5  # E6-ish warm default
    g = lambda hz, t0=0.0, t60=0.14, gain=-6, mat="glass", modes=5, bright=0.45: voice(
        {"type": "impulse", "amp": 1.0}, start=t0, dur=0.001, tail=t60, gain=gain,
        body=MODAL(mat, hz, t60, modes, bright), send=-20
    )
    if k == "tick":
        return [
            g(f * 1.4, t60=0.028, gain=-5, mat="plastic", modes=4, bright=0.5),
            g(f * 0.35, t60=0.025, gain=-11, mat="membrane", modes=3, bright=0.2),
            voice(NOISE(0.005, "white", 0.18), dur=0.01, gain=-18, filt={"mode": "highpass", "cutoff_hz": 4500}),
        ], 0.08
    if k == "hover":
        return [
            g(f * 1.6, t60=0.06, gain=-10, mat="glass", modes=4, bright=0.35),
            g(f * 1.608, 0.003, t60=0.065, gain=-15, mat="glass", modes=4, bright=0.3),
        ], 0.11
    if k == "toggle":
        return [
            g(f * 0.95, 0.0, t60=0.055, gain=-6, mat="plastic", modes=5, bright=0.5),
            g(f * 1.26, 0.048, t60=0.075, gain=-4, mat="glass", modes=5, bright=0.45),
        ], 0.16
    if k == "confirm":
        return [
            g(f, 0.0, t60=0.38, gain=-6, mat="glass", modes=6, bright=0.42),
            g(f * 1.5, 0.085, t60=0.55, gain=-4, mat="glass", modes=6, bright=0.45),
            g(f * 1.504, 0.088, t60=0.52, gain=-11, mat="bar", modes=4, bright=0.35),
        ], 0.72
    if k == "notify":
        return [
            g(f * r, 0.095 * i, 0.55, -6 - i * 0.6, "glass", 6, 0.42) for i, r in enumerate((1.0, 1.2599, 1.4983))
        ] + [g(f * 2.0, 0.21, 0.6, -12, "bar", 4, 0.35)], 0.92
    if k == "swipe":
        return whoosh(Ctx({"speed": 1.0, "tone": 0.85}, c.rng, duration=0.18))
    # error: warm damped descending interval + subtle low thud (no harsh raw square buzz)
    return [
        g(f * 0.45, 0.0, 0.18, -4, "bar", 6, 0.35),
        g(f * 0.45 * 0.749, 0.11, 0.28, -4, "bar", 6, 0.32),
        g(110.0, 0.0, 0.12, -10, "membrane", 4, 0.2),
        g(92.0, 0.11, 0.16, -9, "membrane", 4, 0.2),
    ], 0.55


@preset("rain", "Rain bed: Poisson drops excite a surface body, plus diffuse sheet noise.", surface="metal|glass|leaves|water|roof",
        intensity="0..1")
def rain(c: Ctx):
    d, it = c.duration or 6.0, c.f("intensity", 0.6, 0.0, 1.0)
    s = c.p("surface", "metal")
    rate = (75 + 620 * it) * 0.5  # wide() doubles the voices
    vs = []
    if s == "water":
        vs.append(voice({"type": "bubbles", "rate": rate * 0.14, "r_min_mm": 0.4, "r_max_mm": 3.4, "amp": 0.75}, dur=d, gain=-6, send=-14))
        vs.append(voice({"type": "granular", "rate": rate * 0.7, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.0025}, dur=d, gain=-18,
                        filt={"mode": "bandpass", "cutoff_hz": 3800, "q": 0.6}, send=-16))
    elif s in ("metal", "glass", "roof"):
        mat = {"metal": "metal", "glass": "glass", "roof": "plastic"}[s]
        hi_hz = {"metal": 1350, "glass": 2300, "roof": 780}[s]
        lo_hz = {"metal": 620, "glass": 1150, "roof": 360}[s]
        t60 = {"metal": 0.16, "glass": 0.12, "roof": 0.075}[s]
        # Steady medium raindrop patter
        vs.append(voice({"type": "granular", "rate": rate, "jitter": 1.0, "amp_var": 0.92, "grain_s": 0.0028}, dur=d, gain=-14,
                        body=MODAL(mat, hi_hz, t60, 9, 0.58), send=-14))
        # Sparse heavy foreground drops hitting lower resonant sheet modes
        vs.append(voice({"type": "granular", "rate": 14 + 55 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.004}, dur=d, gain=-12,
                        body=MODAL(mat, lo_hz, t60 * 1.35, 8, 0.45), send=-12))
    else:  # leaves
        vs.append(voice({"type": "granular", "rate": rate, "jitter": 1.0, "amp_var": 0.92, "grain_s": 0.003}, dur=d, gain=-17,
                        filt={"mode": "bandpass", "cutoff_hz": 4400, "q": 0.55}, send=-15))
        vs.append(voice({"type": "granular", "rate": 18 + 60 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.005}, dur=d, gain=-18,
                        filt={"mode": "bandpass", "cutoff_hz": 1800, "q": 0.7}, send=-16))
    # High-frequency fine rain spray / sheet wash
    vs.append(voice({"type": "turbulence", "center_hz": 5800, "q": 0.35, "gust": 0.18, "amp": 0.55}, dur=d, gain=-21 + 7 * it, send=-18))
    # Subtle low-mid distant rain body / shelter warmth
    vs.append(voice({"type": "turbulence", "center_hz": 480, "q": 0.6, "gust": 0.25, "amp": 0.4}, dur=d, gain=-25 + 6 * it, send=-20))
    return wide(vs), d + 0.1


@preset("wind", "Turbulent airflow bed with slow gusts.", strength="0..1")
def wind(c: Ctx):
    d, st = c.duration or 6.0, c.f("strength", 0.5, 0, 1)
    env1 = curve((0, -14), (d * 0.34, -5 * (1 - st), "ease_in_out"), (d * 0.68, -11, "ease_in_out"), (d, -16, "ease_in_out"))
    env2 = curve((0, -18), (d * 0.22, -12, "ease_in_out"), (d * 0.58, -4 * (1 - st), "ease_in_out"), (d, -18, "ease_in_out"))
    return wide([
        # Deep air-mass pressure bed
        voice({"type": "turbulence", "center_hz": 170 + 180 * st, "q": 1.3, "gust": 0.65, "amp": 0.9}, dur=d, gain=-9,
              auto={"gain_db": env1}, send=-16),
        # Whistling mid-high gust layer
        voice({"type": "turbulence", "center_hz": 440 + 560 * st, "q": 2.4, "gust": 0.75, "amp": 0.85}, dur=d, gain=-11,
              auto={"gain_db": env2}, send=-15),
    ]), d + 0.05


@preset("bell", "Tuned bell / struck bar from partial tables (hum, prime, tierce, quint, nominal).", pitch="note e.g. D3", timbre="bell|bar|glass")
def bell(c: Ctx):
    f = c.pitch or 293.66
    mat = c.p("timbre", "bell")
    t60 = {"bell": 7.2, "bar": 2.6, "glass": 2.1}.get(mat, 5.0) * c.jit(0.03)
    fund = f * (1.0 if mat != "bell" else 2.0)
    return [
        # Cast-metal primary modal body
        voice({"type": "impulse", "amp": 1.0}, dur=0.002, tail=t60, gain=-6,
              body=MODAL(mat, fund, t60, 12, 0.55), send=-9),
        # Subtle detuned twin modal bank (+2.8 cents) for authentic cast-bell acoustic beating
        voice({"type": "impulse", "amp": 0.65}, start=0.0005, dur=0.002, tail=t60 * 0.94, gain=-10,
              body=MODAL(mat, fund * 1.0016, t60 * 0.94, 10, 0.5), send=-9),
        # Clapper strike thump + metallic sheen
        voice({"type": "impulse", "amp": 0.8}, dur=0.002, tail=0.18, gain=-11,
              body=MODAL("membrane", max(70.0, f * 0.5), 0.14, 4, 0.25), send=-14),
        voice(NOISE(0.018, "pink", 0.35), dur=0.028, gain=-13,
              filt={"mode": "bandpass", "cutoff_hz": min(9000.0, f * 6.0), "q": 0.85}, send=-14),
    ], t60 + 0.06


@preset("stinger", "Micro-musical stinger: notes struck as a chord or arpeggio on a tuned resonator.", notes="list of notes e.g. [D3,F3,A3]",
        timbre="bell|bar|glass|pluck|pad", spread_s="arpeggio spacing", decay_s="ring time")
def stinger(c: Ctx):
    ns = c.notes or [note_hz(n) for n in c.p("notes", ["D3", "F3", "A3", "D4"])]
    sp, t60, tim = c.f("spread_s", 0.0, 0, 1), c.f("decay_s", 3.0, 0.2, 12), c.p("timbre", "bell")
    vs = []
    n_notes = min(len(ns), 12)
    for i, f in enumerate(ns[:12]):
        t0 = i * sp
        pan = -0.35 + (0.7 * i / max(1, n_notes - 1)) if n_notes > 1 else 0.0
        if tim == "pluck":
            vs.append(voice({"type": "noise_burst", "color": "pink", "decay_s": 0.009, "amp": 1.0}, start=t0, dur=0.015, tail=t60,
                            gain=-8, pan=pan, body={"type": "waveguide", "kind": "string", "hz": f, "t60_s": t60, "brightness": 0.55}, send=-10))
        elif tim == "pad":
            vs.append(voice({"type": "osc", "wave": "saw", "hz": f, "unison": 5, "detune_cents": 11, "amp": 0.32}, start=t0, dur=t60 * 0.72, tail=0.45,
                            gain=-14, pan=pan, filt={"mode": "lowpass", "cutoff_hz": 2000, "q": 0.9},
                            auto={"gain_db": curve((0, -40), (0.28, 0), (t60 * 0.72, -6, "ease_in_out"))}, send=-8))
        else:
            fund = f * (2.0 if tim == "bell" else 1.0)
            vs.append(voice({"type": "impulse"}, start=t0, dur=0.002, tail=t60, gain=-9 - i * 0.4, pan=pan,
                            body=MODAL(tim, fund, t60, 10, 0.52), send=-9))
            vs.append(voice({"type": "impulse", "amp": 0.45}, start=t0 + 0.0005, dur=0.002, tail=t60 * 0.9, gain=-15 - i * 0.4, pan=-pan * 0.5,
                            body=MODAL(tim, fund * 1.0018, t60 * 0.9, 8, 0.48), send=-9))
    return vs, t60 + sp * len(ns) + 0.1


@preset("riser", "Sci-fi / trailer riser: detuned saw stack + rising noise band.", octaves="1..4")
def riser(c: Ctx):
    d, oc = c.duration or 3.0, c.f("octaves", 2.5, 1, 4)
    f0 = c.pitch or 110.0
    return [
        # Detuned supersaw tension stack
        voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 6, "detune_cents": 18, "amp": 0.45}, dur=d, gain=-10,
              filt={"mode": "lowpass", "cutoff_hz": 550, "q": 1.3},
              auto={"pitch_st": curve((0, 0), (d, 12 * oc, "exponential")),
                    "cutoff_hz": curve((0, 450), (d, 9500, "exponential")),
                    "gain_db": curve((0, -36), (d * 0.92, 0, "exponential"), (d, -52))}, send=-11),
        # Sub-octave foundation swell
        voice({"type": "osc", "wave": "sine", "hz": max(32.0, f0 * 0.5), "amp": 0.7}, dur=d, gain=-13,
              auto={"pitch_st": curve((0, 0), (d, 12 * min(oc, 2.0), "exponential")),
                    "gain_db": curve((0, -32), (d * 0.9, -2, "exponential"), (d, -50))}, send=-20),
        # Rising air-shear noise band
        voice({"type": "turbulence", "center_hz": 1600, "q": 0.85, "gust": 0.25, "amp": 0.85}, dur=d, gain=-11,
              filt={"mode": "bandpass", "cutoff_hz": 750, "q": 0.95},
              auto={"cutoff_hz": curve((0, 450), (d, 11500, "exponential")),
                    "gain_db": curve((0, -40), (d * 0.92, -1, "exponential"), (d, -55))}, send=-14),
    ], d + 0.1


@preset("sub_drop", "Cinematic sub drop / 808-style fall with transient.", start_hz="40..200", end_hz="20..60")
def sub_drop(c: Ctx):
    d = c.duration or 1.6
    a, b = c.f("start_hz", 115, 40, 200), c.f("end_hz", 32, 20, 60)
    st = 12 * math.log2(a / b)
    return [
        # Deep sine sub fall
        voice({"type": "osc", "wave": "sine", "hz": b, "amp": 1.0}, dur=d, gain=-3,
              auto={"pitch_st": curve((0, st), (d * 0.68, 0, "exponential")),
                    "gain_db": curve((0, 0), (d * 0.42, -3), (d, -52, "ease_in_out"))}, send=-24),
        # Warm 2nd-harmonic overtone so the drop translates on small speakers
        voice({"type": "osc", "wave": "triangle", "hz": b * 2.0, "amp": 0.45}, dur=d * 0.75, gain=-12,
              filt={"mode": "lowpass", "cutoff_hz": 240, "q": 0.7},
              auto={"pitch_st": curve((0, st), (d * 0.65, 0, "exponential")),
                    "gain_db": curve((0, -2), (d * 0.75, -48, "exponential"))}, send=-22),
        # Impact transient punch
        voice(NOISE(0.075, "brown", 1.0), dur=0.095, gain=-7, filt={"mode": "lowpass", "cutoff_hz": 720, "q": 0.8}, send=-18),
    ], d + 0.05


@preset("zap", "Sci-fi laser / energy zap (FM pitch fall).", pitch="Hz start")
def zap(c: Ctx):
    f = c.pitch or 2400.0
    d = c.duration or 0.35
    return [
        voice({"type": "osc", "wave": "fm", "hz": f, "fm_ratio": 2.01, "fm_depth": 3.2, "amp": 0.75}, dur=d, gain=-7,
              auto={"pitch_st": curve((0, 0), (d, -32, "exponential")), "gain_db": curve((0, 0), (d, -42, "exponential"))}, send=-13),
        voice({"type": "impulse", "amp": 0.8}, dur=0.002, tail=0.08, gain=-11,
              body=MODAL("membrane", 120, 0.07, 4, 0.3), send=-18),
        voice(NOISE(0.022, "white", 0.45), dur=0.032, gain=-13, filt={"mode": "highpass", "cutoff_hz": 3800}, send=-16),
    ], d + 0.05


@preset("explosion", "Blast: noise burst with falling low-pass, sub boom and debris scatter.", size="0.3..3")
def explosion(c: Ctx):
    s = c.f("size", 1.0, 0.3, 3.0)
    d = 1.3 * s
    return [
        # Supersonic initial shockwave crack
        voice(NOISE(0.025, "white", 1.0), start=0.0, dur=0.035, gain=-4,
              filt={"mode": "bandpass", "cutoff_hz": 2200, "q": 0.6}, send=-10),
        # Main rolling low-pass blast roar
        voice(NOISE(d, "brown", 1.0, 0.003), start=0.004, dur=d, gain=-3,
              filt={"mode": "lowpass", "cutoff_hz": 6500, "q": 0.85},
              auto={"cutoff_hz": curve((0, 6500), (d * 0.25, 1100, "exponential"), (d, 140, "exponential"))}, send=-7),
        # Sub-bass shockwave boom
        voice({"type": "osc", "wave": "sine", "hz": 34, "amp": 1.0}, dur=d * 0.82, gain=-2,
              auto={"pitch_st": curve((0, 16), (0.38 * s, 0, "exponential")),
                    "gain_db": curve((0, 0), (d * 0.82, -52, "exponential"))}, send=-18),
        # Delayed falling debris scatter
        voice({"type": "granular", "rate": 135, "jitter": 1.0, "amp_var": 0.92, "grain_s": 0.009}, start=0.09, dur=d * 1.25, gain=-14,
              body=MODAL("stone", 950, 0.04, 6, 0.5),
              auto={"gain_db": curve((0, -4), (0.15, 0), (d * 1.25, -42, "exponential"))}, send=-12),
    ], d * 1.35 + 0.1


@preset("water", "Water: drip, splash, bubbling, boil.", kind="drip|splash|bubbling|boil", size="bubble size scale")
def water(c: Ctx):
    k, sz = c.p("kind", "drip"), c.f("size", 1.0, 0.3, 3)
    d = c.duration or {"drip": 0.45, "splash": 0.95, "bubbling": 3.0, "boil": 4.0}.get(k, 1.0)
    rate = {"drip": 2.4, "splash": 75.0, "bubbling": 16.0, "boil": 48.0}.get(k, 5.0)
    vs = [voice({"type": "bubbles", "rate": rate if k != "splash" else curve((0, 175), (d, 6, "exponential")),
                 "r_min_mm": 0.45 * sz, "r_max_mm": 3.8 * sz, "amp": 0.85}, dur=d, gain=-5, send=-13)]
    if k == "splash":
        vs.append(voice(NOISE(0.14, "pink", 0.9, 0.004), dur=0.18, gain=-7,
                        filt={"mode": "bandpass", "cutoff_hz": 2400, "q": 0.55}, send=-14))
        vs.append(voice({"type": "turbulence", "center_hz": 3800, "q": 0.6, "gust": 0.3, "amp": 0.5}, start=0.02, dur=d * 0.8, gain=-15,
                        auto={"gain_db": curve((0, 0), (d * 0.8, -36, "exponential"))}, send=-16))
    if k == "boil":
        vs.append(voice({"type": "turbulence", "center_hz": 520, "q": 0.75, "gust": 0.5, "amp": 0.45}, dur=d, gain=-16, send=-18))
    return vs, d + 0.1


@preset("fire", "Fire: roar + crackle impacts of burning wood.", intensity="0..1")
def fire(c: Ctx):
    d, it = c.duration or 5.0, c.f("intensity", 0.5, 0, 1)
    return wide([
        # Warm flame roar
        voice({"type": "turbulence", "center_hz": 200 + 80 * it, "q": 0.85, "gust": 0.82, "amp": 0.8}, dur=d, gain=-11, send=-18),
        # Soft mid-high ember hiss
        voice({"type": "turbulence", "center_hz": 2400, "q": 0.6, "gust": 0.5, "amp": 0.35}, dur=d, gain=-22 + 5 * it, send=-20),
        # Sharp burning wood pops & crackles
        voice({"type": "granular", "rate": 7 + 42 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.002}, dur=d, gain=-11,
              body=MODAL("wood", 1650, 0.045, 7, 0.82), send=-19),
        voice({"type": "granular", "rate": 4 + 22 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.0015}, dur=d, gain=-14,
              filt={"mode": "highpass", "cutoff_hz": 4200, "q": 0.7}, send=-20),
    ]), d + 0.1


@preset("thunder", "Distant thunder: slow brown-noise rumble with rolling envelope.", distance_m="50..3000")
def thunder(c: Ctx):
    d = c.duration or 5.2
    dist = c.f("distance_m", 450.0, 50.0, 3000.0)
    near = max(0.0, min(1.0, 1.0 - (dist - 50.0) / 1400.0))
    vs = [
        # Deep rolling thunder rumble
        voice(NOISE(d * 1.2, "brown", 1.0, 0.2), dur=d, gain=-3,
              filt={"mode": "lowpass", "cutoff_hz": 260 + 480 * near, "q": 0.75},
              auto={"gain_db": curve((0, -18), (0.35, 0), (1.15, -8), (1.85, -1, "ease_in_out"), (2.9, -11), (d, -46, "exponential")),
                    "cutoff_hz": curve((0, 340 + 550 * near), (d, 85, "exponential"))}, send=-5),
    ]
    if near > 0.2:
        # Closer lightning crack before the roll
        vs.append(voice(NOISE(0.14, "pink", 0.9, 0.002), start=0.0, dur=0.18, gain=-10 + 6 * near,
                        filt={"mode": "bandpass", "cutoff_hz": 900 + 1800 * near, "q": 0.65}, send=-7))
    return vs, d + 0.2


@preset("pluck", "Plucked string or blown pipe via digital waveguide.", kind="string|pipe", pitch="note")
def pluck(c: Ctx):
    f = c.pitch or 220.0
    k = c.p("kind", "string")
    t60 = c.f("decay_s", 2.6, 0.1, 10)
    bright = c.f("brightness", 0.55, 0, 1)
    body = {"type": "waveguide", "kind": k, "hz": f, "t60_s": t60, "brightness": bright}
    exc = {"type": "noise_burst", "color": "pink", "decay_s": 0.009, "amp": 1.0} if k == "string" else {
        "type": "noise_burst", "color": "pink", "attack_s": 0.025, "decay_s": 0.28, "amp": 0.55
    }
    vs = [voice(exc, dur=0.018 if k == "string" else 0.32, tail=t60, gain=-8, body=body, send=-10)]
    if k == "string":
        # Subtle wooden soundboard resonance for realistic acoustic pluck
        vs.append(voice({"type": "impulse", "amp": 0.45}, dur=0.002, tail=0.22, gain=-17,
                        body=MODAL("wood", max(110.0, min(320.0, f * 0.85)), 0.18, 6, 0.35), send=-14))
    return vs, t60 + 0.3
