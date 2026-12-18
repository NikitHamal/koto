"""Presets B: whooshes, UI, weather beds, tuned bells/stingers, sci-fi, water, fire, thunder."""
from __future__ import annotations

from .presets_a import MODAL, NOISE
from .presets_core import Ctx, curve, note_hz, preset, voice, wide


@preset("whoosh", "Air movement past the listener; pair with a spatial trajectory for a flyby.", speed="0..1", tone="0..1 (dark..bright)")
def whoosh(c: Ctx):
    d = c.duration or (0.9 - 0.5 * c.f("speed", 0.5, 0, 1))
    tone = c.f("tone", 0.5, 0, 1)
    f0, f1 = 300 + 900 * tone, 1400 + 4500 * tone
    return [voice({"type": "turbulence", "center_hz": 800, "q": 1.6, "gust": 0.4, "amp": 1.0}, dur=d, gain=-6,
                  filt={"mode": "bandpass", "cutoff_hz": f0, "q": 1.4},
                  auto={"cutoff_hz": curve((0, f0), (d * 0.55, f1, "ease_in_out"), (d, f0 * 0.8)),
                        "gain_db": curve((0, -40), (d * 0.5, 0, "s_curve"), (d, -45, "ease_in_out"))}, send=-18)], d + 0.05


@preset("ui", "UI feedback sounds from tuned resonators.", kind="tick|confirm|error|toggle|notify|swipe|hover", pitch="note")
def ui(c: Ctx):
    k = c.p("kind", "tick")
    f = c.pitch or 1568.0
    g = lambda hz, t0=0.0, t60=0.12, gain=-6, mat="glass": voice({"type": "impulse"}, start=t0, dur=0.001, tail=t60, gain=gain, body=MODAL(mat, hz, t60, 4, 0.5), send=-22)
    if k == "tick":
        return [g(f * 1.5, t60=0.03, mat="plastic"), voice(NOISE(0.006, "white", 0.2), dur=0.01, gain=-18, filt={"mode": "highpass", "cutoff_hz": 5000})], 0.08
    if k == "hover":
        return [g(f * 2, t60=0.05, gain=-12)], 0.1
    if k == "toggle":
        return [g(f, t60=0.05, mat="plastic"), g(f * 1.335, 0.05, 0.06, -4, "plastic")], 0.15
    if k == "confirm":
        return [g(f, t60=0.35), g(f * 1.5, 0.09, 0.5, -4)], 0.7
    if k == "notify":
        return [g(f * r, 0.1 * i, 0.5, -6 - i) for i, r in enumerate((1.0, 1.26, 1.5))], 0.9
    if k == "swipe":
        return whoosh(Ctx({"speed": 1.0, "tone": 0.9}, c.rng, duration=0.18))
    return [g(f * 0.5, 0.0, 0.2, -4, "bar"), g(f * 0.5 * 0.7071, 0.11, 0.3, -4, "bar"),
            voice({"type": "osc", "wave": "square", "hz": f * 0.25, "amp": 0.3}, dur=0.2, gain=-20, filt={"mode": "lowpass", "cutoff_hz": 900})], 0.55


@preset("rain", "Rain bed: Poisson drops excite a surface body, plus diffuse sheet noise.", surface="metal|glass|leaves|water|roof",
        intensity="0..1")
def rain(c: Ctx):
    d, it = c.duration or 6.0, c.f("intensity", 0.6, 0.0, 1.0)
    s = c.p("surface", "metal")
    rate = (80 + 700 * it) * 0.5  # wide() doubles the voices
    body = {"metal": MODAL("metal", 1100, 0.18, 10, 0.6), "glass": MODAL("glass", 2200, 0.14, 8, 0.6), "roof": MODAL("plastic", 700, 0.08, 6, 0.5), "leaves": None, "water": None}[s]
    vs = []
    if s == "water":
        vs.append(voice({"type": "bubbles", "rate": rate * 0.12, "r_min_mm": 0.4, "r_max_mm": 3.5, "amp": 0.7}, dur=d, gain=-6))
    else:
        vs.append(voice({"type": "granular", "rate": rate, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.003}, dur=d, gain=-14 if body else -20, body=body,
                        filt=None if body else {"mode": "bandpass", "cutoff_hz": 4500, "q": 0.5}, send=-14))
    vs.append(voice({"type": "turbulence", "center_hz": 6500, "q": 0.35, "gust": 0.2, "amp": 0.5}, dur=d, gain=-24 + 8 * it, send=-20))
    return wide(vs), d + 0.1


@preset("wind", "Turbulent airflow bed with slow gusts.", strength="0..1")
def wind(c: Ctx):
    d, st = c.duration or 6.0, c.f("strength", 0.5, 0, 1)
    return wide([voice({"type": "turbulence", "center_hz": 380 + 500 * st, "q": 2.2, "gust": 0.7, "amp": 1.0}, dur=d, gain=-8,
                  auto={"gain_db": curve((0, -14), (d * 0.35, 0 - 6 * (1 - st), "ease_in_out"), (d * 0.7, -10, "ease_in_out"), (d, -16, "ease_in_out"))}, send=-16)]), d + 0.05


@preset("bell", "Tuned bell / struck bar from partial tables (hum, prime, tierce, quint, nominal).", pitch="note e.g. D3", timbre="bell|bar|glass")
def bell(c: Ctx):
    f = c.pitch or 293.66
    mat = c.p("timbre", "bell")
    t60 = {"bell": 7.0, "bar": 2.5, "glass": 2.0}.get(mat, 5.0) * c.jit(0.03)
    return [voice({"type": "impulse", "amp": 1.0}, dur=0.002, tail=t60, gain=-6, body=MODAL(mat, f * (1.0 if mat != "bell" else 2.0), t60, 10, 0.55), send=-9),
            voice(NOISE(0.02, "pink", 0.3), dur=0.03, gain=-14, filt={"mode": "bandpass", "cutoff_hz": f * 5, "q": 0.8}, send=-14)], t60 + 0.05


@preset("stinger", "Micro-musical stinger: notes struck as a chord or arpeggio on a tuned resonator.", notes="list of notes e.g. [D3,F3,A3]",
        timbre="bell|bar|glass|pluck|pad", spread_s="arpeggio spacing", decay_s="ring time")
def stinger(c: Ctx):
    ns = c.notes or [note_hz(n) for n in c.p("notes", ["D3", "F3", "A3", "D4"])]
    sp, t60, tim = c.f("spread_s", 0.0, 0, 1), c.f("decay_s", 3.0, 0.2, 12), c.p("timbre", "bell")
    vs = []
    for i, f in enumerate(ns[:12]):
        t0 = i * sp
        if tim == "pluck":
            vs.append(voice({"type": "impulse", "amp": 1.0}, start=t0, dur=0.01, tail=t60, gain=-8, body={"type": "waveguide", "kind": "string", "hz": f, "t60_s": t60, "brightness": 0.5}, send=-10))
        elif tim == "pad":
            vs.append(voice({"type": "osc", "wave": "saw", "hz": f, "unison": 4, "detune_cents": 9, "amp": 0.3}, start=t0, dur=t60 * 0.7, tail=0.4, gain=-14, filt={"mode": "lowpass", "cutoff_hz": 2200, "q": 0.9},
                            auto={"gain_db": curve((0, -40), (0.25, 0), (t60 * 0.7, -6, "ease_in_out"))}, send=-9))
        else:
            vs.append(voice({"type": "impulse"}, start=t0, dur=0.002, tail=t60, gain=-9 - i * 0.5, body=MODAL(tim, f * (2.0 if tim == "bell" else 1.0), t60, 9, 0.5), send=-9))
    return vs, t60 + sp * len(ns) + 0.1


@preset("riser", "Sci-fi / trailer riser: detuned saw stack + rising noise band.", octaves="1..4", )
def riser(c: Ctx):
    d, oc = c.duration or 3.0, c.f("octaves", 2.5, 1, 4)
    f0 = c.pitch or 110.0
    return [voice({"type": "osc", "wave": "saw", "hz": f0, "unison": 6, "detune_cents": 16, "amp": 0.45}, dur=d, gain=-10,
                  filt={"mode": "lowpass", "cutoff_hz": 600, "q": 1.2},
                  auto={"pitch_st": curve((0, 0), (d, 12 * oc, "exponential")), "cutoff_hz": curve((0, 500), (d, 9000, "exponential")), "gain_db": curve((0, -36), (d * 0.9, 0, "exponential"), (d, -50))}, send=-12),
            voice({"type": "turbulence", "center_hz": 1500, "q": 0.8, "gust": 0.2, "amp": 0.8}, dur=d, gain=-12,
                  filt={"mode": "bandpass", "cutoff_hz": 800, "q": 0.9}, auto={"cutoff_hz": curve((0, 500), (d, 11000, "exponential")), "gain_db": curve((0, -40), (d * 0.9, -2, "exponential"), (d, -55))}, send=-16)], d + 0.1


@preset("sub_drop", "Cinematic sub drop / 808-style fall with transient.", start_hz="40..200", end_hz="20..60")
def sub_drop(c: Ctx):
    d = c.duration or 1.6
    a, b = c.f("start_hz", 110, 40, 200), c.f("end_hz", 32, 20, 60)
    import math
    return [voice({"type": "osc", "wave": "sine", "hz": b, "amp": 1.0}, dur=d, gain=-4, auto={"pitch_st": curve((0, 12 * math.log2(a / b)), (d * 0.7, 0, "exponential")), "gain_db": curve((0, 0), (d * 0.4, -3), (d, -50, "ease_in_out"))}, send=-24),
            voice(NOISE(0.08, "brown", 1.0), dur=0.1, gain=-8, filt={"mode": "lowpass", "cutoff_hz": 600, "q": 0.7})], d + 0.05


@preset("zap", "Sci-fi laser / energy zap (FM pitch fall).", pitch="Hz start")
def zap(c: Ctx):
    f = c.pitch or 2400.0
    d = c.duration or 0.35
    return [voice({"type": "osc", "wave": "fm", "hz": f, "fm_ratio": 2.01, "fm_depth": 3.0, "amp": 0.7}, dur=d, gain=-8,
                  auto={"pitch_st": curve((0, 0), (d, -30, "exponential")), "gain_db": curve((0, 0), (d, -40, "exponential"))}, send=-14),
            voice(NOISE(0.02, "white", 0.4), dur=0.03, gain=-14, filt={"mode": "highpass", "cutoff_hz": 4000})], d + 0.05


@preset("explosion", "Blast: noise burst with falling low-pass, sub boom and debris scatter.", size="0.3..3")
def explosion(c: Ctx):
    s = c.f("size", 1.0, 0.3, 3.0)
    d = 1.2 * s
    return [voice(NOISE(d, "brown", 1.0), dur=d, gain=-4, filt={"mode": "lowpass", "cutoff_hz": 6000, "q": 0.8}, auto={"cutoff_hz": curve((0, 6000), (d, 160, "exponential"))}, send=-8),
            voice({"type": "osc", "hz": 38, "amp": 1.0}, dur=d * 0.8, gain=-3, auto={"pitch_st": curve((0, 14), (0.4 * s, 0, "exponential")), "gain_db": curve((0, 0), (d * 0.8, -50, "exponential"))}),
            voice({"type": "granular", "rate": 120, "jitter": 1.0, "amp_var": 0.9, "grain_s": 0.01}, start=0.1, dur=d * 1.2, gain=-16, filt={"mode": "bandpass", "cutoff_hz": 2500, "q": 0.5},
                  auto={"gain_db": curve((0, 0), (d * 1.2, -40, "exponential"))})], d * 1.3 + 0.1


@preset("water", "Water: drip, splash, bubbling, boil.", kind="drip|splash|bubbling|boil", size="bubble size scale")
def water(c: Ctx):
    k, sz = c.p("kind", "drip"), c.f("size", 1.0, 0.3, 3)
    d = c.duration or {"drip": 0.4, "splash": 0.9, "bubbling": 3.0, "boil": 4.0}.get(k, 1.0)
    rate = {"drip": 2.0, "splash": 70.0, "bubbling": 14.0, "boil": 45.0}.get(k, 5.0)
    vs = [voice({"type": "bubbles", "rate": rate if k != "splash" else curve((0, 160), (d, 5, "exponential")), "r_min_mm": 0.5 * sz, "r_max_mm": 4.0 * sz, "amp": 0.8}, dur=d, gain=-6, send=-14)]
    if k == "splash":
        vs.append(voice(NOISE(0.12, "pink", 0.8), dur=0.15, gain=-8, filt={"mode": "bandpass", "cutoff_hz": 2500, "q": 0.5}))
    if k == "boil":
        vs.append(voice({"type": "turbulence", "center_hz": 500, "q": 0.7, "gust": 0.5, "amp": 0.4}, dur=d, gain=-18))
    return vs, d + 0.1


@preset("fire", "Fire: roar + crackle impacts of burning wood.", intensity="0..1")
def fire(c: Ctx):
    d, it = c.duration or 5.0, c.f("intensity", 0.5, 0, 1)
    return wide([voice({"type": "turbulence", "center_hz": 220, "q": 0.9, "gust": 0.8, "amp": 0.7}, dur=d, gain=-12),
            voice({"type": "granular", "rate": 8 + 45 * it, "jitter": 1.0, "amp_var": 0.95, "grain_s": 0.002}, dur=d, gain=-12, body=MODAL("wood", 1500, 0.05, 6, 0.8), send=-20)]), d + 0.1


@preset("thunder", "Distant thunder: slow brown-noise rumble with rolling envelope.", distance_m="50..3000")
def thunder(c: Ctx):
    d = c.duration or 5.0
    return [voice(NOISE(d * 1.2, "brown", 1.0, 0.25), dur=d, gain=-4, filt={"mode": "lowpass", "cutoff_hz": 420, "q": 0.7},
                  auto={"gain_db": curve((0, -20), (0.4, 0), (1.2, -9), (1.8, -2, "ease_in_out"), (d, -45, "exponential")), "cutoff_hz": curve((0, 600), (d, 90, "exponential"))}, send=-6)], d + 0.2


@preset("pluck", "Plucked string or blown pipe via digital waveguide.", kind="string|pipe", pitch="note")
def pluck(c: Ctx):
    f = c.pitch or 220.0
    k = c.p("kind", "string")
    t60 = c.f("decay_s", 2.5, 0.1, 10)
    body = {"type": "waveguide", "kind": k, "hz": f, "t60_s": t60, "brightness": c.f("brightness", 0.5, 0, 1)}
    exc = {"type": "noise_burst", "color": "pink", "decay_s": 0.01, "amp": 1.0} if k == "string" else {"type": "noise_burst", "color": "pink", "attack_s": 0.02, "decay_s": 0.25, "amp": 0.5}
    return [voice(exc, dur=0.02 if k == "string" else 0.3, tail=t60, gain=-10, body=body, send=-10)], t60 + 0.3
