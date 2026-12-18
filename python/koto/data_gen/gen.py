"""Procedural curriculum: multi-clause English prompts paired with grammar-valid scene programs.

Labels are derived from the same random draw that produced the words, so every adjective, count,
timing phrase and spatial phrase in a prompt is consistent with the scene (no weak supervision).
"""
from __future__ import annotations

import json
import random
import re
import sys

from ..planner.codec import encode_scene
from ..planner.lang import MAXEV, NOTES, SOUNDS, deq, nbins, quant

W = lambda *a: list(a)
ENUM_WORDS = {"metal": W("metal", "steel", "iron"), "glass": W("glass", "crystal"), "wood": W("wooden", "wood"), "stone": W("stone", "rock"), "plastic": W("plastic"),
              "membrane": W("drum", "taut skin"), "bar": W("metal bar", "xylophone"), "bell": W("bell", "brass bell"), "concrete": W("concrete", "pavement"),
              "gravel": W("gravel"), "grass": W("grass", "lawn"), "snow": W("snow"), "tile": W("tile", "ceramic tile"), "cloth": W("cloth", "fabric"), "leaves": W("leaves", "foliage"),
              "paper": W("paper"), "water": W("water", "a puddle"), "roof": W("a roof", "a tin roof"), "slam": W("slam", "slamming"), "close": W("closing", "shutting"),
              "creak": W("creaking", "creak"), "knock": W("knocking", "knock"), "click": W("click", "clicking"), "latch": W("latch", "latching"), "servo": W("servo", "servo whirr"),
              "motor": W("motor", "electric motor"), "gear": W("gear", "gears turning"), "switch": W("switch", "light switch"), "tick": W("tick", "tap"), "confirm": W("confirm", "success"),
              "error": W("error", "failure"), "toggle": W("toggle", "switch flip"), "notify": W("notification", "alert"), "swipe": W("swipe"), "hover": W("hover"), "pad": W("synth pad", "pad"),
              "pluck": W("plucked", "pluck"), "drip": W("drip", "droplet"), "splash": W("splash"), "bubbling": W("bubbling"), "boil": W("boiling", "boil"), "string": W("string", "guitar string"), "pipe": W("pipe", "flute-like pipe")}
ADJ = {"size": [("tiny", 0, .12), ("small", .12, .4), ("medium sized", .4, .6), ("large", .6, .85), ("huge", .85, 1)], "hardness": [("soft", 0, .3), ("firm", .3, .65), ("hard", .65, 1)],
       "weight": [("light", 0, .25), ("normal", .35, .55), ("heavy", .7, 1)], "speed": [("slow", 0, .3), ("quick", .65, 1)], "tone": [("dark", 0, .3), ("bright", .7, 1)],
       "intensity": [("light", 0, .3), ("steady", .35, .65), ("heavy", .7, 1)], "strength": [("gentle", 0, .3), ("strong", .7, 1)], "pressure": [("light", 0, .3), ("hard pressing", .7, 1)],
       "brightness": [("dull", 0, .3), ("bright", .7, 1)], "decay_s": [("short", 0, .3), ("long ringing", .7, 1)], "octaves": [("short", 0, .3), ("huge", .7, 1)]}
TEMPL = {"impact": W("{size} {material} impact", "a {hardness} {material} hit", "{material} being struck", "a {size} {material} clang", "a {material} impact"),
         "footstep": W("footsteps on {surface}", "{weight} steps on {surface}", "someone walking on {surface}", "a footstep on {surface}"),
         "door": W("a door {action}", "a heavy door {action}", "door {action}"), "scrape": W("{material} scraping", "a {speed} {material} scrape", "{pressure} {material} dragging"),
         "mechanical": W("a {kind}", "a mechanical {kind}", "{kind} sound"), "rustle": W("{material} rustling", "{intensity} {material} rustle"),
         "whoosh": W("a {speed} whoosh", "a {tone} {speed} whoosh", "an air whoosh", "a swish"), "ui": W("a ui {kind}", "an interface {kind} sound", "a {kind} ui sound"),
         "rain": W("{intensity} rain on {surface}", "rain falling on {surface}", "a rain bed on {surface}"), "wind": W("{strength} wind", "wind blowing", "a {strength} breeze"),
         "bell": W("a {timbre} struck at {pitch}", "a {pitch} bell", "a {timbre} tone {pitch}", "a church bell"), "stinger": W("a {timbre} chord of {notes}", "a stinger playing {notes}", "a {timbre} {decay_s} chord {notes}"),
         "riser": W("a {octaves} riser", "a riser starting at {pitch}", "a rising sweep"), "sub_drop": W("a sub drop", "a deep bass drop"), "zap": W("a laser zap", "a zap at {pitch}", "an energy zap"),
         "explosion": W("a {size} explosion", "an explosion"), "water": W("a water {kind}", "{size} water {kind}", "water {kind}"), "fire": W("{intensity} fire crackling", "a crackling fire"),
         "thunder": W("distant thunder", "a thunder rumble"), "pluck": W("a plucked {kind} at {pitch}", "a {brightness} {kind} pluck", "{kind} note {pitch}")}
BEDS = {"rain", "wind", "fire", "whoosh", "riser", "thunder"}
GRID_LEN = [1, 2, 3, 4, 5, 6, 8, 10, 12]
GRID_INT = [0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
NUMW = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 12: "twelve"}
ROOMS = [("in a large hall", (3, 6), (2, 3.5), (-12, -6)), ("in a small room", (.3, .7), (.4, .9), (-18, -10)), ("in a cave", (4, 7), (2, 4), (-10, -6)), ("in a tiled bathroom", (1.2, 2), (.5, 1), (-12, -8))]
REFUSE = {"human_speech": W("a man saying hello", "a woman whispering a secret", "someone giving a speech", "a crowd chanting slogans", "a child talking", "a voiceover reading a script"),
          "singing": W("someone singing a lullaby", "a choir singing", "a pop singer hitting a high note", "humming a melody"), "animal_vocalization": W("a dog barking", "a cat meowing", "birds chirping and singing", "a wolf howling", "a rooster crowing"),
          "music_track": W("a full pop song with drums and bass", "an orchestral symphony", "a lofi hip hop beat track"), "other": W("a recording of my grandmother's voice")}


def _near(field: str, v: float) -> int:
    return quant(field, v)


def _adj(key: str, rng: random.Random, lo_key: str):
    word, a, b = rng.choice(ADJ[key])
    lo, hi, sc = SOUNDS_NUM[lo_key]
    n = 128
    k = rng.randint(int(a * (n - 1)), int(b * (n - 1)))
    return word, deq(lo_key, k)


SOUNDS_NUM = {f"{s}.{k}": v for s, d in SOUNDS.items() for k, v in d["nums"].items()}


def make_event(rng: random.Random, sound: str | None = None) -> tuple[dict, str]:
    s = sound or rng.choice(list(TEMPL))
    tpl = rng.choice(TEMPL[s])
    ev: dict = {"sound": s, "params": {}}
    fill = {}
    for slot in re.findall(r"\{(\w+)\}", tpl):
        if slot in SOUNDS[s]["enums"]:
            v = rng.choice(SOUNDS[s]["enums"][slot])
            ev["params"][slot] = v
            fill[slot] = rng.choice(ENUM_WORDS.get(v, [v]))
        elif slot in SOUNDS[s]["nums"]:
            word, val = _adj(slot, rng, f"{s}.{slot}")
            ev["params"][slot] = val
            fill[slot] = word
        elif slot == "pitch":
            ev["pitch"] = fill[slot] = rng.choice(NOTES[24:84])
        elif slot == "notes":
            root = rng.randrange(36, 60)
            ev["notes"] = [NOTES[root + i] for i in rng.choice([(0, 3, 7), (0, 4, 7), (0, 3, 7, 12), (0, 5, 7), (0, 4, 7, 11)])]
            fill[slot] = ", ".join(ev["notes"])
    if "pitch" in ev:
        fill["pitch"] = ev["pitch"]
    if "{" not in tpl and "pitch" not in ev:
        pass
    ev["params"] = {k: v for k, v in ev["params"].items()}
    if not ev["params"]:
        del ev["params"]
    phrase = tpl.format(**fill)
    mods = []
    if rng.random() < 0.18:
        loud = rng.random() < 0.5
        ev["gain_db"] = deq("gain", rng.randint(*( (92, 127) if loud else (8, 55))))
        mods.append(rng.choice(["loudly", "at full blast"] if loud else ["quietly", "softly", "faintly"]))
    if s in BEDS and rng.random() < 0.6:
        n = rng.choice(GRID_LEN)
        ev["duration_s"] = deq("len", quant("len", n))
        mods.append(f"for {n} seconds")
    if s not in BEDS and rng.random() < 0.3:
        c = rng.randint(2, 9)
        ev["repeat"] = {"count": c, "interval_s": deq("rep_int", quant("rep_int", rng.choice(GRID_INT))), "jitter": 0.0}
        every = rng.choice(GRID_INT[:5] + GRID_INT[5:])
        ev["repeat"]["interval_s"] = deq("rep_int", quant("rep_int", every))
        if rng.random() < 0.4:
            ev["repeat"]["jitter"] = deq("rep_jit", rng.randint(30, 90))
            mods.append(f"{NUMW[c]} times, irregularly every {every} seconds")
        else:
            mods.append(f"{NUMW[c]} times, every {every} seconds")
    r = rng.random()
    if r < 0.12:
        a0, a1 = rng.choice([(-70, 70), (70, -70)])
        d = rng.choice([4, 8])
        ev["spatial"] = {"az_deg": [{"t": 0.0, "v": deq("az", quant("az", a0))}, {"t": 2.0, "v": deq("az", quant("az", a1))}], "dist_m": [{"t": 0.0, "v": deq("dist", quant("dist", d))}, {"t": 2.0, "v": deq("dist", quant("dist", d))}]}
        mods.append("moving from the left to the right" if a0 < 0 else "moving from the right to the left")
    elif r < 0.2:
        ev["spatial"] = {"x": [{"t": 0.0, "v": deq("x", quant("x", -80))}, {"t": 2.0, "v": deq("x", quant("x", 80))}], "y": deq("y", quant("y", 6)), "z": deq("z", quant("z", 3))}
        mods.append("flying past the listener")
    elif r < 0.3:
        az, dist, w = rng.choice([(-60, 6, "off to the left"), (60, 6, "off to the right"), (0, 80, "far away"), (0, 1.5, "very close")])
        ev["spatial"] = {"az_deg": deq("az", quant("az", az)), "dist_m": deq("dist", quant("dist", dist))}
        mods.append(w)
    return ev, " ".join([phrase] + mods)


def make_example(rng: random.Random) -> tuple[str, dict]:
    if rng.random() < 0.07:
        reason = rng.choice(list(REFUSE))
        pre = rng.choice(["", "make ", "generate ", "i need ", "can you produce "])
        return pre + rng.choice(REFUSE[reason]), {"unsupported": {"reason": reason}}
    n = rng.choices([1, 2, 3, 4, 5], [38, 30, 18, 9, 5])[0]
    events, parts = [], []
    for i in range(min(n, MAXEV)):
        ev, text = make_event(rng)
        ev["id"] = f"e{i}"
        if i == 0:
            if rng.random() < 0.15:
                t = rng.choice([1, 2, 3, 4])
                ev["at_s"] = deq("at", quant("at", t))
                text = f"at {t} seconds, {text}" if rng.random() < .5 else f"{text} starting at {t} seconds"
            parts.append(text)
        else:
            j = rng.randrange(i)
            mode = rng.choice(["then", "later", "after_ref", "while", "right_after"])
            if mode == "then":
                off, w = 0.25, rng.choice(["then", "next", "followed by"])
                ev["anchor"] = {"event_id": f"e{i-1}", "point": "end", "offset_s": deq("offset", quant("offset", off))}
            elif mode == "later":
                off = rng.choice([0.5, 1, 1.5, 2, 3])
                ev["anchor"] = {"event_id": f"e{i-1}", "point": "end", "offset_s": deq("offset", quant("offset", off))}
                w = f"{off} seconds later"
            elif mode == "after_ref":
                off = rng.choice([0.5, 1, 1.5, 2, 3])
                ev["anchor"] = {"event_id": f"e{j}", "point": "start", "offset_s": deq("offset", quant("offset", off))}
                w = f"{off} seconds after {events[j]['_phrase']} starts, "
            elif mode == "while":
                ev["anchor"] = {"event_id": f"e{i-1}", "point": "start", "offset_s": deq("offset", quant("offset", 0.0))}
                w = rng.choice(["while that happens,", "at the same time,", "meanwhile,"])
            else:
                ev["anchor"] = {"event_id": f"e{i-1}", "point": "end", "offset_s": deq("offset", quant("offset", 0.0))}
                w = rng.choice(["right after that,", "immediately after,"])
            parts.append(f"{w} {text}".replace(" ,", ","))
        ev["_phrase"] = text.split(" for ")[0]
        events.append(ev)
    scene: dict = {"events": events}
    tail = []
    if rng.random() < 0.3:
        txt, rt, sz, wet = rng.choice(ROOMS)
        scene["room"] = {"rt60_s": deq("rt60", quant("rt60", rng.uniform(*rt))), "size": deq("room_size", quant("room_size", rng.uniform(*sz))), "wet_db": deq("wet", quant("wet", rng.uniform(*wet)))}
        tail.append(txt)
    if rng.random() < 0.25:
        m = rng.choice(["game", "film", "web", "mobile"])
        scene["master"] = {"preset": m}
        tail.append(f"for {'a ' if m != 'film' else ''}{m}".replace("a web", "the web").replace("a mobile", "mobile"))
    if rng.random() < 0.08:
        d = rng.choice(GRID_LEN[1:])
        scene["duration_s"], scene["loop"] = deq("scene_dur", quant("scene_dur", d)), True
        tail.append(f"as a seamless {d} second loop")
    for e in events:
        e.pop("_phrase", None)
    sep = rng.choice([", ", ", ", " and ", "; "])
    prompt = sep.join(parts) + ((" " + " ".join(tail)) if tail else "")
    return prompt, scene


def main(out: str, n: int, seed: int) -> None:
    rng = random.Random(seed)
    with open(out, "w") as f:
        for _ in range(n):
            p, sc = make_example(rng)
            f.write(json.dumps({"prompt": p, "program": encode_scene(sc)}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
