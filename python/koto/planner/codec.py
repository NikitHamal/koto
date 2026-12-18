"""Scene dict <-> planner program tokens (lossless up to bin quantisation)."""
from __future__ import annotations

from typing import Any

from .lang import FIELDS, SOUNDS, Grammar, deq, quant

SWEEP_T = 2.0


def _curve2(a: float, b: float, t1: float) -> list[dict]:
    return [{"t": 0.0, "v": a}, {"t": t1, "v": b}]


def encode_scene(scene: dict[str, Any]) -> list[str]:
    """Encode a planner-subset Scene dict. Raises ValueError if the grammar rejects the program."""
    out: list[str] = ["<scene>"]
    q = lambda f, v: f"Q{quant(f, v)}"
    if "unsupported" in scene:
        out += ["<unsup>", f"R:{scene['unsupported']['reason']}", "<eos>"]
    else:
        if "room" in scene:
            r = scene["room"]
            out += ["<room>", q("rt60", r["rt60_s"]), q("room_size", r.get("size", 1.0)), q("wet", r.get("wet_db", -14))]
        if "master" in scene:
            out += ["<master>", f"M:{scene['master']['preset']}"]
        if scene.get("loop"):
            out += ["<loop>", q("scene_dur", scene["duration_s"])]
        elif scene.get("duration_s"):
            out += ["<dur>", q("scene_dur", scene["duration_s"])]
        ids = {}
        for i, e in enumerate(scene["events"]):
            ids[e.get("id", f"e{i}")] = i
            sd = SOUNDS[e["sound"]]
            out += ["<ev>", f"S:{e['sound']}"]
            if "anchor" in e:
                a = e["anchor"]
                out += ["<after>", f"REF{ids[a['event_id']]}", f"PT:{a.get('point', 'start')}", q("offset", a.get("offset_s", 0.0))]
            elif e.get("at_s"):
                out += ["<at>", q("at", e["at_s"])]
            if e.get("pitch") and sd.get("pitch"):
                out += ["<pitch>", f"N:{e['pitch']}"]
            if e.get("notes"):
                out += ["<notes>"] + [f"N:{n}" for n in e["notes"]] + ["<end_notes>"]
            p = e.get("params", {})
            for key in sd["keys"]:
                name = key.split(".")[1]
                if name in p:
                    out += [f"{key}={p[name]}"] if key.startswith("E:") else [key, q(key[2:], p[name])]
            if "gain_db" in e:
                out += ["<gain>", q("gain", e["gain_db"])]
            if "duration_s" in e:
                out += ["<len>", q("len", e["duration_s"])]
            if "repeat" in e:
                r = e["repeat"]
                out += ["<repeat>", q("rep_count", r["count"]), q("rep_int", r["interval_s"]), q("rep_jit", r.get("jitter", 0.0))]
            if "spatial" in e:
                s = e["spatial"]
                if "x" in s:
                    out += ["<fly>", q("x", s["x"][0]["v"]), q("x", s["x"][-1]["v"]), q("y", s["y"]), q("z", s.get("z", 0.0))]
                elif isinstance(s.get("az_deg"), list):
                    d = s["dist_m"]
                    d0, d1 = (d[0]["v"], d[-1]["v"]) if isinstance(d, list) else (d, d)
                    out += ["<sweep>", q("az", s["az_deg"][0]["v"]), q("az", s["az_deg"][-1]["v"]), q("dist", d0), q("dist", d1)]
                else:
                    out += ["<pos>", q("az", s.get("az_deg", 0.0)), q("dist", s.get("dist_m", 1.0))]
            out.append("<end>")
        out.append("<eos>")
    g = Grammar()
    for t in out:
        g.step(t)  # validates against the grammar
    return out


def decode_tokens(toks: list[str]) -> dict[str, Any]:
    """Inverse of `encode_scene`. Total on grammar-valid programs."""
    toks = [t for t in toks if t not in ("<bos>", "<pad>", "<sep>")]
    i, scene, ev = 0, {"events": []}, None
    num = lambda f: deq(f, int(toks[i][1:]))

    def take(n: int) -> list[str]:
        nonlocal i
        r = toks[i + 1 : i + 1 + n]
        i += n
        return r

    while i < len(toks):
        t = toks[i]
        if t == "<unsup>":
            scene["unsupported"] = {"reason": toks[i + 1][2:], "message": "request is outside non-speech sound-effect scope"}
            i += 1
        elif t == "<room>":
            a = take(3)
            scene["room"] = {"rt60_s": deq("rt60", int(a[0][1:])), "size": deq("room_size", int(a[1][1:])), "wet_db": deq("wet", int(a[2][1:]))}
        elif t == "<master>":
            scene["master"] = {"preset": take(1)[0][2:]}
        elif t in ("<loop>", "<dur>"):
            scene["duration_s"] = deq("scene_dur", int(take(1)[0][1:]))
            scene["loop"] = t == "<loop>"
        elif t == "<ev>":
            ev = {"id": f"e{len(scene['events'])}", "sound": toks[i + 1][2:], "params": {}}
            scene["events"].append(ev)
            i += 1
        elif t == "<at>":
            ev["at_s"] = deq("at", int(take(1)[0][1:]))
        elif t == "<after>":
            a = take(3)
            ev["anchor"] = {"event_id": f"e{a[0][3:]}", "point": a[1][3:], "offset_s": deq("offset", int(a[2][1:]))}
        elif t == "<pitch>":
            ev["pitch"] = take(1)[0][2:]
        elif t == "<notes>":
            ev["notes"] = []
            while toks[i + 1] != "<end_notes>":
                ev["notes"].append(toks[i + 1][2:])
                i += 1
            i += 1
        elif t.startswith("E:"):
            k, v = t[2:].split("=")
            ev["params"][k.split(".")[1]] = v
        elif t.startswith("P:"):
            ev["params"][t[2:].split(".")[1]] = deq(t[2:], int(take(1)[0][1:]))
        elif t == "<gain>":
            ev["gain_db"] = deq("gain", int(take(1)[0][1:]))
        elif t == "<len>":
            ev["duration_s"] = deq("len", int(take(1)[0][1:]))
        elif t == "<repeat>":
            a = [int(x[1:]) for x in take(3)]
            ev["repeat"] = {"count": deq("rep_count", a[0]), "interval_s": deq("rep_int", a[1]), "jitter": deq("rep_jit", a[2])}
        elif t in ("<pos>", "<sweep>", "<fly>"):
            n = {"<pos>": 2, "<sweep>": 4, "<fly>": 4}[t]
            a = [int(x[1:]) for x in take(n)]
            T = ev.get("duration_s", SWEEP_T)
            if t == "<pos>":
                ev["spatial"] = {"az_deg": deq("az", a[0]), "dist_m": deq("dist", a[1])}
            elif t == "<sweep>":
                ev["spatial"] = {"az_deg": _curve2(deq("az", a[0]), deq("az", a[1]), T), "dist_m": _curve2(deq("dist", a[2]), deq("dist", a[3]), T)}
            else:
                ev["spatial"] = {"x": _curve2(deq("x", a[0]), deq("x", a[1]), T), "y": deq("y", a[2]), "z": deq("z", a[3])}
        i += 1
    for e in scene["events"]:
        if not e["params"]:
            del e["params"]
    return scene
