"""Planner program language: a compact token language with an exact finite-state grammar.

Every numeric field is a *quantised bin token* (Q0..Q127) whose meaning is fixed by the preceding
field, so an out-of-range physics value cannot be expressed. The grammar (class `Grammar`) returns the
exact set of legal next tokens at every step; masking logits with it makes invalid programs impossible.
"""
from __future__ import annotations

import math

NQ = 128
MAXEV = 8
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTES = [f"{n}{o}" for o in range(0, 9) for n in NOTE_NAMES]
REASONS = ["human_speech", "singing", "animal_vocalization", "music_track", "other"]
MASTERS = ["game", "film", "web", "mobile"]
# field -> (lo, hi, scale, nbins)
FIELDS: dict[str, tuple[float, float, str, int]] = {
    "gain": (-24.0, 12.0, "lin", NQ), "len": (0.1, 30.0, "log", NQ), "at": (0.0, 20.0, "lin", NQ), "offset": (-1.0, 6.0, "lin", NQ),
    "rt60": (0.2, 8.0, "log", NQ), "room_size": (0.3, 4.0, "log", NQ), "wet": (-30.0, -4.0, "lin", NQ), "scene_dur": (0.5, 30.0, "log", NQ),
    "rep_count": (2, 16, "lin", 15), "rep_int": (0.05, 4.0, "log", NQ), "rep_jit": (0.0, 0.25, "lin", NQ),
    "az": (-90.0, 90.0, "lin", NQ), "dist": (0.5, 200.0, "log", NQ), "x": (-100.0, 100.0, "lin", NQ), "y": (1.0, 30.0, "log", NQ), "z": (-5.0, 30.0, "lin", NQ),
}
_E = lambda *v: list(v)
SOUNDS: dict[str, dict] = {
    "impact": {"enums": {"material": _E("metal", "glass", "wood", "stone", "plastic", "membrane", "bar", "bell")}, "nums": {"size": (0.1, 3.0, "log"), "hardness": (0.0, 1.0, "lin")}, "pitch": True},
    "footstep": {"enums": {"surface": _E("concrete", "wood", "gravel", "grass", "snow", "metal", "tile")}, "nums": {"weight": (0.3, 2.0, "lin")}},
    "door": {"enums": {"action": _E("slam", "close", "creak", "knock")}, "nums": {}},
    "scrape": {"enums": {"material": _E("metal", "glass", "wood", "stone", "plastic")}, "nums": {"pressure": (0.0, 1.0, "lin"), "speed": (0.05, 2.0, "lin")}},
    "mechanical": {"enums": {"kind": _E("click", "latch", "servo", "motor", "gear", "switch")}, "nums": {}, "pitch": True},
    "rustle": {"enums": {"material": _E("cloth", "leaves", "paper")}, "nums": {"intensity": (0.0, 1.0, "lin")}},
    "whoosh": {"enums": {}, "nums": {"speed": (0.0, 1.0, "lin"), "tone": (0.0, 1.0, "lin")}},
    "ui": {"enums": {"kind": _E("tick", "confirm", "error", "toggle", "notify", "swipe", "hover")}, "nums": {}, "pitch": True},
    "rain": {"enums": {"surface": _E("metal", "glass", "leaves", "water", "roof")}, "nums": {"intensity": (0.0, 1.0, "lin")}},
    "wind": {"enums": {}, "nums": {"strength": (0.0, 1.0, "lin")}},
    "bell": {"enums": {"timbre": _E("bell", "bar", "glass")}, "nums": {}, "pitch": True},
    "stinger": {"enums": {"timbre": _E("bell", "bar", "glass", "pluck", "pad")}, "nums": {"spread_s": (0.0, 0.5, "lin"), "decay_s": (0.5, 10.0, "log")}, "notes": True},
    "riser": {"enums": {}, "nums": {"octaves": (1.0, 4.0, "lin")}, "pitch": True},
    "sub_drop": {"enums": {}, "nums": {"start_hz": (40.0, 200.0, "log"), "end_hz": (20.0, 60.0, "log")}},
    "zap": {"enums": {}, "nums": {}, "pitch": True},
    "explosion": {"enums": {}, "nums": {"size": (0.3, 3.0, "log")}},
    "water": {"enums": {"kind": _E("drip", "splash", "bubbling", "boil")}, "nums": {"size": (0.3, 3.0, "log")}},
    "fire": {"enums": {}, "nums": {"intensity": (0.0, 1.0, "lin")}},
    "thunder": {"enums": {}, "nums": {}},
    "pluck": {"enums": {"kind": _E("string", "pipe")}, "nums": {"decay_s": (0.1, 10.0, "log"), "brightness": (0.0, 1.0, "lin")}, "pitch": True},
}
SOUND_NAMES = list(SOUNDS)
for _s, _d in SOUNDS.items():
    keys: list[str] = []
    for k in _d["enums"]:
        keys.append(f"E:{_s}.{k}")
    for k in _d["nums"]:
        keys.append(f"P:{_s}.{k}")
    _d["keys"] = keys  # canonical order: enums first, then numerics


def _bounds(field: str):
    if field in FIELDS:
        return FIELDS[field]
    s, k = field.split(".")
    lo, hi, sc = SOUNDS[s]["nums"][k]
    return lo, hi, sc, NQ


def deq(field: str, k: int) -> float:
    lo, hi, sc, n = _bounds(field)
    u = k / (n - 1)
    v = lo * (hi / lo) ** u if sc == "log" else lo + (hi - lo) * u
    return round(v, 4) if field != "rep_count" else int(round(v))


def quant(field: str, v: float) -> int:
    lo, hi, sc, n = _bounds(field)
    v = min(max(float(v), lo), hi)
    u = math.log(v / lo) / math.log(hi / lo) if sc == "log" else (v - lo) / (hi - lo)
    return int(round(u * (n - 1)))


def nbins(field: str) -> int:
    return _bounds(field)[3]


SPECIAL = ["<pad>", "<bos>", "<sep>", "<eos>", "<unk>"]
STRUCT = ["<scene>", "<unsup>", "<room>", "<master>", "<loop>", "<dur>", "<ev>", "<end>", "<at>", "<after>", "<pitch>", "<notes>", "<end_notes>",
          "<gain>", "<len>", "<repeat>", "<pos>", "<sweep>", "<fly>", "PT:start", "PT:end"]
PROGRAM_TOKENS: list[str] = (
    SPECIAL + STRUCT + [f"Q{i}" for i in range(NQ)] + [f"REF{i}" for i in range(MAXEV)] + [f"R:{r}" for r in REASONS] + [f"M:{m}" for m in MASTERS]
    + [f"S:{s}" for s in SOUND_NAMES] + [f"N:{n}" for n in NOTES]
    + [f"E:{s}.{k}={v}" for s, d in SOUNDS.items() for k, vs in d["enums"].items() for v in vs] + [t for d in SOUNDS.values() for t in d["keys"] if t.startswith("P:")]
)
_ARGS = {"<at>": ["at"], "<after>": ["REF", "PT", "offset"], "<pitch>": ["NOTE"], "<gain>": ["gain"], "<len>": ["len"], "<repeat>": ["rep_count", "rep_int", "rep_jit"],
         "<pos>": ["az", "dist"], "<sweep>": ["az", "az", "dist", "dist"], "<fly>": ["x", "x", "y", "z"]}
STAGE_OF = {"<at>": 0, "<after>": 0, "<pitch>": 1, "<notes>": 2, "<gain>": 4, "<len>": 5, "<repeat>": 6, "<pos>": 7, "<sweep>": 7, "<fly>": 7}
PARAM_STAGE = 3


class Grammar:
    """Exact next-token oracle. `allowed()` -> set of token strings; `step(tok)` advances."""

    def __init__(self) -> None:
        self.state, self.head, self.nev = "START", 0, 0
        self.sound = ""
        self.cur, self.last_key = -1, -1
        self.pending: list[str] = []
        self.arg_stage = -1
        self.in_notes, self.n_notes = False, 0

    def _body_tokens(self) -> set[str]:
        d = SOUNDS[self.sound]
        out = {"<end>"}
        if self.cur < 0:
            out.add("<at>")
            if self.nev > 1:
                out.add("<after>")
        if self.cur < 1 and d.get("pitch"):
            out.add("<pitch>")
        if self.cur < 2 and d.get("notes"):
            out.add("<notes>")
        if self.cur <= PARAM_STAGE:
            out.update(f"{k}" for i, k in enumerate(d["keys"]) if i > self.last_key and k.startswith("P:"))
            for i, k in enumerate(d["keys"]):
                if i > self.last_key and k.startswith("E:"):
                    out.update(f"{k}={v}" for v in d["enums"][k.split(".")[1]])
        for t, st in (("<gain>", 4), ("<len>", 5), ("<repeat>", 6)):
            if self.cur < st:
                out.add(t)
        if self.cur < 7:
            out.update(("<pos>", "<sweep>", "<fly>"))
        return out

    def allowed(self) -> set[str]:
        s = self.state
        if s == "START":
            return {"<scene>"}
        if s == "DONE":
            return set()
        if s == "HEAD":
            o = {"<ev>"}
            if self.head == 0:
                o.add("<unsup>")
            if self.head <= 1:
                o.add("<room>")
            if self.head <= 2:
                o.add("<master>")
            if self.head <= 3:
                o.update(("<loop>", "<dur>"))
            if self.nev:
                o = {"<ev>", "<eos>"} if self.nev < MAXEV else {"<eos>"}
            return o
        if s == "UNSUP":
            return {f"R:{r}" for r in REASONS}
        if s == "END":
            return {"<eos>"}
        if s == "SOUND":
            return {f"S:{n}" for n in SOUND_NAMES}
        if s == "MASTER":
            return {f"M:{m}" for m in MASTERS}
        if s == "ARGS":
            a = self.pending[0]
            if a == "NOTE":
                o = {f"N:{n}" for n in NOTES}
                if self.in_notes and self.n_notes >= 1:
                    o.add("<end_notes>")
                if self.in_notes and self.n_notes >= 6:
                    o = {"<end_notes>"}
                return o
            if a == "REF":
                return {f"REF{i}" for i in range(self.nev - 1)}
            if a == "PT":
                return {"PT:start", "PT:end"}
            return {f"Q{i}" for i in range(nbins(a))}
        return self._body_tokens()

    def step(self, t: str) -> None:
        if t not in self.allowed():
            raise ValueError(f"illegal token {t!r} in state {self.state}")
        s = self.state
        if s == "START":
            self.state = "HEAD"
        elif s == "HEAD":
            if t == "<ev>":
                self.state, self.nev, self.cur, self.last_key, self.sound = "SOUND", self.nev + 1, -1, -1, ""
                self.in_notes, self.n_notes = False, 0
            elif t == "<eos>":
                self.state = "DONE"
            elif t == "<unsup>":
                self.state = "UNSUP"
            else:
                self.head = {"<room>": 2, "<master>": 3, "<loop>": 4, "<dur>": 4}[t]
                if t == "<master>":
                    self.state = "MASTER"
                else:
                    self.pending = {"<room>": ["rt60", "room_size", "wet"], "<loop>": ["scene_dur"], "<dur>": ["scene_dur"]}[t]
                    self.state, self.arg_stage = "ARGS", -2
        elif s == "MASTER":
            self.state = "HEAD"
        elif s == "UNSUP":
            self.state = "END"
        elif s == "END":
            self.state = "DONE"
        elif s == "SOUND":
            self.sound, self.state = t[2:], "BODY"
        elif s == "ARGS":
            a = self.pending[0]
            if a == "NOTE" and t == "<end_notes>":
                self.pending, self.in_notes = [], False
            elif a == "NOTE":
                self.n_notes += 1
                if not self.in_notes:
                    self.pending.pop(0)
                else:
                    pass
            else:
                self.pending.pop(0)
            if not self.pending:
                self.state = "HEAD" if self.arg_stage == -2 else "BODY"
                if self.arg_stage >= 0:
                    self.cur = max(self.cur, self.arg_stage)
        else:  # BODY
            if t == "<end>":
                self.state = "HEAD"
            elif t == "<notes>":
                self.state, self.pending, self.in_notes, self.n_notes, self.arg_stage = "ARGS", ["NOTE"], True, 0, 2
            elif t in _ARGS:
                self.state, self.pending, self.arg_stage = "ARGS", list(_ARGS[t]), STAGE_OF[t]
            else:  # P:/E: parameter key
                key = t.split("=")[0]
                self.cur, self.last_key = PARAM_STAGE, SOUNDS[self.sound]["keys"].index(key)
                if t.startswith("P:"):
                    self.state, self.pending, self.arg_stage = "ARGS", [t[2:]], PARAM_STAGE
