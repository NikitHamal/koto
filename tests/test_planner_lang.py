import random
import numpy as np
import pytest

from koto import Scene, compile_scene, render
from koto.planner.codec import decode_tokens, encode_scene
from koto.planner.lang import PROGRAM_TOKENS, Grammar, deq, quant, FIELDS, SOUNDS


def random_program(rng, max_steps=400):
    g, toks = Grammar(), []
    for _ in range(max_steps):
        allowed = sorted(g.allowed())
        if not allowed:
            break
        t = rng.choice(allowed)
        toks.append(t)
        g.step(t)
    return toks, g


def test_random_walks_always_decode_to_valid_scenes():
    rng = random.Random(1234)
    done = 0
    for n in range(3000):
        toks, g = random_program(rng)
        if g.state != "DONE":
            continue  # walk exhausted the step budget; decoding is only claimed for completed programs
        done += 1
        sc = decode_tokens(toks)
        if "unsupported" in sc:
            with pytest.raises(Exception):
                compile_scene(sc)
            continue
        Scene.model_validate(sc)
        g2 = compile_scene(sc)
        assert all(np.isfinite(v["gain_db"]) for v in g2["voices"])
        if n % 150 == 0:
            a = render(sc)
            assert np.isfinite(a.stereo).all() and np.abs(a.stereo).max() <= 1.0
    assert done > 1500


def test_every_token_in_vocab_and_unique():
    assert len(PROGRAM_TOKENS) == len(set(PROGRAM_TOKENS))
    g = Grammar()
    seen = set()
    rng = random.Random(0)
    for _ in range(300):
        toks, _ = random_program(rng)
        seen.update(toks)
    assert seen <= set(PROGRAM_TOKENS)


def test_illegal_token_rejected():
    g = Grammar()
    with pytest.raises(ValueError):
        g.step("<ev>")
    g.step("<scene>")
    g.step("<ev>")
    with pytest.raises(ValueError):
        g.step("Q3")


def test_quantisation_roundtrip_and_ranges():
    for f, (lo, hi, sc, n) in FIELDS.items():
        assert deq(f, 0) == pytest.approx(lo, rel=1e-3, abs=1e-3) and deq(f, n - 1) == pytest.approx(hi, rel=1e-3)
        for k in range(n):
            assert quant(f, deq(f, k)) == k or f == "rep_count"
    for s, d in SOUNDS.items():
        for key, (lo, hi, sc) in d["nums"].items():
            assert lo <= deq(f"{s}.{key}", 77) <= hi


def test_encode_decode_roundtrip():
    sc = {"room": {"rt60_s": deq("rt60", 40), "size": deq("room_size", 50), "wet_db": deq("wet", 60)}, "master": {"preset": "film"},
          "events": [{"id": "e0", "sound": "footstep", "params": {"surface": "gravel", "weight": deq("footstep.weight", 90)}, "at_s": deq("at", 10),
                      "repeat": {"count": 5, "interval_s": deq("rep_int", 60), "jitter": deq("rep_jit", 10)}},
                     {"id": "e1", "sound": "stinger", "notes": ["D3", "F3", "A3"], "params": {"timbre": "bell"}, "anchor": {"event_id": "e0", "point": "end", "offset_s": deq("offset", 30)}}]}
    toks = encode_scene(sc)
    back = decode_tokens(toks)
    assert back["events"][0]["repeat"]["count"] == 5 and back["events"][1]["notes"] == ["D3", "F3", "A3"]
    assert back["events"][1]["anchor"]["event_id"] == "e0"
    Scene.model_validate(back)


def test_aligned_numeric_diagnostics():
    from koto.planner.evaluate import field_errors
    scene = {'events': [{'id': 'e0', 'sound': 'footstep', 'params': {'weight': 1.0}}]}
    gold = encode_scene(scene)
    pred = list(gold)
    i = next(i for i, t in enumerate(pred) if t.startswith('Q'))
    pred[i] = 'Q0'
    assert dict(field_errors(pred, gold))['footstep.weight'] == int(gold[i][1:])
    assert list(field_errors(pred[:-1], gold)) == []
    assert list(field_errors(['<unsup>'], gold)) == []
