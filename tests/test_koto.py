import json
import numpy as np
import pytest

import koto
from koto import Scene, UnsupportedRequest, audit_audio, compile_scene, render, render_graph
from koto.demos import DEMOS, EXPECT
from koto.presets_core import REGISTRY, note_hz


def test_note_names():
    assert note_hz("A4") == pytest.approx(440.0)
    assert note_hz("D3") == pytest.approx(146.83, abs=0.01)
    assert note_hz(69) == pytest.approx(440.0)
    assert note_hz(880) == 880


def test_anchor_and_repeat_resolution():
    g = compile_scene({"events": [
        {"id": "a", "sound": "ui", "at_s": 1.0, "params": {"kind": "tick"}, "repeat": {"count": 3, "interval_s": 0.5}},
        {"id": "b", "sound": "ui", "anchor": {"event_id": "a", "offset_s": 0.25}, "params": {"kind": "tick"}}]})
    starts = sorted({round(v["start_s"], 3) for v in g["voices"] if v["id"].startswith("a.")})
    assert starts[0] == 1.0 and 1.5 in starts and 2.0 in starts
    assert min(v["start_s"] for v in g["voices"] if v["id"].startswith("b.")) == pytest.approx(1.25)


def test_anchor_end_waits_for_last_repeat():
    g = compile_scene({"events": [
        {"id": "a", "sound": "ui", "at_s": 0, "params": {"kind": "tick"}, "repeat": {"count": 2, "interval_s": 1.0}},
        {"id": "b", "sound": "ui", "anchor": {"event_id": "a", "point": "end"}, "params": {"kind": "tick"}}]})
    assert min(v["start_s"] for v in g["voices"] if v["id"].startswith("b.")) > 1.0


def test_validation_errors():
    with pytest.raises(Exception):
        Scene.model_validate({"events": [{"sound": "ui", "at_s": 1, "anchor": {"event_id": "x"}}]})
    with pytest.raises(ValueError):
        compile_scene({"events": [{"id": "a", "sound": "ui", "anchor": {"event_id": "b"}}, {"id": "b", "sound": "ui", "anchor": {"event_id": "a"}}]})
    with pytest.raises(ValueError):
        compile_scene({"events": [{"sound": "nope"}]})
    with pytest.raises(Exception):
        Scene.model_validate({"events": [{"sound": "ui", "bogus": 1}]})


def test_unsupported_refusal():
    with pytest.raises(UnsupportedRequest) as e:
        compile_scene({"unsupported": {"reason": "human_speech", "message": "no TTS"}})
    assert e.value.reason == "human_speech"


def test_determinism_python_level():
    s = DEMOS["footsteps_to_door_slam"]
    s = {k: v for k, v in s.items() if v is not None}
    assert render(s).hash_hex == render(s).hash_hex
    s2 = dict(s, seed=s["seed"] + 1)
    assert render(s).hash_hex != render(s2).hash_hex


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_preset_renders_sane_levels(name):
    g = compile_scene({"master": {"preset": "none"}, "events": [{"sound": name}]})
    g["master"] = {"preset": "none"}
    a = render_graph(g)
    pk = float(np.abs(a.stereo).max())
    assert np.isfinite(a.stereo).all()
    assert 0.02 < pk < 20.0, f"{name} pre-master peak {pk}"


@pytest.mark.parametrize("name", sorted(DEMOS))
def test_demo_cues_pass_audit(name):
    s = {k: v for k, v in DEMOS[name].items() if v is not None}
    a = render(s)
    card = audit_audio(a.stereo, expect=EXPECT.get(name))
    assert card["verdict"] == "pass", card["issues"]
    assert card["signal"]["true_peak_dbtp"] <= -0.9


def test_audit_detects_defects():
    sr = 48000
    t = np.arange(sr) / sr
    clipped = np.clip(3 * np.sin(2 * np.pi * 440 * t), -1, 1)
    assert audit_audio(np.stack([clipped, clipped], 1))["verdict"] == "fail"
    assert audit_audio(np.zeros((sr, 2), np.float32))["verdict"] == "fail"
    dc = 0.3 + 0.1 * np.sin(2 * np.pi * 440 * t)
    assert any("DC" in i for i in audit_audio(np.stack([dc, dc], 1))["issues"])
    late = np.zeros(sr); late[30000:] = 0.3 * np.sin(2 * np.pi * 440 * t[30000:])
    assert any("pre-onset" in i for i in audit_audio(np.stack([late, late], 1))["issues"])


def test_loop_scene_wraps_seamlessly():
    s = DEMOS["rain_on_metal_loop"]
    a = render(s)
    assert abs(len(a.left) - 8 * 48000) <= 1
    assert abs(float(a.left[0] - a.left[-1])) < 0.2


@pytest.mark.parametrize('surface', ['grass', 'snow'])
def test_soft_footstep_load(surface):
    from koto import compile_scene, render
    pulses = []
    for weight in (0.3, 2.0):
        scene = {'seed': 18, 'events': [{'id': 'step', 'sound': 'footstep',
                 'params': {'surface': surface, 'weight': weight}}]}
        pulse = compile_scene(scene)['voices'][-1]
        points = pulse['auto']['cutoff_hz']
        assert points[-1]['v'] < points[0]['v']
        assert pulse['start_s'] + pulse['dur_s'] < 0.35
        audio = render(scene)
        assert np.isfinite(audio.stereo).all() and audio.hash_hex == render(scene).hash_hex
        pulses.append(pulse)
    assert pulses[1]['dur_s'] < pulses[0]['dur_s']
    assert pulses[1]['gain_db'] > pulses[0]['gain_db']
