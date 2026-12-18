"""Agent-facing tool implementations (shared by the MCP server, the studio server and tests)."""
from __future__ import annotations

import base64
import copy
import hashlib
import re
import json
import os
import tempfile
from typing import Any

import numpy as np

from . import audit_audio, compile_scene, render, write_wav
from .compiler import REGISTRY
from .engine import read_wav
from .scene import Scene, UnsupportedRequest

OUT_DIR = os.environ.get("KOTO_OUT_DIR", os.path.join(tempfile.gettempdir(), "koto_out"))
_PLANNER: dict[str, Any] = {}

DSL_NOTES = """Scene = {seed, duration_s?, loop?, tracks[], events[], room?, master{preset: game|film|web|mobile|none}}.
Event = {id?, track, sound, params{}, at_s | anchor{event_id, offset_s, point: start|end}, duration_s?, gain_db, pitch (note|midi|Hz), notes[],
 spatial{az_deg|el_deg|dist_m|x|y|z: number | [{t,v,shape}]}, repeat{count, interval_s, jitter, gain_jitter_db, pitch_jitter_st},
 automation{gain_db|pitch_st|cutoff_hz|resonance: number | [{t,v,shape}]}}. Curve shapes: linear, exponential, ease_in_out, s_curve.
Spatial: az 0=front +90=right; x right, y front, z up (metres) gives physical Doppler. Refuse speech/singing/animal vocals with
{"unsupported": {"reason": ...}}. Audit `expect` keys: transient, loop, max_pre_onset_ms, lufs_target."""


def describe_dsl() -> dict[str, Any]:
    return {"notes": DSL_NOTES, "sounds": {k: {"doc": d, "params": p} for k, (_, d, p) in sorted(REGISTRY.items())},
            "schema": Scene.model_json_schema(), "sample_rate": 48000, "output": "float32 stereo"}


def _planner_dir() -> str | None:
    for d in (os.environ.get("KOTO_PLANNER_DIR"), "runs/planner_20m", os.path.expanduser("~/.cache/koto/planner")):
        if d and os.path.exists(os.path.join(d, "model.pt")):
            return d
    return None


def plan_scene(prompt: str, temperature: float = 0.0, seed: int | None = None) -> dict[str, Any]:
    """Text -> Scene Graph with the grammar-constrained neural planner. No heuristic fallback: errors if weights are absent."""
    d = _planner_dir()
    if d is None:
        raise RuntimeError("planner weights not found: set KOTO_PLANNER_DIR to a directory with model.pt + tokenizer.json (see docs/training.md)")
    if d not in _PLANNER:
        import torch
        from .planner.model import Planner, PlannerConfig
        from .planner.tokenizer import Tokenizer
        ck = torch.load(os.path.join(d, "model.pt"), map_location="cpu")
        model = Planner(PlannerConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        _PLANNER[d] = (model.eval(), Tokenizer.load(os.path.join(d, "tokenizer.json")))
    from .planner.decode import constrained_decode
    model, tok = _PLANNER[d]
    prog, scene = constrained_decode(model, tok, prompt, temperature, seed=seed)
    return {"scene": scene, "program_tokens": len(prog), "unsupported": "unsupported" in scene}


def _wav_path(stereo: np.ndarray, tag: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    p = os.path.join(OUT_DIR, f"{tag}.wav")
    write_wav(p, stereo)
    return p


def render_scene(scene: dict[str, Any], expect: dict | None = None, include_audio_b64: bool = False) -> dict[str, Any]:
    try:
        sc = Scene.model_validate(scene)
        a = render(sc)
    except UnsupportedRequest as e:
        return {"status": "unsupported", "reason": e.reason, "message": e.message}
    except Exception as e:  # validation / compile errors are returned as data so the agent can repair the scene
        return {"status": "invalid_scene", "error": str(e)[:1500]}
    card = audit_audio(a.stereo, expect=expect)
    tag = hashlib.sha1(json.dumps(scene, sort_keys=True).encode()).hexdigest()[:12]
    res = {"status": "ok", "wav_path": _wav_path(a.stereo, tag), "duration_s": round(a.duration_s, 3), "determinism_hash": a.hash_hex, "audit": card}
    if include_audio_b64:
        with open(res["wav_path"], "rb") as f:
            res["wav_base64"] = base64.b64encode(f.read()).decode()
    return res


def _key(parent, token: str, adding: bool = False):
    if isinstance(parent, dict):
        if not adding and token not in parent:
            raise ValueError(f"missing field {token!r}; use add to create it")
        return token
    if not isinstance(parent, list):
        raise ValueError("path enters a scalar")
    if adding and token == "-":
        return len(parent)
    if not re.fullmatch(r"0|[1-9][0-9]*", token):
        raise ValueError(f"invalid array index {token!r}")
    index = int(token)
    if index >= len(parent) + int(adding):
        raise ValueError(f"array index {index} out of range")
    return index


def apply_ops(scene: dict[str, Any], ops: list[dict]) -> dict[str, Any]:
    """Atomic RFC 6902 subset for fields within a scene."""
    result = copy.deepcopy(scene)
    for op in ops:
        action, path = op["op"], op["path"]
        if action not in ("remove", "replace", "add"):
            raise ValueError(f"unsupported op {action!r}")
        if not path.startswith("/") or re.search(r"~(?![01])", path):
            raise ValueError("expected a non-root JSON pointer")
        parts = [p.replace("~1", "/").replace("~0", "~") for p in path[1:].split("/")]
        parent = result
        for token in parts[:-1]:
            parent = parent[_key(parent, token)]
        key = _key(parent, parts[-1], action == "add")
        if action == "remove":
            del parent[key]
        elif action == "add" and isinstance(parent, list):
            parent.insert(key, copy.deepcopy(op["value"]))
        else:
            parent[key] = copy.deepcopy(op["value"])
    return result


def edit_scene_diff(scene: dict[str, Any], ops: list[dict], render_after: bool = True, expect: dict | None = None) -> dict[str, Any]:
    try:
        new = apply_ops(scene, ops)
    except Exception as e:
        return {"status": "bad_patch", "error": str(e)}
    out: dict[str, Any] = {"status": "ok", "scene": new}
    if render_after:
        before, after = render_scene(scene, expect), render_scene(new, expect)
        out["render"] = after
        if before.get("status") == "ok" and after.get("status") == "ok":
            b, a = before["audit"]["perceptual"], after["audit"]["perceptual"]
            out["delta"] = {"lufs": round(a["integrated_lufs"] - b["integrated_lufs"], 2), "centroid_hz": round(a["spectral_centroid"]["mean_hz"] - b["spectral_centroid"]["mean_hz"], 1),
                            "score": round(after["audit"]["score"] - before["audit"]["score"], 3), "duration_s": round(after["duration_s"] - before["duration_s"], 3)}
    return out


def render_variants(scene: dict[str, Any], n: int = 4, expect: dict | None = None) -> dict[str, Any]:
    """Same scene, different seeds: different micro-timing, grain/bubble/noise realisations and repeat jitter."""
    rows = []
    for i in range(max(1, min(n, 12))):
        v = copy.deepcopy(scene)
        v["seed"] = int(scene.get("seed", 0)) + 1000 * (i + 1)
        r = render_scene(v, expect)
        rows.append({"seed": v["seed"], **({"wav_path": r["wav_path"], "score": r["audit"]["score"], "lufs": r["audit"]["perceptual"]["integrated_lufs"],
                                           "centroid_hz": r["audit"]["perceptual"]["spectral_centroid"]["mean_hz"], "hash": r["determinism_hash"]} if r["status"] == "ok" else r)})
    ok = [r for r in rows if "score" in r]
    return {"status": "ok" if ok else "failed", "variants": rows, "best_seed": max(ok, key=lambda r: r["score"])["seed"] if ok else None}


def audit_file(path: str | None = None, wav_base64: str | None = None, expect: dict | None = None) -> dict[str, Any]:
    if wav_base64:
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, "_upload.wav")
        with open(path, "wb") as f:
            f.write(base64.b64decode(wav_base64))
    if not path:
        raise ValueError("provide path or wav_base64")
    x, sr = read_wav(path)
    return audit_audio(x, sr, expect=expect)
