"""`koto-mcp`: dependency-free Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0)."""
from __future__ import annotations

import json
import sys
import traceback
from typing import Any

from . import tools

PROTOCOL = "2024-11-05"
_obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
SCENE = {"type": "object", "description": "Scene Graph (see describe_dsl)"}
EXPECT = {"type": "object", "description": "audit expectations: transient, loop, max_pre_onset_ms, lufs_target"}
TOOLS: dict[str, tuple[str, dict, Any]] = {
    "describe_dsl": ("Describe the Scene Graph DSL, every sound preset with its parameters, and the JSON schema.", _obj({}), lambda a: tools.describe_dsl()),
    "plan_scene": ("Turn a natural-language prompt into a Scene Graph with the grammar-constrained neural planner (100% schema-valid; refuses speech/singing/animal vocals).",
                   _obj({"prompt": {"type": "string"}, "temperature": {"type": "number"}, "seed": {"type": "integer"}}, ["prompt"]),
                   lambda a: tools.plan_scene(a["prompt"], a.get("temperature", 0.0), a.get("seed"))),
    "render_scene": ("Render a Scene Graph to a 48 kHz stereo WAV and return the perceptual audit scorecard.",
                     _obj({"scene": SCENE, "expect": EXPECT, "include_audio_b64": {"type": "boolean"}}, ["scene"]),
                     lambda a: tools.render_scene(a["scene"], a.get("expect"), a.get("include_audio_b64", False))),
    "edit_scene_diff": ("Apply RFC 6902 add/replace/remove operations to a scene, re-render, and report the perceptual delta.",
                        _obj({"scene": SCENE, "ops": {"type": "array", "items": {"type": "object"}}, "render_after": {"type": "boolean"}, "expect": EXPECT}, ["scene", "ops"]),
                        lambda a: tools.edit_scene_diff(a["scene"], a["ops"], a.get("render_after", True), a.get("expect"))),
    "render_variants": ("Render N seed variants of a scene and rank them by audit score.", _obj({"scene": SCENE, "n": {"type": "integer"}, "expect": EXPECT}, ["scene"]),
                        lambda a: tools.render_variants(a["scene"], a.get("n", 4), a.get("expect"))),
    "audit_audio": ("Audit a WAV (path or base64): true peak, clipping, DC, click score, pre-onset silence, LUFS, LRA, centroid trajectory, onset sharpness, stereo correlation.",
                    _obj({"path": {"type": "string"}, "wav_base64": {"type": "string"}, "expect": EXPECT}), lambda a: tools.audit_file(a.get("path"), a.get("wav_base64"), a.get("expect"))),
}


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:  # notification
        return None
    ok = lambda r: {"jsonrpc": "2.0", "id": mid, "result": r}
    if method == "initialize":
        return ok({"protocolVersion": PROTOCOL, "capabilities": {"tools": {}}, "serverInfo": {"name": "koto", "version": "0.1.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{"name": n, "description": d, "inputSchema": s} for n, (d, s, _) in TOOLS.items()]})
    if method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
        try:
            res = TOOLS[name][2](params.get("arguments") or {})
            return ok({"content": [{"type": "text", "text": json.dumps(res, separators=(",", ":"))}], "isError": res.get("status") in ("invalid_scene", "bad_patch") if isinstance(res, dict) else False})
        except Exception as e:  # tool failure is reported to the agent, never crashes the server
            return ok({"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True, "_trace": traceback.format_exc()[-600:]})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            out = handle(json.loads(line))
        except json.JSONDecodeError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
