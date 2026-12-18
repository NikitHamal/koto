import json, os, shutil, subprocess, sys
import pytest
from koto import compile_scene
from koto.demos import DEMOS
from koto.engine import render_graph
from koto import tools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = {"seed": 3, "events": [{"id": "a", "sound": "ui", "params": {"kind": "confirm"}}, {"id": "b", "sound": "impact", "params": {"material": "glass"}, "anchor": {"event_id": "a", "offset_s": 0.5}}]}


def rpc(proc, i, method, params=None):
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n"); proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_mcp_stdio_end_to_end(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"), KOTO_OUT_DIR=str(tmp_path), KOTO_PLANNER_DIR="/nonexistent")
    p = subprocess.Popen([sys.executable, "-m", "koto.mcp_server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert rpc(p, 1, "initialize")["result"]["serverInfo"]["name"] == "koto"
        names = {t["name"] for t in rpc(p, 2, "tools/list")["result"]["tools"]}
        assert names == {"describe_dsl", "plan_scene", "render_scene", "edit_scene_diff", "render_variants", "audit_audio"}
        call = lambda i, n, a: json.loads(rpc(p, i, "tools/call", {"name": n, "arguments": a})["result"]["content"][0]["text"])
        d = call(3, "describe_dsl", {})
        assert "footstep" in d["sounds"] and "schema" in d
        r = call(4, "render_scene", {"scene": SCENE})
        assert r["status"] == "ok" and r["audit"]["verdict"] == "pass" and os.path.exists(r["wav_path"])
        e = call(5, "edit_scene_diff", {"scene": SCENE, "ops": [{"op": "add", "path": "/events/1/gain_db", "value": -12}]})
        assert e["status"] == "ok" and "delta" in e and e["scene"]["events"][1]["gain_db"] == -12
        v = call(6, "render_variants", {"scene": SCENE, "n": 3})
        assert len(v["variants"]) == 3 and v["best_seed"] is not None
        a = call(7, "audit_audio", {"path": r["wav_path"]})
        assert a["verdict"] == "pass"
        bad = call(8, "render_scene", {"scene": {"events": [{"sound": "nope"}]}})
        assert bad["status"] == "invalid_scene"
        ref = call(9, "render_scene", {"scene": {"unsupported": {"reason": "singing"}}})
        assert ref["status"] == "unsupported"
        pl = rpc(p, 10, "tools/call", {"name": "plan_scene", "arguments": {"prompt": "rain"}})["result"]
        assert pl["isError"] and "planner weights not found" in pl["content"][0]["text"]
    finally:
        p.kill()


def test_json_patch_ops():
    s = tools.apply_ops(SCENE, [{"op": "add", "path": "/events/-", "value": {"sound": "zap"}}, {"op": "remove", "path": "/events/0"}])
    assert [e["sound"] for e in s["events"]] == ["impact", "zap"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node/WASM build not available")
def test_wasm_matches_native_bit_exactly():
    pkg = os.environ.get("KOTO_WASM_NODE_PKG", os.path.join(ROOT, "web/pkg/koto_dsp_wasm.js"))
    out = subprocess.run(["node", os.path.join(ROOT, "scripts", "wasm_hashes.cjs"), pkg], capture_output=True, text=True, check=True).stdout.split("\n")
    wasm = dict(l.split() for l in out if l)
    assert set(wasm) == set(DEMOS)
    for name, scene in DEMOS.items():
        native = render_graph(compile_scene({k: v for k, v in scene.items() if v is not None})).hash_hex
        assert wasm[name] == native, f"{name}: wasm {wasm[name]} != native {native}"


def test_pages_assets_match_studio():
    from pathlib import Path
    web = Path(ROOT) / 'web'
    docs = Path(ROOT) / 'docs'
    assert (docs / 'index.html').read_text() == (web / 'index.html').read_text().replace(
        '<body>', '<body data-static="true">')
    for pattern in ('app.js', 'studio.css', 'pkg/*.wasm', 'pkg/*.js', 'runtime/*.js', 'examples/*.json'):
        for asset in web.glob(pattern):
            assert asset.read_bytes() == (docs / asset.relative_to(web)).read_bytes(), asset.name
    previews = json.loads((docs / 'examples/previews.json').read_text())
    assert [p['id'] for p in previews] == list(DEMOS)
    assert all(len(p['peaks']) == 20 and float(p['duration']) > 0 for p in previews)


@pytest.mark.parametrize('path', ['events/0', '/events/-1', '/events/01', '/events/9',
                                 '/events/0/missing', '/events/0/bad~2', ''])
def test_bad_patch_is_atomic(path):
    response = tools.edit_scene_diff(SCENE, [{'op': 'replace', 'path': '/seed', 'value': 9},
                                            {'op': 'replace', 'path': path, 'value': 1}], False)
    assert response['status'] == 'bad_patch'
    assert SCENE['seed'] == 3


def test_patch_escaped_keys_and_append_bounds():
    updated = tools.apply_ops({'a/b': {'~': []}}, [{'op': 'add', 'path': '/a~1b/~0/0', 'value': 4}])
    assert updated == {'a/b': {'~': [4]}}
    with pytest.raises(ValueError):
        tools.apply_ops(SCENE, [{'op': 'add', 'path': '/events/12', 'value': {}}])


@pytest.mark.skipif(shutil.which('node') is None, reason='Node unavailable')
def test_audio_runtime():
    subprocess.run(['node', os.path.join(ROOT, 'scripts/audio_runtime_test.mjs')], check=True)
