"""`koto` command line: render scene JSON to WAV, audit WAVs, list presets, run demos."""
from __future__ import annotations

import argparse
import json
import sys

from . import audit_audio, render, write_wav
from .engine import read_wav
from .presets_core import REGISTRY


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="koto", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a Scene Graph JSON to WAV")
    r.add_argument("scene"); r.add_argument("out"); r.add_argument("--float32", action="store_true")
    a = sub.add_parser("audit", help="audit a WAV file")
    a.add_argument("wav")
    sub.add_parser("presets", help="list sound presets")
    st = sub.add_parser("studio", help="serve the web studio + plan/compile API")
    st.add_argument("--port", type=int, default=8765)
    d = sub.add_parser("demos", help="render and audit the six reference cues")
    d.add_argument("outdir", nargs="?", default="demo")
    ns = ap.parse_args(argv)
    if ns.cmd == "render":
        with open(ns.scene) as f:
            audio = render(json.load(f))
        write_wav(ns.out, audio.stereo, bits=32 if ns.float32 else 16)
        print(json.dumps(audit_audio(audio.stereo), indent=2))
    elif ns.cmd == "audit":
        x, sr = read_wav(ns.wav)
        print(json.dumps(audit_audio(x, sr), indent=2))
    elif ns.cmd == "presets":
        for k, (_, doc, params) in sorted(REGISTRY.items()):
            print(f"{k:<12} {doc}" + "".join(f"\n    {p}: {v}" for p, v in params.items()))
    elif ns.cmd == "studio":
        from .studio import serve
        serve(ns.port)
    else:
        from .demos import main as demos_main
        return demos_main(ns.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
