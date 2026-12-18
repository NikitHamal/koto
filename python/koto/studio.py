"""`koto studio`: static web studio + tiny JSON API (plan / compile / presets). Rendering runs in-browser via WASM."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import compile_scene, tools

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "web")
MIME = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".css": "text/css", ".json": "application/json"}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/api/presets":
            return self._send(200, json.dumps(tools.describe_dsl()["sounds"]).encode(), "application/json")
        rel = "index.html" if path == "/" else path.lstrip("/")
        full = os.path.normpath(os.path.join(WEB, rel))
        if not full.startswith(WEB) or not os.path.isfile(full):
            return self._send(404, b"not found", "text/plain")
        with open(full, "rb") as f:
            self._send(200, f.read(), MIME.get(os.path.splitext(full)[1], "application/octet-stream"))

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/api/plan":
                res = tools.plan_scene(body["prompt"], body.get("temperature", 0.0), body.get("seed"))
            elif self.path == "/api/compile":
                res = {"graph": compile_scene(body["scene"])}
            else:
                return self._send(404, b"{}", "application/json")
            self._send(200, json.dumps(res).encode(), "application/json")
        except Exception as e:
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"[:1500]}).encode(), "application/json")

    def log_message(self, *a) -> None:
        pass


def serve(port: int = 8765) -> None:
    print(f"koto studio on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", 8765)))
