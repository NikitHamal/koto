"""`koto studio`: static web studio + tiny JSON API (plan / compile / presets). Rendering runs in-browser via WASM."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import compile_scene, tools

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "web")
MIME = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".css": "text/css", ".json": "application/json"}


def _parse_byte_range(range_header: str, total: int) -> tuple[int, int] | None:
    """Parse a single RFC 9110 byte range header into inclusive (start, end) offsets."""
    spec = range_header.strip()
    if total <= 0 or not spec.startswith("bytes="):
        return None
    range_set = spec[len("bytes="):].strip()
    if "," in range_set or "-" not in range_set:
        return None
    start_s, end_s = range_set.split("-", 1)
    start_s, end_s = start_s.strip(), end_s.strip()
    if not start_s and not end_s:
        return None
    if start_s and not (start_s.isascii() and start_s.isdigit()):
        return None
    if end_s and not (end_s.isascii() and end_s.isdigit()):
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(0, total - suffix)
        end = total - 1
    else:
        start = int(start_s)
        if start >= total:
            return None
        end = total - 1 if not end_s else min(int(end_s), total - 1)
        if start > end:
            return None
    return start, end


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/api/presets":
            return self._send(200, json.dumps(tools.describe_dsl()["sounds"]).encode(), "application/json")
        rel = "index.html" if path == "/" else path.lstrip("/")
        web_root = os.path.normpath(WEB)
        full = os.path.normpath(os.path.join(web_root, rel))
        if not full.startswith(web_root + os.sep) or not os.path.isfile(full):
            return self._send(404, b"not found", "text/plain")
        ctype = MIME.get(os.path.splitext(full)[1], "application/octet-stream")
        range_header = self.headers.get("Range")
        if range_header is not None:
            total = os.path.getsize(full)
            parsed = _parse_byte_range(range_header, total)
            if parsed is None:
                return self._send(
                    416,
                    b"",
                    "text/plain",
                    {"Accept-Ranges": "bytes", "Content-Range": f"bytes */{total}"},
                )
            start, end = parsed
            with open(full, "rb") as f:
                f.seek(start)
                chunk = f.read(end - start + 1)
            return self._send(
                206,
                chunk,
                ctype,
                {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{total}"},
            )
        with open(full, "rb") as f:
            self._send(200, f.read(), ctype, {"Accept-Ranges": "bytes"})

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
