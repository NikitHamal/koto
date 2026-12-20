"""Tests for HTTP Range support in koto.studio."""
from __future__ import annotations

import http.client
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from koto import studio

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "docs" / "models" / "koto-nano" / "koto_nano_flow.onnx"


@pytest.fixture()
def studio_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Start a ThreadingHTTPServer using studio.Handler backed by tmp_path."""
    web_dir = tmp_path / "web"
    web_dir.mkdir()
    sample = bytes(range(256)) * 4  # 1024 bytes with distinct values per offset
    (web_dir / "sample.bin").write_bytes(sample)
    (web_dir / "empty.bin").write_bytes(b"")
    # Sibling directory with matching prefix to verify traversal check
    sibling_dir = tmp_path / "web_secret"
    sibling_dir.mkdir()
    (sibling_dir / "secret.txt").write_bytes(b"top-secret")

    monkeypatch.setattr(studio, "WEB", str(web_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, sample
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _get(port: int, path: str, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, dict(resp.getheaders()), body
    finally:
        conn.close()


def test_full_get_includes_accept_ranges(studio_server):
    port, sample = studio_server
    status, headers, body = _get(port, "/sample.bin")
    assert status == 200
    assert headers.get("Accept-Ranges") == "bytes"
    assert headers.get("Content-Length") == str(len(sample))
    assert body == sample


@pytest.mark.parametrize(
    "range_header, expected_start, expected_end",
    [
        ("bytes=0-19", 0, 19),
        ("bytes=20-511", 20, 511),
        ("bytes=1000-1023", 1000, 1023),
        ("bytes=1023-1023", 1023, 1023),
        ("bytes=1000-", 1000, 1023),
        ("bytes=-24", 1000, 1023),
        ("bytes=900-5000", 900, 1023),
    ],
)
def test_valid_byte_ranges_return_206(studio_server, range_header, expected_start, expected_end):
    port, sample = studio_server
    total = len(sample)
    status, headers, body = _get(port, "/sample.bin", {"Range": range_header})
    expected = sample[expected_start : expected_end + 1]
    assert status == 206
    assert headers.get("Accept-Ranges") == "bytes"
    assert headers.get("Content-Range") == f"bytes {expected_start}-{expected_end}/{total}"
    assert headers.get("Content-Length") == str(len(expected))
    assert body == expected


@pytest.mark.parametrize(
    "bad_range",
    [
        "bytes=1024-1030",
        "bytes=99999-100000",
        "bytes=50-20",
        "bytes=abc-def",
        "bytes=-",
        "bytes=-0",
        "bytes=0-10,20-30",
        "items=0-10",
    ],
)
def test_invalid_or_oob_ranges_return_416(studio_server, bad_range):
    port, sample = studio_server
    total = len(sample)
    status, headers, body = _get(port, "/sample.bin", {"Range": bad_range})
    assert status == 416
    assert headers.get("Accept-Ranges") == "bytes"
    assert headers.get("Content-Range") == f"bytes */{total}"
    assert body == b""


def test_empty_file_range_returns_416(studio_server):
    port, _ = studio_server
    status, headers, body = _get(port, "/empty.bin", {"Range": "bytes=0-0"})
    assert status == 416
    assert headers.get("Content-Range") == "bytes */0"
    assert body == b""


@pytest.mark.parametrize("path", ["/../web_secret/secret.txt", "/../../etc/passwd"])
def test_path_traversal_blocked_with_range_header(studio_server, path):
    port, _ = studio_server
    status, _, _ = _get(port, path, {"Range": "bytes=0-5"})
    assert status == 404


def test_range_slices_against_real_koto_nano_model(monkeypatch: pytest.MonkeyPatch):
    """Verify exact header, middle, and tail slices over HTTP against koto_nano_flow.onnx."""
    assert MODEL_PATH.is_file(), f"Missing {MODEL_PATH}"
    monkeypatch.setattr(studio, "WEB", str(MODEL_PATH.parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        total = MODEL_PATH.stat().st_size
        assert total > 65_536

        with open(MODEL_PATH, "rb") as f:
            expected_head = f.read(64)
            mid_start = total // 2
            f.seek(mid_start)
            expected_mid = f.read(25_600)
            tail_len = 128
            f.seek(total - tail_len)
            expected_tail = f.read(tail_len)

        # 64-byte header slice
        st, hdrs, header_bytes = _get(port, "/koto_nano_flow.onnx", {"Range": "bytes=0-63"})
        assert st == 206
        assert hdrs["Content-Range"] == f"bytes 0-63/{total}"
        assert header_bytes == expected_head

        # 25,600-byte middle slice
        mid_end = mid_start + 25_600 - 1
        st, hdrs, mid_bytes = _get(
            port, "/koto_nano_flow.onnx", {"Range": f"bytes={mid_start}-{mid_end}"}
        )
        assert st == 206
        assert hdrs["Content-Range"] == f"bytes {mid_start}-{mid_end}/{total}"
        assert mid_bytes == expected_mid

        # 128-byte suffix slice
        st, hdrs, tail_bytes = _get(port, "/koto_nano_flow.onnx", {"Range": f"bytes=-{tail_len}"})
        assert st == 206
        assert hdrs["Content-Range"] == f"bytes {total - tail_len}-{total - 1}/{total}"
        assert tail_bytes == expected_tail
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
