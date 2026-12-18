"""Thin numpy wrapper over the native Rust renderer, plus WAV I/O (no external deps)."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np


SAMPLE_RATE = 48_000


@dataclass
class Audio:
    """Stereo 48 kHz float32 audio plus the engine-side loudness analysis."""

    left: np.ndarray
    right: np.ndarray
    sample_rate: int
    _analysis: dict[str, float]
    hash_hex: str

    @property
    def analysis(self) -> dict[str, float]:
        """BS.1770 loudness / LRA / true-peak (computed on first access)."""
        if not self._analysis:
            self._analysis = analyze_loudness(self.stereo)
        return self._analysis

    @property
    def stereo(self) -> np.ndarray:
        return np.stack([self.left, self.right], axis=1)

    @property
    def duration_s(self) -> float:
        return len(self.left) / self.sample_rate


def render_graph(graph: dict[str, Any]) -> Audio:
    """Render a *flat render graph* (see docs/architecture.md) with the Rust core."""
    from . import _native  # lazy: planner/training code runs without the Rust extension

    left, right, sr, analysis, h = _native.render_json(json.dumps({"analyze": False, **graph}, separators=(",", ":")))
    return Audio(
        np.frombuffer(left, dtype="<f4").copy(),
        np.frombuffer(right, dtype="<f4").copy(),
        sr,
        {},
        f"{h:016x}",
    )


def analyze_loudness(stereo: np.ndarray) -> dict[str, float]:
    from . import _native

    s = np.ascontiguousarray(stereo, dtype="<f4")
    return json.loads(_native.analyze(s[:, 0].tobytes(), s[:, 1].tobytes()))


def write_wav(path: str, stereo: np.ndarray, sample_rate: int = SAMPLE_RATE, bits: int = 16) -> None:
    """Write 16-bit PCM (deterministic TPDF dither) or 32-bit float WAV."""
    x = np.asarray(stereo, dtype=np.float32)
    if bits == 32:
        data, fmt, bps = x.astype("<f4").tobytes(), 3, 32
    else:
        rng = np.random.default_rng(0)
        d = (rng.random(x.shape) - rng.random(x.shape)) / 32768.0
        data = np.clip(np.round((x + d) * 32767.0), -32768, 32767).astype("<i2").tobytes()
        fmt, bps = 1, 16
    ch = x.shape[1]
    hdr = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, fmt, ch, sample_rate, sample_rate * ch * bps // 8, ch * bps // 8, bps
    ) + b"data" + struct.pack("<I", len(data))
    with open(path, "wb") as f:
        f.write(hdr + data)


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with open(path, "rb") as f:
        b = f.read()
    pos, fmt, ch, sr, bps = 12, 1, 2, SAMPLE_RATE, 16
    while pos + 8 <= len(b):
        cid, size = b[pos : pos + 4], struct.unpack("<I", b[pos + 4 : pos + 8])[0]
        body = b[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt, ch, sr, _, _, bps = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            if fmt == 3:
                x = np.frombuffer(body, dtype="<f4")
            else:
                x = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
            return x.reshape(-1, ch), sr
        pos += 8 + size + (size & 1)
    raise ValueError("no data chunk")
