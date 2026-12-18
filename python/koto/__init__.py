"""koto: real-time compositional text-to-SFX and procedural audio engine."""
from __future__ import annotations

from typing import Any

from .audit import audit_audio
from .compiler import compile_scene
from .engine import SAMPLE_RATE, Audio, render_graph, write_wav
from .scene import Scene, UnsupportedRequest

__version__ = "0.1.0"


def render(scene: Scene | dict[str, Any]) -> Audio:
    """Compile a Scene Graph and render it with the Rust core."""
    return render_graph(compile_scene(scene))


__all__ = ["Scene", "UnsupportedRequest", "Audio", "SAMPLE_RATE", "render", "render_graph", "compile_scene", "audit_audio", "write_wav"]
