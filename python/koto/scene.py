"""Scene Graph DSL (Pydantic v2): multi-track timelines, relative anchoring, repeats,
automation curves, spatial trajectories and note-tuned resonators."""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

Shape = Literal["linear", "exponential", "ease_in_out", "s_curve"]
UNSUPPORTED_REASONS = ("human_speech", "singing", "animal_vocalization", "music_track", "other")


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point(_M):
    t: float = Field(ge=0, le=120)
    v: float
    shape: Shape = "linear"


Curve = Union[float, list[Point]]


class Anchor(_M):
    """Start this event relative to another event (`point` = its start or end)."""

    event_id: str
    offset_s: float = Field(default=0.0, ge=-30, le=60)
    point: Literal["start", "end"] = "start"


class Repeat(_M):
    count: int = Field(ge=1, le=64)
    interval_s: float = Field(ge=0.0, le=30)
    jitter: float = Field(default=0.0, ge=0.0, le=5.0, description="std-dev of timing jitter in seconds")
    gain_jitter_db: float = Field(default=0.0, ge=0.0, le=12.0)
    pitch_jitter_st: float = Field(default=0.0, ge=0.0, le=12.0)


class Spatial(_M):
    az_deg: Optional[Curve] = None
    el_deg: Optional[Curve] = None
    dist_m: Optional[Curve] = None
    x: Optional[Curve] = None
    y: Optional[Curve] = None
    z: Optional[Curve] = None
    doppler: bool = True


class Track(_M):
    id: str
    gain_db: float = Field(default=0.0, ge=-60, le=24)
    send_db: Optional[float] = Field(default=None, ge=-60, le=12)
    mute: bool = False


class Event(_M):
    id: Optional[str] = None
    track: str = "main"
    sound: str = Field(description="preset name, see describe_dsl")
    params: dict[str, Any] = Field(default_factory=dict)
    at_s: Optional[float] = Field(default=None, ge=0, le=120)
    anchor: Optional[Anchor] = None
    duration_s: Optional[float] = Field(default=None, gt=0, le=60)
    gain_db: float = Field(default=0.0, ge=-60, le=24)
    pitch: Optional[Union[str, float]] = Field(default=None, description="note name ('D4'), MIDI number or Hz")
    notes: Optional[list[Union[str, float]]] = None
    spatial: Optional[Spatial] = None
    repeat: Optional[Repeat] = None
    automation: dict[Literal["gain_db", "pitch_st", "cutoff_hz", "resonance"], Curve] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _timing(self) -> "Event":
        if self.at_s is not None and self.anchor is not None:
            raise ValueError("use either at_s or anchor, not both")
        return self


class Room(_M):
    rt60_s: float = Field(default=1.2, ge=0.05, le=20)
    size: float = Field(default=1.0, ge=0.2, le=6)
    damping: float = Field(default=0.45, ge=0, le=0.95)
    wet_db: float = Field(default=-14.0, ge=-60, le=6)
    predelay_ms: float = Field(default=0.0, ge=0, le=250)


class Master(_M):
    preset: Literal["game", "film", "web", "mobile", "none"] = "game"
    target_lufs: Optional[float] = Field(default=None, ge=-40, le=-6)
    ceiling_dbtp: Optional[float] = Field(default=None, ge=-12, le=0)
    max_boost_db: Optional[float] = Field(default=None, ge=0, le=48)


class Unsupported(_M):
    reason: Literal["human_speech", "singing", "animal_vocalization", "music_track", "other"]
    message: str = ""


class Scene(_M):
    version: Literal[1] = 1
    unsupported: Optional[Unsupported] = None
    seed: int = Field(default=0, ge=0, lt=2**63)
    duration_s: Optional[float] = Field(default=None, gt=0, le=120)
    loop: bool = False
    loop_xfade_s: float = Field(default=0.25, ge=0.01, le=5)
    tracks: list[Track] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    room: Optional[Room] = None
    master: Master = Field(default_factory=Master)

    @model_validator(mode="after")
    def _unique(self) -> "Scene":
        ids = [e.id for e in self.events if e.id]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate event ids")
        tr = [t.id for t in self.tracks]
        if len(tr) != len(set(tr)):
            raise ValueError("duplicate track ids")
        if self.unsupported is None and not self.events:
            raise ValueError("a supported scene needs at least one event")
        return self


class UnsupportedRequest(Exception):
    def __init__(self, reason: str, message: str = ""):
        super().__init__(f"unsupported request ({reason}): {message}")
        self.reason, self.message = reason, message
