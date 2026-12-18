"""Perceptual agent audit: signal-integrity checks + perceptual metrics -> structured JSON scorecard."""
from __future__ import annotations

from typing import Any

import numpy as np

from .engine import SAMPLE_RATE, analyze_loudness


def _stft_mag(x: np.ndarray, n: int = 2048, hop: int = 512) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    win = np.hanning(n).astype(np.float32)
    idx = np.arange(0, len(x) - n + 1, hop)[:, None] + np.arange(n)[None, :]
    return np.abs(np.fft.rfft(x[idx] * win, axis=1))


def spectral_centroid_trajectory(mono: np.ndarray, sr: int = SAMPLE_RATE, points: int = 8) -> dict[str, Any]:
    """Brightness over time: energy-weighted centroid per STFT frame, summarised at `points` times."""
    mag = _stft_mag(mono)
    freqs = np.fft.rfftfreq(2048, 1 / sr)
    energy = mag.sum(axis=1)
    cen = (mag * freqs).sum(axis=1) / np.maximum(energy, 1e-9)
    active = energy > energy.max() * 1e-3 if energy.max() > 0 else np.zeros_like(energy, bool)
    times = np.arange(len(cen)) * 512 / sr + 1024 / sr
    if active.sum() < 2:
        return {"mean_hz": 0.0, "trend": "flat", "slope_oct_per_s": 0.0, "trajectory_hz": []}
    t, c = times[active], cen[active]
    grid = np.linspace(t[0], t[-1], points)
    traj = np.interp(grid, t, c)
    slope = float(np.polyfit(t, np.log2(np.maximum(c, 20.0)), 1)[0]) if len(t) > 2 else 0.0
    trend = "brightening" if slope > 0.15 else "darkening" if slope < -0.15 else "steady"
    w = energy[active]
    return {"mean_hz": float((c * w).sum() / w.sum()), "trend": trend, "slope_oct_per_s": slope,
            "trajectory_hz": [round(float(v), 1) for v in traj]}


def _envelope(mono: np.ndarray, sr: int, win_ms: float = 2.0) -> np.ndarray:
    n = max(int(sr * win_ms / 1000), 1)
    sq = np.convolve(mono.astype(np.float64) ** 2, np.ones(n) / n, mode="same")
    return np.sqrt(sq)


def audit_audio(stereo: np.ndarray, sr: int = SAMPLE_RATE, *, expect: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a scorecard. `expect` may hold: transient (bool), loop (bool), max_pre_onset_ms, lufs_target."""
    expect = expect or {}
    x = np.asarray(stereo, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    mono = x.mean(axis=1)
    loud = analyze_loudness(x)
    issues: list[str] = []
    warnings: list[str] = []
    peak = float(np.abs(x).max()) if x.size else 0.0
    silent = peak < 1e-4
    clip = int((np.abs(x) >= 0.9999).sum())
    dc = float(abs(mono.mean()))
    # click score: isolated second-difference outliers relative to the local activity floor
    d2 = np.abs(np.diff(mono, 2))
    k = int(sr * 0.005)
    local = np.convolve(d2, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    click = float(np.max(d2 / (8.0 * local + 1e-3 * max(peak, 1e-6)))) if len(d2) else 0.0
    click_score = float(min(click / 8.0, 1.0)) if peak > 0 else 0.0
    env = _envelope(mono, sr)
    emax = float(env.max()) if env.size else 0.0
    thr = emax * 10 ** (-50 / 20)
    on = int(np.argmax(env > thr)) if emax > 0 else 0
    pre_onset_ms = on / sr * 1000
    # onset sharpness: 10%->90% rise time to the first strong envelope peak and its steepest dB/ms slope
    first_peak = int(np.argmax(env[: on + int(0.5 * sr)] >= 0.7 * emax)) if emax > 0 else 0
    lo = np.where(env[: first_peak + 1] >= 0.1 * env[first_peak])[0] if emax > 0 else np.array([0])
    rise_ms = float((first_peak - (lo[0] if len(lo) else 0)) / sr * 1000)
    db = 20 * np.log10(np.maximum(env, 1e-6))
    steep = float(np.max(np.diff(db[max(on - 480, 0) : on + int(0.1 * sr)]) * sr / 1000)) if emax > 0 and on + 2 < len(db) else 0.0
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) if x[:, 0].std() > 1e-9 and x[:, 1].std() > 1e-9 else 1.0
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    width = float(np.sqrt((side**2).mean() / max((mid**2).mean(), 1e-12)))
    tail_idx = np.where(env > thr)[0]
    tail_silence_ms = float((len(env) - 1 - tail_idx[-1]) / sr * 1000) if len(tail_idx) else 0.0
    cen = spectral_centroid_trajectory(mono, sr)
    if silent:
        issues.append("silent output")
    if loud["true_peak_dbtp"] > -0.1:
        issues.append(f"true peak {loud['true_peak_dbtp']:.2f} dBTP exceeds -0.1")
    if clip:
        issues.append(f"{clip} samples at full scale")
    if dc > 0.01:
        issues.append(f"DC offset {dc:.4f}")
    if click_score > 0.9 and not expect.get("transient", True):
        issues.append(f"click score {click_score:.2f}")
    elif click_score > 0.9:
        warnings.append(f"sharp discontinuity (click score {click_score:.2f}); fine for percussive material")
    if pre_onset_ms > expect.get("max_pre_onset_ms", 60.0) and not silent:
        issues.append(f"pre-onset silence {pre_onset_ms:.0f} ms")
    if loud["lra"] > 20:
        warnings.append(f"very large loudness range {loud['lra']:.1f} LU")
    if "lufs_target" in expect and abs(loud["integrated_lufs"] - expect["lufs_target"]) > 2.0:
        warnings.append(f"integrated loudness {loud['integrated_lufs']:.1f} LUFS off target {expect['lufs_target']}")
    if expect.get("loop"):
        j = float(abs(mono[0] - mono[-1]))
        typical = float(np.mean(np.abs(np.diff(mono)))) if len(mono) > 1 else 0.0
        if j > 6.0 * typical + 0.02:  # jump larger than any ordinary sample-to-sample motion
            issues.append(f"loop seam discontinuity {j:.3f} (typical step {typical:.3f})")
    score = max(0.0, 1.0 - 0.35 * len(issues) - 0.08 * len(warnings))
    return {
        "verdict": "pass" if not issues else "fail",
        "score": round(score, 3),
        "issues": issues,
        "warnings": warnings,
        "signal": {"duration_s": round(len(x) / sr, 3), "true_peak_dbtp": round(loud["true_peak_dbtp"], 2),
                   "sample_peak_db": round(loud["sample_peak_db"], 2), "clipped_samples": clip, "dc_offset": round(dc, 5),
                   "click_score": round(click_score, 3), "pre_onset_silence_ms": round(pre_onset_ms, 1), "tail_silence_ms": round(tail_silence_ms, 1)},
        "perceptual": {"integrated_lufs": round(loud["integrated_lufs"], 2), "loudness_range_lu": round(loud["lra"], 2),
                       "short_term_max_lufs": round(loud["short_term_max_lufs"], 2), "momentary_max_lufs": round(loud["momentary_max_lufs"], 2),
                       "spectral_centroid": cen, "onset_rise_ms": round(rise_ms, 2), "onset_steepness_db_per_ms": round(steep, 2),
                       "stereo_correlation": round(corr, 3), "stereo_width": round(width, 3)},
    }
