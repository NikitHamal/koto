/**
 * Koto client-side Scene Graph compiler and physics presets (ES module).
 * Compiles typed Koto Scene Graph JSON into the flat render graph consumed by koto_dsp_wasm.
 */

const NOTE_SEMI = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

export function noteHz(p, fallback = 440.0) {
  if (p === null || p === undefined) return fallback;
  if (typeof p === "number" && Number.isFinite(p)) {
    return p <= 127 ? 440.0 * Math.pow(2, (p - 69) / 12) : p;
  }
  const s = String(p).trim();
  const num = Number(s);
  if (!Number.isNaN(num) && s !== "") {
    return num <= 127 ? 440.0 * Math.pow(2, (num - 69) / 12) : num;
  }
  const m = /^([A-Ga-g])([#b]?)(-?\d)$/.exec(s);
  if (!m) return fallback;
  const semi = NOTE_SEMI[m[1].toUpperCase()] + (m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0);
  const midi = (Number(m[3]) + 1) * 12 + semi;
  return 440.0 * Math.pow(2, (midi - 69) / 12);
}

// Deterministic seeded PRNG (SplitMix32 + Box-Muller Gaussian)
function hashStr(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function makeRng(seed, key, k) {
  let a = ((seed | 0) ^ Math.imul(hashStr(key), 0x9e3779b1) ^ Math.imul((k + 1) | 0, 0x85ebca6b)) >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = (mean = 0, std = 1) => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return mean + std * v;
    }
    let u = 0, v = 0;
    while (u <= 1e-12) u = uniform();
    v = uniform();
    const r = Math.sqrt(-2.0 * Math.log(u));
    const th = 2.0 * Math.PI * v;
    spare = r * Math.sin(th);
    return mean + std * (r * Math.cos(th));
  };
  return { uniform, normal };
}

function curve(...pts) {
  let shape = "linear";
  if (pts.length && typeof pts[pts.length - 1] === "string") {
    shape = pts.pop();
  }
  return pts.map((pt) => ({
    t: pt[0],
    v: pt[1],
    shape: pt.length > 2 ? pt[2] : shape,
  }));
}

const NOISE = (decay, color = "white", amp = 1.0, attack = 0.0) => ({
  type: "noise_burst",
  color,
  decay_s: decay,
  attack_s: attack,
  amp,
});

const MODAL = (material, hz, t60_s, modes = 10, brightness = 0.5) => ({
  type: "modal",
  material,
  hz,
  t60_s,
  modes,
  brightness,
});

function voice(exciter, {
  start = 0.0,
  dur = 0.2,
  tail = 0.0,
  gain = 0.0,
  send = -18.0,
  pan = 0.0,
  body = null,
  filt = null,
  auto = null,
} = {}) {
  const v = {
    start_s: start,
    duration_s: dur,
    tail_s: tail,
    gain_db: gain,
    send_db: send,
    pan,
    exciter,
  };
  if (body) v.body = body;
  if (filt) v.filter = filt;
  if (auto) v.auto = auto;
  return v;
}

function wide(vs) {
  const out = [];
  for (const v of vs) {
    out.push({ ...v, pan: -0.68, gain_db: v.gain_db - 2.0 });
    out.push({ ...v, pan: 0.68, gain_db: v.gain_db - 2.0 });
  }
  return out;
}

class Ctx {
  constructor(params, rng, pitch = null, notes = [], duration = null) {
    this.params = params || {};
    this.rng = rng;
    this.pitch = pitch;
    this.notes = notes;
    this.duration = duration;
  }
  p(name, fallback) {
    return this.params[name] !== undefined && this.params[name] !== null ? this.params[name] : fallback;
  }
  f(name, fallback, lo, hi) {
    const raw = Number(this.p(name, fallback));
    const v = Number.isFinite(raw) ? raw : fallback;
    return Math.max(lo, Math.min(hi, v));
  }
  jit(amount) {
    return 1.0 + (this.rng.uniform() * 2 - 1) * amount;
  }
}

export const PRESETS = {
  impact(c) {
    const mat = c.p("material", "metal");
    const size = c.f("size", 1.0, 0.1, 3.0);
    const hard = c.f("hardness", 0.6, 0.0, 1.0);
    const base = { metal: 480, glass: 1350, wood: 290, stone: 230, plastic: 410, membrane: 105, bar: 620, bell: 390 }[mat] || 480;
    let t60 = { metal: 1.65, glass: 1.05, wood: 0.24, stone: 0.14, plastic: 0.11, membrane: 0.38, bar: 1.85, bell: 4.2 }[mat] || 0.5;
    const hz = ((c.pitch || base) / Math.pow(size, 0.72)) * c.jit(0.04);
    t60 = t60 * Math.pow(size, 0.52) * c.jit(0.05);
    const subHz = Math.max(48.0, Math.min(140.0, hz * 0.28));
    const vs = [
      voice({ type: "impulse", amp: 0.9 }, { dur: 0.002, tail: Math.min(0.28, t60 * 0.6 + 0.08), gain: -7 + 2 * (1 - hard), body: MODAL("membrane", subHz, 0.14 * Math.pow(size, 0.4), 5, 0.25), send: -14 }),
      voice({ type: "impulse", amp: 1.0 }, { dur: 0.002, tail: t60, gain: -5, body: MODAL(mat, hz, t60, 14, 0.25 + 0.7 * hard), send: -11 }),
      voice(NOISE(0.004 + 0.014 * (1 - hard), hard < 0.5 ? "pink" : "white", 0.55 * hard + 0.18), { dur: 0.032, gain: -10, filt: { mode: "bandpass", cutoff_hz: 1200 + 4200 * hard, q: 0.75 }, send: -17 }),
    ];
    if (["metal", "glass", "bell", "bar"].includes(mat)) {
      vs.push(voice({ type: "impulse", amp: 0.45 }, { start: 0.0004, dur: 0.002, tail: t60 * 0.9, gain: -12, body: MODAL(mat, hz * 1.0035, t60 * 0.88, 10, 0.35 + 0.6 * hard), send: -11 }));
    }
    return [vs, t60 + 0.08];
  },

  footstep(c) {
    const s = c.p("surface", "concrete");
    const w = c.f("weight", 1.0, 0.3, 2.0);
    const j = c.jit(0.07);
    const thump = { concrete: ["stone", 165, 0.085], wood: ["wood", 130, 0.16], tile: ["glass", 290, 0.09], metal: ["metal", 215, 0.28] }[s];
    const vs = [];
    const toeT = 0.078 / Math.pow(w, 0.28);
    for (const [k, [t0, g]] of [[0, [0.0, 0.0]], [1, [toeT, -4.5]]]) {
      if (thump) {
        const [mat, hz, ring] = thump;
        vs.push(voice({ type: "impulse", amp: 1.0 }, { start: t0, dur: 0.002, tail: 0.14, gain: g - 3 + 2.5 * (w - 1), body: MODAL("membrane", ((k === 0 ? 72 : 88) * j) / Math.pow(w, 0.22), 0.09, 5, 0.22), send: -14 }));
        vs.push(voice({ type: "impulse", amp: 0.9 }, { start: t0 + 0.001, dur: 0.002, tail: ring + 0.05, gain: g - (s === "metal" ? 8 : 5), body: MODAL(mat, (hz * j * (k ? 1.22 : 1.0)) / Math.pow(w, 0.25), ring, 9, s === "wood" ? 0.38 : 0.48), send: -13 }));
        vs.push(voice(NOISE(k === 0 ? 0.024 : 0.032, "pink", 0.45, 0.003), { start: t0, dur: 0.055, gain: g - 9, filt: { mode: "bandpass", cutoff_hz: (s === "wood" ? 1600 : 2400) * j, q: 0.75 }, send: -18 }));
        if (s === "concrete" || s === "tile") {
          vs.push(voice({ type: "granular", rate: 420, jitter: 1.0, amp_var: 0.9, grain_s: 0.003 }, { start: t0 + 0.004, dur: 0.045, gain: g - 19, filt: { mode: "bandpass", cutoff_hz: 3600 * j, q: 0.9 }, send: -20 }));
        }
      } else if (s === "gravel") {
        vs.push(voice({ type: "impulse", amp: 0.8 }, { start: t0, dur: 0.002, tail: 0.1, gain: g - 7 + 2 * (w - 1), body: MODAL("membrane", 82 * j, 0.08, 4, 0.2), send: -16 }));
        vs.push(voice({ type: "granular", rate: 480, jitter: 1.0, amp_var: 0.9, grain_s: 0.007 }, { start: t0, dur: 0.13, gain: g - 11, body: MODAL("stone", 1350 * j, 0.035, 6, 0.55), auto: { gain_db: curve([0, -8], [0.028, 0], [0.13, -34], "exponential") }, send: -16 }));
        vs.push(voice({ type: "granular", rate: 950, jitter: 1.0, amp_var: 0.95, grain_s: 0.0035 }, { start: t0 + 0.006, dur: 0.12, gain: g - 14, filt: { mode: "bandpass", cutoff_hz: 3800 * j, q: 0.65 }, auto: { gain_db: curve([0, -6], [0.03, 0], [0.12, -32], "exponential") }, send: -18 }));
      } else {
        const hz = s === "snow" ? 1900 : 1050;
        vs.push(voice(NOISE(0.068, "pink", 0.85, 0.008), { start: t0, dur: 0.13, gain: g - 7, filt: { mode: "bandpass", cutoff_hz: hz * j, q: 0.55 }, send: -18 }));
        if (s === "snow") {
          vs.push(voice({ type: "granular", rate: 720, jitter: 1.0, amp_var: 0.9, grain_s: 0.003 }, { start: t0, dur: 0.13, gain: g - 14, filt: { mode: "highpass", cutoff_hz: 3800, q: 0.7 }, send: -20 }));
        } else {
          vs.push(voice({ type: "granular", rate: 240, jitter: 1.0, amp_var: 0.95, grain_s: 0.005 }, { start: t0 + 0.01, dur: 0.12, gain: g - 18, filt: { mode: "bandpass", cutoff_hz: 4400 * j, q: 0.7 }, send: -20 }));
        }
      }
    }
    if (s === "grass" || s === "snow") {
      const load = Math.pow(w, 0.3);
      const span = 0.095 / load;
      const center = ((s === "snow" ? 480 : 330) * j) / load;
      vs.push(voice(NOISE(0.045, "pink", 0.8, 0.012), {
        start: 0.018 / load, dur: span, gain: -14 + 6 * (w - 1), send: -22,
        filt: { mode: "bandpass", cutoff_hz: center, q: 0.85 },
        auto: { cutoff_hz: curve([0, center], [span, center * 0.45]), gain_db: curve([0, -12], [span * 0.35, 0], [span, -60]) },
      }));
    }
    return [vs, 0.36];
  },

  door(c) {
    const a = c.p("action", "slam");
    const mat = c.p("wood", true) ? "wood" : "metal";
    if (a === "creak") {
      const d = c.duration || 1.2;
      const hz = (c.pitch || 290) * c.jit(0.05);
      const vel = curve([0, 0.08], [d * 0.28, 0.75, "ease_in_out"], [d * 0.55, 0.95, "ease_in_out"], [d * 0.82, 0.45], [d, 0.1]);
      return [[
        voice({ type: "friction", velocity: vel, pressure: 0.72, roughness: 0.62, grain_hz: 52, amp: 0.85 }, { dur: d, tail: 0.3, gain: -9, body: MODAL(mat, hz, 0.32, 8, 0.52), send: -14 }),
        voice({ type: "friction", velocity: vel, pressure: 0.55, roughness: 0.45, grain_hz: 125, amp: 0.45 }, { dur: d, tail: 0.22, gain: -17, body: MODAL("metal", hz * 3.1, 0.16, 6, 0.7), send: -16 }),
      ], d + 0.32];
    }
    if (a === "knock") {
      const vs = [];
      for (let k = 0; k < 3; k++) {
        const t0 = 0.145 * k + (k === 2 ? 0.015 : 0.0);
        const g = -4 - 1.5 * k;
        vs.push(voice({ type: "impulse", amp: 1.0 }, { start: t0, dur: 0.002, tail: 0.24, gain: g, body: MODAL("wood", 175 * c.jit(0.03), 0.22, 9, 0.48), send: -12 }));
        vs.push(voice({ type: "impulse", amp: 0.75 }, { start: t0, dur: 0.002, tail: 0.14, gain: g - 4, body: MODAL("membrane", 88 * c.jit(0.04), 0.11, 5, 0.25), send: -14 }));
        vs.push(voice(NOISE(0.012, "pink", 0.35), { start: t0, dur: 0.022, gain: g - 11, filt: { mode: "bandpass", cutoff_hz: 1400, q: 0.9 }, send: -16 }));
      }
      return [vs, 0.72];
    }
    const big = a === "slam";
    const hit = big ? 0.042 : 0.025;
    const vs = [
      voice({ type: "turbulence", center_hz: 260, q: 0.9, gust: 0.3, amp: 0.7 }, {
        start: 0.0, dur: hit + 0.015, gain: big ? -14 : -22, filt: { mode: "lowpass", cutoff_hz: 550, q: 0.7 },
        auto: { gain_db: curve([0, -24], [hit, 0, "exponential"], [hit + 0.015, -36]) }, send: -18,
      }),
      voice({ type: "impulse", amp: 1.0 }, { start: hit, dur: 0.002, tail: big ? 0.85 : 0.42, gain: big ? -3 : -7, body: MODAL(mat === "wood" ? "membrane" : "metal", 58 * c.jit(0.05), big ? 0.65 : 0.3, 9, 0.38), send: -8 }),
      voice(NOISE(big ? 0.065 : 0.04, "brown", 1.0, 0.002), { start: hit, dur: 0.11, gain: big ? -5 : -13, filt: { mode: "lowpass", cutoff_hz: big ? 850 : 650, q: 0.75 }, send: -11 }),
      voice({ type: "impulse", amp: 0.95 }, { start: hit + 0.003, dur: 0.002, tail: 0.32, gain: big ? -8 : -11, body: MODAL(mat, 215 * c.jit(0.04), 0.24, 9, 0.72), send: -10 }),
      voice({ type: "impulse", amp: 0.8 }, { start: hit + 0.007, dur: 0.001, tail: 0.09, gain: big ? -12 : -10, body: MODAL("metal", 1850 * c.jit(0.05), 0.065, 6, 0.78), send: -16 }),
    ];
    if (big) {
      vs.push(voice({ type: "granular", rate: 85, jitter: 1.0, amp_var: 0.85, grain_s: 0.0045 }, {
        start: hit + 0.028, dur: 0.19, gain: -20, body: MODAL("metal", 2200, 0.08, 5, 0.68),
        auto: { gain_db: curve([0, 0], [0.19, -28, "exponential"]) }, send: -16,
      }));
    }
    return [vs, big ? 1.15 : 0.62];
  },

  scrape(c) {
    const d = c.duration || 0.9;
    const sp = c.f("speed", 1.0, 0.05, 2.0);
    const pr = c.f("pressure", 0.6, 0.0, 1.0);
    const mat = c.p("material", "metal");
    const hz = (c.pitch || { metal: 1150, glass: 2050, wood: 460, stone: 680, plastic: 880 }[mat] || 900) * c.jit(0.05);
    const vel = curve([0, 0.0], [d * 0.18, sp], [d * 0.82, sp * 0.85], [d, 0.0], "ease_in_out");
    return [[
      voice({ type: "friction", velocity: vel, pressure: pr, roughness: 0.68, grain_hz: 380, amp: 0.55 }, { dur: d, tail: 0.25, gain: -12, body: MODAL(mat, hz, 0.16, 9, 0.6), send: -16 }),
      voice({ type: "granular", rate: 140 + 280 * sp, jitter: 1.0, amp_var: 0.9, grain_s: 0.003 }, {
        dur: d, gain: -21 + 4 * pr, filt: { mode: "bandpass", cutoff_hz: hz * 2.2, q: 0.9 },
        auto: { gain_db: curve([0, -18], [d * 0.2, 0], [d * 0.85, -3], [d, -26]) }, send: -18,
      }),
    ], d + 0.25];
  },

  mechanical(c) {
    const k = c.p("kind", "click");
    const d = c.duration || 0.6;
    if (["click", "switch", "latch"].includes(k)) {
      const n = k === "latch" ? 3 : 2;
      const vs = [];
      for (let i = 0; i < n; i++) {
        const t0 = 0.022 * i * (1 + (k === "latch" ? 1 : 0));
        vs.push(voice({ type: "impulse" }, { start: t0, dur: 0.001, tail: 0.075, gain: -4 - 3 * i, body: MODAL(k === "latch" ? "metal" : "plastic", (k === "click" ? 1750 : 980) * c.jit(0.04) * (i ? 1.22 : 1), 0.048, 7, 0.78), send: -19 }));
        vs.push(voice({ type: "impulse", amp: 0.6 }, { start: t0, dur: 0.001, tail: 0.05, gain: -11 - 2 * i, body: MODAL("membrane", 220 * c.jit(0.05), 0.04, 4, 0.3), send: -20 }));
      }
      return [vs, 0.3];
    }
    if (k === "servo") {
      const f0 = (c.pitch || 360) * c.jit(0.03);
      const pit = curve([0, 0], [0.09, 7, "s_curve"], [d * 0.78, 7], [d, 1, "ease_in_out"]);
      const env = curve([0, -30], [0.05, 0], [d * 0.85, -2], [d, -42], "exponential");
      return [[
        voice({ type: "osc", wave: "saw", hz: f0, unison: 3, detune_cents: 7, amp: 0.5 }, { dur: d, gain: -11, filt: { mode: "bandpass", cutoff_hz: f0 * 2.8, q: 2.4 }, auto: { pitch_st: pit, gain_db: env }, send: -18 }),
        voice({ type: "granular", rate: f0 * 0.5, jitter: 0.12, grain_s: 0.002 }, { dur: d, gain: -21, body: MODAL("metal", 2100, 0.03, 5, 0.65), auto: { gain_db: env }, send: -20 }),
        voice(NOISE(d, "pink", 0.2), { dur: d, gain: -21, filt: { mode: "highpass", cutoff_hz: 2800, q: 0.7 } }),
      ], d + 0.05];
    }
    const f0 = (c.pitch || (k === "motor" ? 62 : 135)) * c.jit(0.03);
    const env = curve([0, -18], [0.08, 0, "ease_in_out"], [d * 0.9, 0], [d, -26, "ease_in_out"]);
    return [[
      voice({ type: "osc", wave: "saw", hz: f0, unison: 3, detune_cents: 11, amp: 0.55 }, { dur: d, gain: -10, filt: { mode: "lowpass", cutoff_hz: 850, q: 1.3 }, auto: { gain_db: env }, send: -18 }),
      voice({ type: "osc", wave: "triangle", hz: f0 * 2.0, unison: 2, detune_cents: 6, amp: 0.35 }, { dur: d, gain: -15, filt: { mode: "bandpass", cutoff_hz: f0 * 5, q: 1.8 }, auto: { gain_db: env }, send: -18 }),
      voice({ type: "granular", rate: f0 * 2, jitter: 0.12, grain_s: 0.0025 }, { dur: d, gain: -22, body: MODAL("metal", 1750, 0.05, 5, 0.6), auto: { gain_db: env }, send: -20 }),
      voice({ type: "turbulence", center_hz: 420, q: 0.9, gust: 0.25, amp: 0.35 }, { dur: d, gain: -20, auto: { gain_db: env }, send: -20 }),
    ], d + 0.1];
  },

  rustle(c) {
    const d = c.duration || 0.8;
    const it = c.f("intensity", 0.5, 0.0, 1.0);
    const mat = c.p("material", "cloth");
    const hz = { cloth: 2800, leaves: 4800, paper: 3900 }[mat] || 3500;
    const env = curve([0, -16], [d * 0.28, 0], [d * 0.72, -3], [d, -24], "ease_in_out");
    return [[
      voice({ type: "granular", rate: 45 + 240 * it, jitter: 1.0, amp_var: 0.95, grain_s: 0.009 }, { dur: d, gain: -11, filt: { mode: "bandpass", cutoff_hz: hz, q: 0.55 }, auto: { gain_db: env }, send: -18 }),
      voice({ type: "turbulence", center_hz: hz * 0.45, q: 0.8, gust: 0.65, amp: 0.45 }, { dur: d, gain: -18 + 4 * it, auto: { gain_db: env }, send: -20 }),
    ], d + 0.05];
  },

  whoosh(c) {
    const d = c.duration || (0.95 - 0.5 * c.f("speed", 0.5, 0, 1));
    const tone = c.f("tone", 0.5, 0, 1);
    const f0 = 220 + 680 * tone;
    const f1 = 1300 + 4400 * tone;
    const env = curve([0, -38], [d * 0.48, 0, "s_curve"], [d, -42, "ease_in_out"]);
    return [[
      voice({ type: "turbulence", center_hz: 240 + 180 * tone, q: 1.1, gust: 0.45, amp: 1.0 }, {
        dur: d, gain: -6, filt: { mode: "lowpass", cutoff_hz: 180 + 250 * tone, q: 1.1 },
        auto: { cutoff_hz: curve([0, 180 + 220 * tone], [d * 0.5, 650 + 650 * tone, "ease_in_out"], [d, 160 + 180 * tone]), gain_db: env }, send: -16,
      }),
      voice({ type: "turbulence", center_hz: 900, q: 1.4, gust: 0.35, amp: 0.9 }, {
        dur: d, gain: -7, filt: { mode: "bandpass", cutoff_hz: f0, q: 1.25 },
        auto: { cutoff_hz: curve([0, f0], [d * 0.52, f1, "ease_in_out"], [d, f0 * 0.75]), gain_db: env }, send: -17,
      }),
    ], d + 0.06];
  },

  ui(c) {
    const k = c.p("kind", "tick");
    const f = c.pitch || 1318.5;
    const g = (hz, t0 = 0.0, t60 = 0.14, gain = -6, mat = "glass", modes = 5, bright = 0.45) =>
      voice({ type: "impulse", amp: 1.0 }, { start: t0, dur: 0.001, tail: t60, gain, body: MODAL(mat, hz, t60, modes, bright), send: -20 });
    if (k === "tick") {
      return [[g(f * 1.4, 0, 0.028, -5, "plastic", 4, 0.5), g(f * 0.35, 0, 0.025, -11, "membrane", 3, 0.2), voice(NOISE(0.005, "white", 0.18), { dur: 0.01, gain: -18, filt: { mode: "highpass", cutoff_hz: 4500 } })], 0.08];
    }
    if (k === "hover") {
      return [[g(f * 1.6, 0, 0.06, -10, "glass", 4, 0.35), g(f * 1.608, 0.003, 0.065, -15, "glass", 4, 0.3)], 0.11];
    }
    if (k === "toggle") {
      return [[g(f * 0.95, 0.0, 0.055, -6, "plastic", 5, 0.5), g(f * 1.26, 0.048, 0.075, -4, "glass", 5, 0.45)], 0.16];
    }
    if (k === "confirm") {
      return [[g(f, 0.0, 0.38, -6, "glass", 6, 0.42), g(f * 1.5, 0.085, 0.55, -4, "glass", 6, 0.45), g(f * 1.504, 0.088, 0.52, -11, "bar", 4, 0.35)], 0.72];
    }
    if (k === "notify") {
      return [[
        ...[1.0, 1.2599, 1.4983].map((r, i) => g(f * r, 0.095 * i, 0.55, -6 - i * 0.6, "glass", 6, 0.42)),
        g(f * 2.0, 0.21, 0.6, -12, "bar", 4, 0.35),
      ], 0.92];
    }
    if (k === "swipe") {
      return PRESETS.whoosh(new Ctx({ speed: 1.0, tone: 0.85 }, c.rng, null, [], 0.18));
    }
    return [[g(f * 0.45, 0.0, 0.18, -4, "bar", 6, 0.35), g(f * 0.45 * 0.749, 0.11, 0.28, -4, "bar", 6, 0.32), g(110.0, 0.0, 0.12, -10, "membrane", 4, 0.2), g(92.0, 0.11, 0.16, -9, "membrane", 4, 0.2)], 0.55];
  },

  rain(c) {
    const d = c.duration || 6.0;
    const it = c.f("intensity", 0.6, 0.0, 1.0);
    const s = c.p("surface", "metal");
    const rate = (75 + 620 * it) * 0.5;
    const vs = [];
    if (s === "water") {
      vs.push(voice({ type: "bubbles", rate: rate * 0.14, r_min_mm: 0.4, r_max_mm: 3.4, amp: 0.75 }, { dur: d, gain: -6, send: -14 }));
      vs.push(voice({ type: "granular", rate: rate * 0.7, jitter: 1.0, amp_var: 0.9, grain_s: 0.0025 }, { dur: d, gain: -18, filt: { mode: "bandpass", cutoff_hz: 3800, q: 0.6 }, send: -16 }));
    } else if (["metal", "glass", "roof"].includes(s)) {
      const mat = { metal: "metal", glass: "glass", roof: "plastic" }[s];
      const hiHz = { metal: 1350, glass: 2300, roof: 780 }[s];
      const loHz = { metal: 620, glass: 1150, roof: 360 }[s];
      const t60 = { metal: 0.16, glass: 0.12, roof: 0.075 }[s];
      vs.push(voice({ type: "granular", rate, jitter: 1.0, amp_var: 0.92, grain_s: 0.0028 }, { dur: d, gain: -14, body: MODAL(mat, hiHz, t60, 9, 0.58), send: -14 }));
      vs.push(voice({ type: "granular", rate: 14 + 55 * it, jitter: 1.0, amp_var: 0.95, grain_s: 0.004 }, { dur: d, gain: -12, body: MODAL(mat, loHz, t60 * 1.35, 8, 0.45), send: -12 }));
    } else {
      vs.push(voice({ type: "granular", rate, jitter: 1.0, amp_var: 0.92, grain_s: 0.003 }, { dur: d, gain: -17, filt: { mode: "bandpass", cutoff_hz: 4400, q: 0.55 }, send: -15 }));
      vs.push(voice({ type: "granular", rate: 18 + 60 * it, jitter: 1.0, amp_var: 0.95, grain_s: 0.005 }, { dur: d, gain: -18, filt: { mode: "bandpass", cutoff_hz: 1800, q: 0.7 }, send: -16 }));
    }
    vs.push(voice({ type: "turbulence", center_hz: 5800, q: 0.35, gust: 0.18, amp: 0.55 }, { dur: d, gain: -21 + 7 * it, send: -18 }));
    vs.push(voice({ type: "turbulence", center_hz: 480, q: 0.6, gust: 0.25, amp: 0.4 }, { dur: d, gain: -25 + 6 * it, send: -20 }));
    return [wide(vs), d + 0.1];
  },

  wind(c) {
    const d = c.duration || 6.0;
    const st = c.f("strength", 0.5, 0, 1);
    const env1 = curve([0, -14], [d * 0.34, -5 * (1 - st), "ease_in_out"], [d * 0.68, -11, "ease_in_out"], [d, -16, "ease_in_out"]);
    const env2 = curve([0, -18], [d * 0.22, -12, "ease_in_out"], [d * 0.58, -4 * (1 - st), "ease_in_out"], [d, -18, "ease_in_out"]);
    return [wide([
      voice({ type: "turbulence", center_hz: 170 + 180 * st, q: 1.3, gust: 0.65, amp: 0.9 }, { dur: d, gain: -9, auto: { gain_db: env1 }, send: -16 }),
      voice({ type: "turbulence", center_hz: 440 + 560 * st, q: 2.4, gust: 0.75, amp: 0.85 }, { dur: d, gain: -11, auto: { gain_db: env2 }, send: -15 }),
    ]), d + 0.05];
  },

  bell(c) {
    const f = c.pitch || 293.66;
    const mat = c.p("timbre", "bell");
    const t60 = ({ bell: 7.2, bar: 2.6, glass: 2.1 }[mat] || 5.0) * c.jit(0.03);
    const fund = f * (mat === "bell" ? 2.0 : 1.0);
    return [[
      voice({ type: "impulse", amp: 1.0 }, { dur: 0.002, tail: t60, gain: -6, body: MODAL(mat, fund, t60, 12, 0.55), send: -9 }),
      voice({ type: "impulse", amp: 0.65 }, { start: 0.0005, dur: 0.002, tail: t60 * 0.94, gain: -10, body: MODAL(mat, fund * 1.0016, t60 * 0.94, 10, 0.5), send: -9 }),
      voice({ type: "impulse", amp: 0.8 }, { dur: 0.002, tail: 0.18, gain: -11, body: MODAL("membrane", Math.max(70.0, f * 0.5), 0.14, 4, 0.25), send: -14 }),
      voice(NOISE(0.018, "pink", 0.35), { dur: 0.028, gain: -13, filt: { mode: "bandpass", cutoff_hz: Math.min(9000.0, f * 6.0), q: 0.85 }, send: -14 }),
    ], t60 + 0.06];
  },

  stinger(c) {
    const ns = c.notes.length ? c.notes : (c.p("notes", ["D3", "F3", "A3", "D4"])).map((n) => noteHz(n));
    const sp = c.f("spread_s", 0.0, 0, 1);
    const t60 = c.f("decay_s", 3.0, 0.2, 12);
    const tim = c.p("timbre", "bell");
    const vs = [];
    const slice = ns.slice(0, 12);
    for (let i = 0; i < slice.length; i++) {
      const f = slice[i];
      const t0 = i * sp;
      const pan = slice.length > 1 ? -0.35 + (0.7 * i) / (slice.length - 1) : 0.0;
      if (tim === "pluck") {
        vs.push(voice({ type: "noise_burst", color: "pink", decay_s: 0.009, amp: 1.0 }, { start: t0, dur: 0.015, tail: t60, gain: -8, pan, body: { type: "waveguide", kind: "string", hz: f, t60_s: t60, brightness: 0.55 }, send: -10 }));
      } else if (tim === "pad") {
        vs.push(voice({ type: "osc", wave: "saw", hz: f, unison: 5, detune_cents: 11, amp: 0.32 }, { start: t0, dur: t60 * 0.72, tail: 0.45, gain: -14, pan, filt: { mode: "lowpass", cutoff_hz: 2000, q: 0.9 }, auto: { gain_db: curve([0, -40], [0.28, 0], [t60 * 0.72, -6, "ease_in_out"]) }, send: -8 }));
      } else {
        const fund = f * (tim === "bell" ? 2.0 : 1.0);
        vs.push(voice({ type: "impulse" }, { start: t0, dur: 0.002, tail: t60, gain: -9 - i * 0.4, pan, body: MODAL(tim, fund, t60, 10, 0.52), send: -9 }));
        vs.push(voice({ type: "impulse", amp: 0.45 }, { start: t0 + 0.0005, dur: 0.002, tail: t60 * 0.9, gain: -15 - i * 0.4, pan: -pan * 0.5, body: MODAL(tim, fund * 1.0018, t60 * 0.9, 8, 0.48), send: -9 }));
      }
    }
    return [vs, t60 + sp * slice.length + 0.1];
  },

  riser(c) {
    const d = c.duration || 3.0;
    const oc = c.f("octaves", 2.5, 1, 4);
    const f0 = c.pitch || 110.0;
    return [[
      voice({ type: "osc", wave: "saw", hz: f0, unison: 6, detune_cents: 18, amp: 0.45 }, {
        dur: d, gain: -10, filt: { mode: "lowpass", cutoff_hz: 550, q: 1.3 },
        auto: { pitch_st: curve([0, 0], [d, 12 * oc, "exponential"]), cutoff_hz: curve([0, 450], [d, 9500, "exponential"]), gain_db: curve([0, -36], [d * 0.92, 0, "exponential"], [d, -52]) }, send: -11,
      }),
      voice({ type: "osc", wave: "sine", hz: Math.max(32.0, f0 * 0.5), amp: 0.7 }, {
        dur: d, gain: -13, auto: { pitch_st: curve([0, 0], [d, 12 * Math.min(oc, 2.0), "exponential"]), gain_db: curve([0, -32], [d * 0.9, -2, "exponential"], [d, -50]) }, send: -20,
      }),
      voice({ type: "turbulence", center_hz: 1600, q: 0.85, gust: 0.25, amp: 0.85 }, {
        dur: d, gain: -11, filt: { mode: "bandpass", cutoff_hz: 750, q: 0.95 },
        auto: { cutoff_hz: curve([0, 450], [d, 11500, "exponential"]), gain_db: curve([0, -40], [d * 0.92, -1, "exponential"], [d, -55]) }, send: -14,
      }),
    ], d + 0.1];
  },

  sub_drop(c) {
    const d = c.duration || 1.6;
    const a = c.f("start_hz", 115, 40, 200);
    const b = c.f("end_hz", 32, 20, 60);
    const st = 12 * Math.log2(a / b);
    return [[
      voice({ type: "osc", wave: "sine", hz: b, amp: 1.0 }, { dur: d, gain: -3, auto: { pitch_st: curve([0, st], [d * 0.68, 0, "exponential"]), gain_db: curve([0, 0], [d * 0.42, -3], [d, -52, "ease_in_out"]) }, send: -24 }),
      voice({ type: "osc", wave: "triangle", hz: b * 2.0, amp: 0.45 }, { dur: d * 0.75, gain: -12, filt: { mode: "lowpass", cutoff_hz: 240, q: 0.7 }, auto: { pitch_st: curve([0, st], [d * 0.65, 0, "exponential"]), gain_db: curve([0, -2], [d * 0.75, -48, "exponential"]) }, send: -22 }),
      voice(NOISE(0.075, "brown", 1.0), { dur: 0.095, gain: -7, filt: { mode: "lowpass", cutoff_hz: 720, q: 0.8 }, send: -18 }),
    ], d + 0.05];
  },

  zap(c) {
    const f = c.pitch || 2400.0;
    const d = c.duration || 0.35;
    return [[
      voice({ type: "osc", wave: "fm", hz: f, fm_ratio: 2.01, fm_depth: 3.2, amp: 0.75 }, { dur: d, gain: -7, auto: { pitch_st: curve([0, 0], [d, -32, "exponential"]), gain_db: curve([0, 0], [d, -42, "exponential"]) }, send: -13 }),
      voice({ type: "impulse", amp: 0.8 }, { dur: 0.002, tail: 0.08, gain: -11, body: MODAL("membrane", 120, 0.07, 4, 0.3), send: -18 }),
      voice(NOISE(0.022, "white", 0.45), { dur: 0.032, gain: -13, filt: { mode: "highpass", cutoff_hz: 3800 }, send: -16 }),
    ], d + 0.05];
  },

  explosion(c) {
    const s = c.f("size", 1.0, 0.3, 3.0);
    const d = 1.3 * s;
    return [[
      voice(NOISE(0.025, "white", 1.0), { start: 0.0, dur: 0.035, gain: -4, filt: { mode: "bandpass", cutoff_hz: 2200, q: 0.6 }, send: -10 }),
      voice(NOISE(d, "brown", 1.0, 0.003), { start: 0.004, dur: d, gain: -3, filt: { mode: "lowpass", cutoff_hz: 6500, q: 0.85 }, auto: { cutoff_hz: curve([0, 6500], [d * 0.25, 1100, "exponential"], [d, 140, "exponential"]) }, send: -7 }),
      voice({ type: "osc", wave: "sine", hz: 34, amp: 1.0 }, { dur: d * 0.82, gain: -2, auto: { pitch_st: curve([0, 16], [0.38 * s, 0, "exponential"]), gain_db: curve([0, 0], [d * 0.82, -52, "exponential"]) }, send: -18 }),
      voice({ type: "granular", rate: 135, jitter: 1.0, amp_var: 0.92, grain_s: 0.009 }, { start: 0.09, dur: d * 1.25, gain: -14, body: MODAL("stone", 950, 0.04, 6, 0.5), auto: { gain_db: curve([0, -4], [0.15, 0], [d * 1.25, -42, "exponential"]) }, send: -12 }),
    ], d * 1.35 + 0.1];
  },

  water(c) {
    const k = c.p("kind", "drip");
    const sz = c.f("size", 1.0, 0.3, 3.0);
    const d = c.duration || ({ drip: 0.45, splash: 0.95, bubbling: 3.0, boil: 4.0 }[k] || 1.0);
    const rate = { drip: 2.4, splash: 75.0, bubbling: 16.0, boil: 48.0 }[k] || 5.0;
    const vs = [voice({ type: "bubbles", rate: k === "splash" ? curve([0, 175], [d, 6, "exponential"]) : rate, r_min_mm: 0.45 * sz, r_max_mm: 3.8 * sz, amp: 0.85 }, { dur: d, gain: -5, send: -13 })];
    if (k === "splash") {
      vs.push(voice(NOISE(0.14, "pink", 0.9, 0.004), { dur: 0.18, gain: -7, filt: { mode: "bandpass", cutoff_hz: 2400, q: 0.55 }, send: -14 }));
      vs.push(voice({ type: "turbulence", center_hz: 3800, q: 0.6, gust: 0.3, amp: 0.5 }, { start: 0.02, dur: d * 0.8, gain: -15, auto: { gain_db: curve([0, 0], [d * 0.8, -36, "exponential"]) }, send: -16 }));
    }
    if (k === "boil") {
      vs.push(voice({ type: "turbulence", center_hz: 520, q: 0.75, gust: 0.5, amp: 0.45 }, { dur: d, gain: -16, send: -18 }));
    }
    return [vs, d + 0.1];
  },

  fire(c) {
    const d = c.duration || 5.0;
    const it = c.f("intensity", 0.5, 0, 1);
    return [wide([
      voice({ type: "turbulence", center_hz: 200 + 80 * it, q: 0.85, gust: 0.82, amp: 0.8 }, { dur: d, gain: -11, send: -18 }),
      voice({ type: "turbulence", center_hz: 2400, q: 0.6, gust: 0.5, amp: 0.35 }, { dur: d, gain: -22 + 5 * it, send: -20 }),
      voice({ type: "granular", rate: 7 + 42 * it, jitter: 1.0, amp_var: 0.95, grain_s: 0.002 }, { dur: d, gain: -11, body: MODAL("wood", 1650, 0.045, 7, 0.82), send: -19 }),
      voice({ type: "granular", rate: 4 + 22 * it, jitter: 1.0, amp_var: 0.95, grain_s: 0.0015 }, { dur: d, gain: -14, filt: { mode: "highpass", cutoff_hz: 4200, q: 0.7 }, send: -20 }),
    ]), d + 0.1];
  },

  thunder(c) {
    const d = c.duration || 5.2;
    const dist = c.f("distance_m", 450.0, 50.0, 3000.0);
    const near = Math.max(0.0, Math.min(1.0, 1.0 - (dist - 50.0) / 1400.0));
    const vs = [
      voice(NOISE(d * 1.2, "brown", 1.0, 0.2), {
        dur: d, gain: -3, filt: { mode: "lowpass", cutoff_hz: 260 + 480 * near, q: 0.75 },
        auto: {
          gain_db: curve([0, -18], [0.35, 0], [1.15, -8], [1.85, -1, "ease_in_out"], [2.9, -11], [d, -46, "exponential"]),
          cutoff_hz: curve([0, 340 + 550 * near], [d, 85, "exponential"]),
        }, send: -5,
      }),
    ];
    if (near > 0.2) {
      vs.push(voice(NOISE(0.14, "pink", 0.9, 0.002), { start: 0.0, dur: 0.18, gain: -10 + 6 * near, filt: { mode: "bandpass", cutoff_hz: 900 + 1800 * near, q: 0.65 }, send: -7 }));
    }
    return [vs, d + 0.2];
  },

  pluck(c) {
    const f = c.pitch || 220.0;
    const k = c.p("kind", "string");
    const t60 = c.f("decay_s", 2.6, 0.1, 10);
    const bright = c.f("brightness", 0.55, 0, 1);
    const body = { type: "waveguide", kind: k, hz: f, t60_s: t60, brightness: bright };
    const exc = k === "string"
      ? { type: "noise_burst", color: "pink", decay_s: 0.009, amp: 1.0 }
      : { type: "noise_burst", color: "pink", attack_s: 0.025, decay_s: 0.28, amp: 0.55 };
    const vs = [voice(exc, { dur: k === "string" ? 0.018 : 0.32, tail: t60, gain: -8, body, send: -10 })];
    if (k === "string") {
      vs.push(voice({ type: "impulse", amp: 0.45 }, { dur: 0.002, tail: 0.22, gain: -17, body: MODAL("wood", Math.max(110.0, Math.min(320.0, f * 0.85)), 0.18, 6, 0.35), send: -14 }));
    }
    return [vs, t60 + 0.3];
  },
};

function evalCurve(c, t) {
  if (typeof c === "number") return c;
  if (!Array.isArray(c) || !c.length) return 0;
  if (t <= c[0].t) return c[0].v;
  if (t >= c[c.length - 1].t) return c[c.length - 1].v;
  for (let i = 0; i < c.length - 1; i++) {
    const a = c[i], b = c[i + 1];
    if (a.t <= t && t <= b.t) {
      const u = (t - a.t) / Math.max(b.t - a.t, 1e-9);
      const sh = a.shape || "linear";
      if (sh === "exponential" && a.v * b.v > 0) return a.v * Math.pow(b.v / a.v, u);
      const w = sh === "ease_in_out" ? 0.5 - 0.5 * Math.cos(Math.PI * u)
        : sh === "s_curve" ? u * u * u * (u * (6 * u - 15) + 10)
        : u;
      return a.v + (b.v - a.v) * w;
    }
  }
  return c[c.length - 1].v;
}

function shiftCurve(c, offset) {
  if (typeof c === "number" || offset === 0) return c;
  const out = [{ t: 0.0, v: evalCurve(c, offset), shape: "linear" }];
  for (const p of c) {
    if (p.t - offset > 1e-6) out.push({ ...p, t: p.t - offset });
  }
  return out.length > 1 ? out : out[0].v;
}

function addCurves(a, b) {
  if (typeof a === "number" && typeof b === "number") return a + b;
  const ts = new Set();
  for (const c of [a, b]) {
    if (Array.isArray(c) && c.length) {
      for (let i = 0; i < c.length - 1; i++) {
        const p = c[i], q = c[i + 1];
        const n = (p.shape || "linear") === "linear" ? 1 : 12;
        for (let k = 0; k < n; k++) ts.add(p.t + ((q.t - p.t) * k) / n);
      }
      ts.add(c[c.length - 1].t);
    }
  }
  return [...ts].sort((x, y) => x - y).map((t) => ({
    t: Math.round(t * 1e6) / 1e6,
    v: evalCurve(a, t) + evalCurve(b, t),
    shape: "linear",
  }));
}

function compileSpatial(sp, offset) {
  const d = {};
  for (const [k, v] of Object.entries(sp)) {
    if (k === "doppler" || v === null || v === undefined) continue;
    d[k] = typeof v === "number" ? v : shiftCurve(v, offset);
  }
  d.doppler = sp.doppler !== undefined ? sp.doppler : true;
  return d;
}

export function compileScene(scene) {
  if (!scene || typeof scene !== "object") throw new Error("Scene must be a JSON object");
  if (scene.unsupported) {
    throw new Error(scene.unsupported.message || `Unsupported sound request: ${scene.unsupported.reason}`);
  }
  const seed = Number.isInteger(scene.seed) ? scene.seed : 0;
  const events = Array.isArray(scene.events) ? scene.events : [];
  if (!events.length) throw new Error("Scene must contain at least one event");

  const tracks = new Map((scene.tracks || []).map((t) => [t.id, t]));
  const evById = new Map();
  events.forEach((e, i) => { if (e.id) evById.set(e.id, { e, i }); });

  const span = new Map();
  const busy = new Set();

  function occurrences(e, idx) {
    if (span.has(idx)) return span.get(idx);
    if (busy.has(idx)) throw new Error(`Anchor cycle through event "${e.id || idx}"`);
    busy.add(idx);
    const fn = PRESETS[e.sound];
    if (!fn) throw new Error(`Unknown sound "${e.sound}". Available: ${Object.keys(PRESETS).sort().join(", ")}`);
    let base = e.at_s || 0.0;
    if (e.anchor) {
      const ref = evById.get(e.anchor.event_id);
      if (!ref) throw new Error(`Anchor references unknown event "${e.anchor.event_id}"`);
      const [rs, re] = occurrences(ref.e, ref.i);
      const pt = e.anchor.point || "end";
      base = (pt === "start" ? rs : re) + (e.anchor.offset_s || 0.0);
    }
    base = Math.max(base, 0.0);
    const key = e.id || `${e.sound}#${idx}`;
    const rep = e.repeat;
    const n = rep ? Math.max(1, rep.count | 0) : 1;
    const occ = [];
    let end = base;
    for (let k = 0; k < n; k++) {
      const r = makeRng(seed, key, k);
      let t = base;
      if (rep) {
        t += k * (rep.interval_s || 0.5) + (k && rep.jitter ? r.normal(0, rep.jitter) : 0.0);
      }
      t = Math.max(t, 0.0);
      let pitch = e.pitch !== undefined && e.pitch !== null ? noteHz(e.pitch) : null;
      const gdb = rep && rep.gain_jitter_db ? r.normal(0, rep.gain_jitter_db) : 0.0;
      if (pitch && rep && rep.pitch_jitter_st) {
        pitch *= Math.pow(2, r.normal(0, rep.pitch_jitter_st) / 12);
      }
      const notes = Array.isArray(e.notes) ? e.notes.map((x) => noteHz(x)) : [];
      const ctx = new Ctx(e.params || {}, r, pitch, notes, e.duration_s || null);
      const [voices, length] = fn(ctx);
      occ.push([t, voices, gdb]);
      end = Math.max(end, t + (e.duration_s || length));
    }
    busy.delete(idx);
    const res = [base, end, occ];
    span.set(idx, res);
    return res;
  }

  const out = [];
  events.forEach((e, idx) => {
    const tr = tracks.get(e.track || "main");
    if (tr && tr.mute) return;
    const [, , occ] = occurrences(e, idx);
    occ.forEach(([t0, voices, gdb], k) => {
      voices.forEach((orig, j) => {
        const v = { ...orig };
        const off = v.start_s || 0.0;
        v.start_s = Math.round((t0 + off) * 1e6) / 1e6;
        v.gain_db = (v.gain_db || 0) + (e.gain_db || 0) + gdb + (tr ? tr.gain_db || 0 : 0);
        if (tr && tr.send_db !== undefined && tr.send_db !== null) {
          v.send_db = (v.send_db || -18) + tr.send_db;
        }
        v.id = `${e.id || e.sound}.${k}.${j}`;
        const auto = { ...(v.auto || {}) };
        if (e.automation) {
          for (const [name, c] of Object.entries(e.automation)) {
            const shifted = shiftCurve(c, off);
            if ((name === "gain_db" || name === "pitch_st") && auto[name] !== undefined) {
              auto[name] = addCurves(auto[name], shifted);
            } else {
              auto[name] = shifted;
            }
          }
        }
        if (Object.keys(auto).length) v.auto = auto;
        if (e.spatial) v.spatial = compileSpatial(e.spatial, off);
        out.push(v);
      });
    });
  });

  const graph = { sample_rate: 48000, seed, voices: out };
  if (scene.room) graph.room = scene.room;
  graph.master = { preset: "game", ...(scene.master || {}) };
  if (scene.duration_s) graph.duration_s = scene.duration_s;
  if (scene.loop) {
    const xfade = scene.loop_xfade_s || 0.5;
    graph.master.loop_xfade_s = xfade;
    if (!scene.duration_s) throw new Error("Loop scenes must set duration_s");
    graph.duration_s = scene.duration_s + xfade;
  }
  return graph;
}
