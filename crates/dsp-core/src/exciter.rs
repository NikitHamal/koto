//! Physical excitation sources: Dirac impulses, coloured noise bursts, stick-slip
//! friction, stochastic granular particles, turbulent airflow, band-limited
//! oscillators and Minnaert bubble fields.
use crate::bubble::BubbleField;
use crate::curve::Param;
use crate::filter::{FilterMode, OnePole, Svf};
use crate::rng::ChaCha8;
use crate::util::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Color { #[default] White, Pink, Brown }

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Wave { #[default] Sine, Saw, Square, Triangle, Fm }

fn one() -> f32 { 1.0 }
fn half() -> f32 { 0.5 }
fn d_decay() -> f32 { 0.2 }
fn d_hz() -> f32 { 440.0 }
fn d_grain() -> f32 { 0.004 }
fn d_q() -> f32 { 2.0 }
fn d_unison() -> u32 { 1 }
fn d_rmin() -> f32 { 0.5 }
fn d_rmax() -> f32 { 5.0 }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExciterSpec {
    Impulse { #[serde(default = "one")] amp: f32 },
    NoiseBurst { #[serde(default)] color: Color, #[serde(default)] attack_s: f32,
                 #[serde(default = "d_decay")] decay_s: f32, #[serde(default = "one")] amp: f32 },
    Friction { velocity: Param, #[serde(default = "half")] pressure: f32, #[serde(default = "half")] roughness: f32,
               #[serde(default = "d_hz")] grain_hz: f32, #[serde(default = "one")] amp: f32 },
    Granular { rate: Param, #[serde(default = "half")] jitter: f32, #[serde(default = "half")] amp_var: f32,
               #[serde(default = "d_grain")] grain_s: f32, #[serde(default)] tone_hz: f32, #[serde(default = "one")] amp: f32 },
    Turbulence { #[serde(default = "d_hz")] center_hz: f32, #[serde(default = "d_q")] q: f32,
                 #[serde(default = "half")] gust: f32, #[serde(default = "one")] amp: f32 },
    Osc { #[serde(default)] wave: Wave, #[serde(default = "d_hz")] hz: f32, #[serde(default)] detune_cents: f32,
          #[serde(default = "d_unison")] unison: u32, #[serde(default = "one")] fm_ratio: f32,
          #[serde(default)] fm_depth: f32, #[serde(default = "one")] amp: f32 },
    Bubbles { rate: Param, #[serde(default = "d_rmin")] r_min_mm: f32, #[serde(default = "d_rmax")] r_max_mm: f32,
              #[serde(default = "one")] amp: f32 },
}

pub struct Exciter {
    spec: ExciterSpec,
    sr: f32,
    pm: f32,    // pitch multiplier (control rate)
    p1: f32,    // cached scalar parameter (rate / velocity)
    env: f32,
    n: u64,
    ph: [f32; 8],
    pink: [OnePole; 6],
    pink_norm: f32,
    brown: OnePole,
    lp: OnePole,
    svf: Svf,
    cnt: f32,
    gamp: f32,
    gph: f32,
    c: f32,
    inc: [f32; 8],
    bubbles: Option<BubbleField>,
}

#[inline] fn blep(t: f32, dt: f32) -> f32 {
    if t < dt { let x = t / dt; x + x - x * x - 1.0 }
    else if t > 1.0 - dt { let x = (t - 1.0) / dt; x * x + x + x + 1.0 }
    else { 0.0 }
}

impl Exciter {
    pub fn new(spec: &ExciterSpec, sr: f32, rng: &mut ChaCha8) -> Self {
        let mut pink = [OnePole::default(); 6];
        let mut norm = 0.0;
        for (k, p) in pink.iter_mut().enumerate() {
            let fc = 25.0 * 4.0f32.powi(k as i32);
            *p = OnePole::lowpass(fc, sr);
            let w = m::sqrt(fc);
            norm += w * w * p.a / (2.0 - p.a);
        }
        let mut ph = [0.0; 8];
        for p in ph.iter_mut() { *p = rng.uniform(); }
        let bubbles = if let ExciterSpec::Bubbles { rate, .. } = spec { Some(BubbleField::new(sr, rng, rate.eval(0.0))) } else { None };
        Self {
            spec: spec.clone(), sr, pm: 1.0, p1: 0.0, env: 1.0, n: 0, ph, pink, pink_norm: 1.0 / m::sqrt(norm.max(1e-6)),
            brown: OnePole::lowpass(20.0, sr), lp: OnePole::lowpass(2000.0, sr), svf: Svf::new(FilterMode::Bandpass, sr),
            cnt: 0.0, gamp: 0.0, gph: 0.0, inc: [0.0; 8], c: match spec { ExciterSpec::NoiseBurst { decay_s, .. } => t60_coef(*decay_s, sr), ExciterSpec::Granular { grain_s, .. } => t60_coef(grain_s.max(1e-4), sr), _ => 0.0 }, bubbles,
        }
    }

    /// Control-rate update (called every few samples) with local time `t` and pitch ratio.
    pub fn update(&mut self, t: f32, pitch_mul: f32) {
        self.pm = clampf(pitch_mul, 0.01, 64.0, 1.0);
        match &self.spec {
            ExciterSpec::Friction { velocity, .. } => self.p1 = velocity.eval(t).clamp(0.0, 20.0),
            ExciterSpec::Granular { rate, .. } | ExciterSpec::Bubbles { rate, .. } => self.p1 = rate.eval(t).clamp(0.0, 4000.0),
            ExciterSpec::Turbulence { center_hz, q, .. } => {
                let c = (*center_hz * self.pm * m::pow(2.0, self.lp.y * 1.2)).clamp(20.0, self.sr * 0.45);
                self.svf.set(c, *q);
            }
            ExciterSpec::Osc { hz, detune_cents, unison, .. } => {
                let uni = (*unison).clamp(1, 8) as usize;
                for i in 0..uni {
                    let spread = if uni > 1 { (i as f32 / (uni - 1) as f32 - 0.5) * 2.0 * detune_cents } else { 0.0 };
                    self.inc[i] = (clampf(*hz, 1.0, 1e6, 440.0) * self.pm * m::pow(2.0, spread / 1200.0)).clamp(1.0, self.sr * 0.45) / self.sr;
                }
            }
            _ => {}
        }
    }

    fn noise(&mut self, color: Color, rng: &mut ChaCha8) -> f32 {
        let w = rng.bipolar();
        match color {
            Color::White => w,
            Color::Pink => {
                let mut s = 0.0;
                for (k, p) in self.pink.iter_mut().enumerate() { s += p.tick(w) * m::sqrt(25.0 * 4.0f32.powi(k as i32)); }
                s * self.pink_norm * 0.9
            }
            Color::Brown => self.brown.tick(w) * m::sqrt((2.0 - self.brown.a) / self.brown.a) * 0.6,
        }
    }

    #[inline]
    pub fn tick(&mut self, rng: &mut ChaCha8) -> f32 {
        let sr = self.sr;
        let first = self.n == 0;
        self.n += 1;
        let spec = self.spec.clone_light();
        match spec {
            Light::Impulse(a) => if first { a } else { 0.0 },
            Light::Noise(color, att, _dec, amp) => {
                let t = (self.n - 1) as f32 / sr;
                let a = if att > 1e-6 && t < att { t / att } else { 1.0 };
                if t >= att { self.env = flush(self.env * self.c); }
                self.noise(color, rng) * amp * a * self.env
            }
            Light::Friction(pressure, rough, grain_hz, amp) => {
                // stick-slip: phase advances with bow velocity; each slip releases an
                // impulsive stress event whose size is randomised by surface roughness.
                let v = self.p1;
                self.ph[0] += v * grain_hz * self.pm / sr;
                let mut out = 0.0;
                if self.ph[0] >= 1.0 {
                    self.ph[0] -= 1.0;
                    out = (1.0 + rough * rng.bipolar()) * pressure * 4.0;
                }
                let hiss = rng.bipolar() * pressure * rough * 0.15 * (v / (1.0 + v));
                (out + hiss) * amp * (v / (0.2 + v))
            }
            Light::Granular(jit, avar, _grain_s, tone, amp) => {
                self.cnt -= 1.0;
                if self.cnt <= 0.0 && self.p1 > 0.0 {
                    let mean = sr / self.p1;
                    let wait = (1.0 - jit) * mean + jit * rng.exp_interval(1.0) * mean;
                    self.cnt += wait.max(1.0);
                    self.gamp = amp * (1.0 - avar * rng.uniform());
                    self.env = 1.0;
                    self.gph = 0.0;
                }
                let c = self.c;
                self.env = flush(self.env * c);
                let carrier = if tone > 0.0 { self.gph += TAU * tone * self.pm / sr; if self.gph > TAU { self.gph -= TAU; } m::sin(self.gph) } else { rng.bipolar() };
                carrier * self.env * self.gamp
            }
            Light::Turb(gust, amp) => {
                // slow random walk modulates the band centre (gusting)
                self.lp.a = OnePole::coef(1.5, sr);
                self.lp.tick(rng.bipolar() * gust * 2.0);
                self.svf.tick(rng.bipolar()) * amp * 1.5
            }
            Light::Osc(wave, _hz, _det, uni, ratio, depth, amp) => {
                let uni = uni.clamp(1, 8) as usize;
                let mut s = 0.0;
                for i in 0..uni {
                    let dt = self.inc[i];
                    let p = self.ph[i];
                    s += match wave {
                        Wave::Sine => fast_sin_cycles(p),
                        Wave::Fm => fast_sin_cycles(p + depth * (1.0 / TAU) * fast_sin_cycles(p * ratio)),
                        Wave::Saw => 2.0 * p - 1.0 - blep(p, dt),
                        Wave::Square => { let q = (p + 0.5) % 1.0; (if p < 0.5 { 1.0 } else { -1.0 }) + blep(p, dt) - blep(q, dt) }
                        Wave::Triangle => 4.0 * (p - 0.5).abs() - 1.0,
                    };
                    self.ph[i] = p + dt;
                    if self.ph[i] >= 1.0 { self.ph[i] -= 1.0; }
                }
                s * amp / m::sqrt(uni as f32)
            }
            Light::Bubbles(rmin, rmax, amp) => {
                let rate = self.p1;
                let pm = self.pm;
                match self.bubbles.as_mut() { Some(b) => b.tick(rng, rate, rmin, rmax, amp, pm), None => 0.0 }
            }
        }
    }
}

/// Copy-able snapshot of spec scalars so `tick` avoids borrowing `self.spec`.
enum Light { Impulse(f32), Noise(Color, f32, f32, f32), Friction(f32, f32, f32, f32), Granular(f32, f32, f32, f32, f32),
    Turb(f32, f32), Osc(Wave, f32, f32, u32, f32, f32, f32), Bubbles(f32, f32, f32) }

impl ExciterSpec {
    fn clone_light(&self) -> Light {
        match self {
            Self::Impulse { amp } => Light::Impulse(*amp),
            Self::NoiseBurst { color, attack_s, decay_s, amp } => Light::Noise(*color, *attack_s, *decay_s, *amp),
            Self::Friction { pressure, roughness, grain_hz, amp, .. } => Light::Friction(*pressure, *roughness, *grain_hz, *amp),
            Self::Granular { jitter, amp_var, grain_s, tone_hz, amp, .. } => Light::Granular(jitter.clamp(0.0, 1.0), amp_var.clamp(0.0, 1.0), *grain_s, *tone_hz, *amp),
            Self::Turbulence { gust, amp, .. } => Light::Turb(*gust, *amp),
            Self::Osc { wave, hz, detune_cents, unison, fm_ratio, fm_depth, amp } => Light::Osc(*wave, *hz, *detune_cents, *unison, *fm_ratio, *fm_depth, *amp),
            Self::Bubbles { r_min_mm, r_max_mm, amp, .. } => Light::Bubbles(r_min_mm.max(0.05), r_max_mm.max(r_min_mm + 0.01), *amp),
        }
    }
}
