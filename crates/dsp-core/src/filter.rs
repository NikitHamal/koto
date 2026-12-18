//! Filters: zero-delay-feedback state-variable filter (unconditionally stable for
//! any cutoff/Q), one-pole smoothers, and a DC blocker.
use crate::util::{flush, m, PI};
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FilterMode {
    #[default]
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
}

#[derive(Clone, Debug)]
pub struct Svf {
    ic1: f32,
    ic2: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
    pub mode: FilterMode,
    sr: f32,
}

impl Svf {
    pub fn new(mode: FilterMode, sr: f32) -> Self {
        let mut s = Self { ic1: 0.0, ic2: 0.0, a1: 0.0, a2: 0.0, a3: 0.0, k: 1.0, mode, sr };
        s.set(1000.0, 0.707);
        s
    }
    pub fn set(&mut self, cutoff: f32, q: f32) {
        let fc = if cutoff.is_finite() { cutoff } else { 1000.0 }.clamp(10.0, self.sr * 0.45);
        let q = if q.is_finite() { q } else { 0.707 }.clamp(0.1, 40.0);
        let g = m::tan(PI * fc / self.sr);
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + self.k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let v3 = x - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = flush(2.0 * v1 - self.ic1);
        self.ic2 = flush(2.0 * v2 - self.ic2);
        match self.mode {
            FilterMode::Lowpass => v2,
            FilterMode::Bandpass => v1 * self.k,
            FilterMode::Highpass => x - self.k * v1 - v2,
            FilterMode::Notch => x - self.k * v1,
        }
    }
}

/// One-pole low-pass `y += a (x - y)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    pub y: f32,
    pub a: f32,
}
impl OnePole {
    pub fn lowpass(fc: f32, sr: f32) -> Self { Self { y: 0.0, a: Self::coef(fc, sr) } }
    pub fn coef(fc: f32, sr: f32) -> f32 { 1.0 - m::exp(-2.0 * PI * fc.clamp(1.0, sr * 0.49) / sr) }
    #[inline] pub fn tick(&mut self, x: f32) -> f32 { self.y = flush(self.y + self.a * (x - self.y)); self.y }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DcBlock { x1: f32, y1: f32 }
impl DcBlock {
    #[inline] pub fn tick(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + 0.9995 * self.y1;
        self.x1 = x; self.y1 = flush(y); y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gain_at(mode: FilterMode, fc: f32, f: f32) -> f32 {
        let sr = 48000.0;
        let mut s = Svf::new(mode, sr);
        s.set(fc, 0.707);
        let n = 9600;
        let (mut e_in, mut e_out) = (0.0f64, 0.0f64);
        for i in 0..n {
            let x = m::sin(2.0 * PI * f * i as f32 / sr);
            let y = s.tick(x);
            if i > 2400 { e_in += (x * x) as f64; e_out += (y * y) as f64; }
        }
        (e_out / e_in).sqrt() as f32
    }
    #[test]
    fn lowpass_highpass_shapes() {
        assert!(gain_at(FilterMode::Lowpass, 1000.0, 100.0) > 0.95);
        assert!(gain_at(FilterMode::Lowpass, 1000.0, 8000.0) < 0.05);
        assert!(gain_at(FilterMode::Highpass, 1000.0, 8000.0) > 0.95);
        assert!(gain_at(FilterMode::Highpass, 1000.0, 100.0) < 0.05);
        let g = gain_at(FilterMode::Lowpass, 1000.0, 1000.0);
        assert!((g - 0.707).abs() < 0.03, "{g}");
    }
    #[test]
    fn stable_at_extremes() {
        for (fc, q) in [(1.0, 0.0), (1e9, 1e9), (f32::NAN, f32::NAN), (24000.0, 40.0)] {
            let mut s = Svf::new(FilterMode::Bandpass, 48000.0);
            s.set(fc, q);
            let mut peak = 0.0f32;
            for i in 0..20000 { peak = peak.max(s.tick(if i == 0 { 1.0 } else { 0.0 }).abs()); }
            assert!(peak.is_finite() && peak < 100.0);
        }
    }
}
