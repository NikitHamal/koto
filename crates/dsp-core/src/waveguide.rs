//! 1-D digital waveguides: a lossy delay loop with a frequency-dependent
//! reflection filter. `String` reflects with sign +1 (all harmonics, Karplus-Strong
//! family); `Pipe` reflects with sign -1 (closed-open tube: odd harmonics only).
use crate::util::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum GuideKind { #[default] String, Pipe }

pub struct Waveguide {
    buf: Vec<f32>,
    w: usize,
    lp: f32,
    dc_x: f32,
    dc_y: f32,
    kind: GuideKind,
    base_delay: f32,
    delay: f32,
    t60: f32,
    damp: f32,
    g: f32,
    sr: f32,
}

impl Waveguide {
    pub fn new(kind: GuideKind, hz: f32, t60: f32, brightness: f32, sr: f32) -> Self {
        let hz = clampf(hz, 20.0, sr * 0.45, 220.0);
        let period = match kind { GuideKind::String => sr / hz, GuideKind::Pipe => sr / (2.0 * hz) };
        let len = (sr / 20.0) as usize * 2 + 8; // supports pitch bends down 2+ octaves
        let b = clampf(brightness, 0.0, 1.0, 0.5);
        let mut w = Self { buf: vec![0.0; len], w: 0, lp: 0.0, dc_x: 0.0, dc_y: 0.0, kind, base_delay: period, delay: period,
               t60: clampf(t60, 0.02, 30.0, 1.0), damp: (1.0 - b) * 0.75, g: 0.0, sr };
        w.update_loss();
        w
    }

    pub fn set_pitch(&mut self, pm: f32) {
        self.delay = (self.base_delay / clampf(pm, 0.25, 16.0, 1.0)).clamp(2.5, (self.buf.len() - 4) as f32);
        self.update_loss();
    }

    fn update_loss(&mut self) {
        // per-round-trip loss so the loop decays by 60 dB in t60 seconds
        let k = match self.kind { GuideKind::String => 1.0, GuideKind::Pipe => 0.5 };
        self.g = m::exp(-LN1000 * self.delay / (self.t60 * self.sr * k)).min(0.99999);
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let n = self.buf.len();
        // compensate the loop low-pass group delay (b / (1-b) samples at DC)
        let d = (self.delay - self.damp / (1.0 - self.damp)).max(2.0);
        let rp = self.w as f32 - d;
        let rp = if rp < 0.0 { rp + n as f32 } else { rp };
        let mut i0 = rp as usize;
        if i0 >= n { i0 -= n; }
        let i1 = if i0 + 1 >= n { 0 } else { i0 + 1 };
        let fr = rp - (rp as u32) as f32;
        let out = self.buf[i0] * (1.0 - fr) + self.buf[i1] * fr;
        let g = self.g;
        self.lp = flush((1.0 - self.damp) * out + self.damp * self.lp);
        let sign = match self.kind { GuideKind::String => 1.0, GuideKind::Pipe => -1.0 };
        let fb = sign * g * self.lp;
        // DC blocker in the loop prevents the pipe's -1 reflection from accumulating offset
        let y = fb - self.dc_x + 0.995 * self.dc_y;
        self.dc_x = fb; self.dc_y = flush(y);
        self.buf[self.w] = sane(x + y);
        self.w += 1;
        if self.w >= n { self.w = 0; }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn string_pitch_matches_request() {
        let sr = 48000.0;
        let mut g = Waveguide::new(GuideKind::String, 220.0, 2.0, 0.6, sr);
        let mut y = Vec::new();
        for i in 0..24000 { y.push(g.tick(if i < 64 { (i as f32 * 12.9898).sin() } else { 0.0 })); }
        // autocorrelation peak search around the expected period
        let seg = &y[4000..12000];
        let best = (150..300).max_by(|&a, &b| {
            let ca: f32 = (0..4000).map(|i| seg[i] * seg[i + a]).sum();
            let cb: f32 = (0..4000).map(|i| seg[i] * seg[i + b]).sum();
            ca.partial_cmp(&cb).unwrap()
        }).unwrap();
        let hz = sr / best as f32;
        assert!((hz - 220.0).abs() < 3.0, "pitch {hz}");
    }
    #[test]
    fn never_explodes() {
        for kind in [GuideKind::String, GuideKind::Pipe] {
            let mut g = Waveguide::new(kind, 55.0, 30.0, 1.0, 48000.0);
            let mut peak = 0.0f32;
            for i in 0..96000 { peak = peak.max(g.tick(if i % 4000 == 0 { 5.0 } else { 0.0 }).abs()); }
            assert!(peak.is_finite() && peak < 80.0, "{peak}");
        }
    }
}
