//! Stereo feedback-delay-network room: 8 mutually-prime delay lines, orthogonal
//! Householder feedback matrix (lossless prototype), per-line RT60 gains and
//! frequency-dependent damping, decorrelated stereo taps and pre-delay.
use crate::util::*;
use serde::Deserialize;

fn d_rt60() -> f32 { 1.2 }
fn d_size() -> f32 { 1.0 }
fn d_damp() -> f32 { 0.45 }
fn d_wet() -> f32 { -14.0 }

#[derive(Deserialize, Clone, Debug)]
pub struct RoomSpec {
    #[serde(default = "d_rt60")] pub rt60_s: f32,
    #[serde(default = "d_size")] pub size: f32,
    #[serde(default = "d_damp")] pub damping: f32,
    #[serde(default = "d_wet")] pub wet_db: f32,
    #[serde(default)] pub predelay_ms: f32,
}

const N: usize = 8;
const BASE_MS: [f32; N] = [29.7, 37.1, 41.1, 43.7, 53.3, 59.9, 67.3, 73.1];
const CL: [f32; N] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
const CR: [f32; N] = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0];

pub struct Fdn {
    buf: Vec<f32>,
    off: [usize; N],
    len: [usize; N],
    pos: [usize; N],
    gain: [f32; N],
    lp: [f32; N],
    damp: f32,
    pre: Vec<f32>,
    pre_w: usize,
    pub wet: f32,
}

impl Fdn {
    pub fn new(spec: &RoomSpec, sr: f32) -> Self {
        let size = clampf(spec.size, 0.2, 6.0, 1.0);
        let rt60 = clampf(spec.rt60_s, 0.05, 20.0, 1.2);
        let (mut total, mut off, mut lens) = (0usize, [0usize; N], [0usize; N]);
        let mut gain = [0.0; N];
        for i in 0..N {
            let len = next_prime((BASE_MS[i] * 1e-3 * sr * size) as usize).max(16);
            off[i] = total; lens[i] = len; total += len;
            gain[i] = m::exp(-LN1000 * len as f32 / (rt60 * sr)).min(0.99995);
        }
        let pre_n = ((clampf(spec.predelay_ms, 0.0, 250.0, 0.0)) * 1e-3 * sr) as usize + 1;
        Self { buf: vec![0.0; total], off, len: lens, pos: [0; N], gain, lp: [0.0; N], damp: clampf(spec.damping, 0.0, 0.95, 0.45), pre: vec![0.0; pre_n],
               pre_w: 0, wet: db_to_lin(clampf(spec.wet_db, -80.0, 12.0, -14.0)) }
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> (f32, f32) {
        let xin = self.pre[self.pre_w];
        self.pre[self.pre_w] = x;
        self.pre_w = (self.pre_w + 1) % self.pre.len();
        let mut o = [0.0f32; N];
        let (mut sum, mut l, mut r) = (0.0, 0.0, 0.0);
        for i in 0..N {
            let v = self.buf[self.off[i] + self.pos[i]];
            self.lp[i] = flush((1.0 - self.damp) * v + self.damp * self.lp[i]);
            o[i] = self.lp[i] * self.gain[i];
            sum += o[i];
            l += CL[i] * o[i];
            r += CR[i] * o[i];
        }
        let s = sum * (2.0 / N as f32); // Householder: x - (2/N) * 1 * sum(x)
        let inj = xin * 0.35;
        for i in 0..N {
            self.buf[self.off[i] + self.pos[i]] = sane(o[i] - s + inj);
            self.pos[i] += 1;
            if self.pos[i] >= self.len[i] { self.pos[i] = 0; }
        }
        let k = 0.5 * self.wet;
        (l * k, r * k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rt60_matches_spec_within_tolerance() {
        let sr = 48000.0;
        let mut f = Fdn::new(&RoomSpec { rt60_s: 1.0, size: 1.0, damping: 0.0, wet_db: 0.0, predelay_ms: 0.0 }, sr);
        let mut e = Vec::new();
        for i in 0..96000 { let (l, r) = f.tick(if i == 0 { 1.0 } else { 0.0 }); e.push(l * l + r * r); }
        let win = |a: usize, b: usize| e[a..b].iter().sum::<f32>() / (b - a) as f32;
        let db = 10.0 * (win(60000, 62000) / win(12000, 14000)).log10();
        let measured_t60 = 60.0 / (-db / ((61000.0 - 13000.0) / sr));
        assert!((measured_t60 - 1.0).abs() < 0.35, "t60 {measured_t60}");
    }
    #[test]
    fn stable_with_extreme_input() {
        let mut f = Fdn::new(&RoomSpec { rt60_s: 20.0, size: 6.0, damping: 0.0, wet_db: 12.0, predelay_ms: 250.0 }, 48000.0);
        for i in 0..200000 { let (l, r) = f.tick(if i % 7 == 0 { 50.0 } else { -50.0 }); assert!(l.is_finite() && r.is_finite() && l.abs() < 1e5); }
    }
}
