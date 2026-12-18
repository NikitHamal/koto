//! Modal synthesis: a bank of exponentially-damped 2nd-order resonators whose
//! frequency ratios, damping and excitation weights come from material physics.
use crate::util::*;
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Material { #[default] Metal, Glass, Wood, Stone, Membrane, Bell, Bar, Plastic }

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct ModeSpec {
    pub ratio: f32,
    #[serde(default = "one")] pub gain: f32,
    #[serde(default)] pub t60_s: f32, // 0 = derive from material
}
fn one() -> f32 { 1.0 }

/// (frequency ratios, frequency-dependent damping slope, brightness tilt) per material.
/// Ratios come from closed-form beam/plate/membrane theory: free-free bar
/// (1, 2.756, 5.404, 8.933, 13.34, 18.64), circular membrane Bessel zeros
/// (1, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.500), and the classic church-bell
/// partials hum/prime/tierce/quint/nominal (0.5, 1, 1.183, 1.506, 2, 2.514, 3, 4).
pub fn material_table(m: Material) -> (&'static [f32], f32, f32) {
    match m {
        Material::Metal => (&[1.0, 1.593, 2.136, 2.296, 2.653, 2.918, 3.156, 3.5, 4.06, 4.6, 5.4, 6.3], 0.05, 0.6),
        Material::Glass => (&[1.0, 2.32, 4.25, 6.63, 9.38, 12.5, 16.0, 19.8], 0.12, 0.5),
        Material::Wood => (&[1.0, 2.57, 4.73, 7.5, 10.9, 15.0], 0.55, 0.9),
        Material::Stone => (&[1.0, 1.47, 2.09, 2.56, 3.81, 5.12, 6.6, 8.3], 1.2, 1.1),
        Material::Membrane => (&[1.0, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.5], 0.9, 1.0),
        Material::Bell => (&[0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 3.0, 4.0, 5.33, 6.8], 0.12, 0.45),
        Material::Bar => (&[1.0, 2.756, 5.404, 8.933, 13.344, 18.64], 0.2, 0.7),
        Material::Plastic => (&[1.0, 1.82, 3.05, 4.7, 6.9, 9.4], 1.6, 1.3),
    }
}

pub struct ModalBank {
    f: Vec<f32>,     // base frequencies (Hz)
    t60: Vec<f32>,
    gain: Vec<f32>,
    a1: Vec<f32>,
    a2: Vec<f32>,
    g: Vec<f32>,
    y1: Vec<f32>,
    y2: Vec<f32>,
    sr: f32,
    last_pm: f32,
}

impl ModalBank {
    pub fn from_material(mat: Material, hz: f32, t60: f32, modes: usize, brightness: f32, sr: f32, inharm: &mut dyn FnMut() -> f32) -> Self {
        let (ratios, slope, tilt) = material_table(mat);
        let mut b = Self::empty(sr);
        let hz = clampf(hz, 20.0, sr * 0.4, 440.0);
        let t60 = clampf(t60, 0.01, 30.0, 0.5);
        let bright = clampf(brightness, 0.0, 1.0, 0.5);
        for &r in ratios.iter().take(modes.clamp(1, 32)) {
            let r = r * (1.0 + 0.002 * inharm());
            let f = hz * r;
            if f >= sr * 0.45 { break; }
            // brighter strikes excite upper modes more; tilt is a material constant
            let g = m::pow(r, -(tilt * 2.0 * (1.0 - bright) + 0.15));
            let tk = t60 / (1.0 + slope * (r - 1.0).max(0.0) * 2.0);
            b.push(f, g, tk.max(0.005));
        }
        b.retune(1.0);
        b
    }
    pub fn from_modes(specs: &[ModeSpec], hz: f32, t60: f32, sr: f32) -> Self {
        let mut b = Self::empty(sr);
        for s in specs.iter().take(64) {
            let f = clampf(hz * s.ratio, 20.0, sr * 0.45, 440.0);
            b.push(f, clampf(s.gain, 0.0, 16.0, 1.0), if s.t60_s > 0.0 { s.t60_s } else { t60.max(0.01) });
        }
        b.retune(1.0);
        b
    }
    fn empty(sr: f32) -> Self { Self { f: vec![], t60: vec![], gain: vec![], a1: vec![], a2: vec![], g: vec![], y1: vec![], y2: vec![], sr, last_pm: 0.0 } }
    fn push(&mut self, f: f32, g: f32, t60: f32) {
        for v in [&mut self.a1, &mut self.a2, &mut self.g, &mut self.y1, &mut self.y2] { v.push(0.0); }
        self.f.push(f); self.gain.push(g); self.t60.push(t60);
    }
    pub fn len(&self) -> usize { self.f.len() }
    pub fn is_empty(&self) -> bool { self.f.is_empty() }

    /// Recompute coefficients for a global pitch ratio. Poles are capped at |z| <= 0.99999.
    pub fn retune(&mut self, pm: f32) {
        let pm = clampf(pm, 0.01, 32.0, 1.0);
        if (pm - self.last_pm).abs() < 1e-5 { return; }
        self.last_pm = pm;
        for i in 0..self.f.len() {
            let f = (self.f[i] * pm).min(self.sr * 0.45);
            let w = TAU * f / self.sr;
            let r = t60_coef(self.t60[i], self.sr).min(0.99999);
            self.a1[i] = 2.0 * r * m::cos(w);
            self.a2[i] = -r * r;
            self.g[i] = self.gain[i] * m::sin(w);
        }
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let mut out = 0.0;
        for i in 0..self.f.len() {
            let y = flush(self.g[i] * x + self.a1[i] * self.y1[i] + self.a2[i] * self.y2[i]);
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            out += y;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn impulse_response_rings_at_modal_frequency_and_decays_to_t60() {
        let sr = 48000.0;
        let mut b = ModalBank::from_modes(&[ModeSpec { ratio: 1.0, gain: 1.0, t60_s: 0.5 }], 1000.0, 0.5, sr);
        let mut y = vec![b.tick(1.0)];
        for _ in 1..48000 { y.push(b.tick(0.0)); }
        let peak = |a: usize, c: usize| y[a..c].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak(0, 100) > 0.5);
        let ratio_db = 20.0 * (peak(24000 - 48, 24000 + 48) / peak(0, 48)).log10();
        assert!((ratio_db + 60.0).abs() < 4.0, "decay {ratio_db} dB at t60");
        let zc = y[..4800].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((zc as i32 - 100).abs() <= 2, "zero crossings {zc}");
    }
}
