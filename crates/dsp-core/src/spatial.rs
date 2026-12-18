//! 3-D spatialiser: azimuth/elevation/distance trajectories (or Cartesian paths),
//! propagation-delay Doppler, distance-dependent air absorption, interaural time
//! and level differences, and constant-power panning.
use crate::curve::Param;
use crate::filter::OnePole;
use crate::util::*;
use serde::Deserialize;

fn yes() -> bool { true }
fn d_dist() -> Param { Param::Const(1.0) }

#[derive(Deserialize, Clone, Debug)]
pub struct SpatialSpec {
    /// Azimuth in degrees: 0 = front, +90 = right, -90 = left, 180 = behind.
    #[serde(default)] pub az_deg: Param,
    #[serde(default)] pub el_deg: Param,
    #[serde(default = "d_dist")] pub dist_m: Param,
    /// Optional Cartesian path in metres (x right, y front, z up); overrides az/el/dist.
    #[serde(default)] pub x: Option<Param>,
    #[serde(default)] pub y: Option<Param>,
    #[serde(default)] pub z: Option<Param>,
    #[serde(default = "yes")] pub doppler: bool,
    #[serde(default = "yes")] pub air_absorption: bool,
}

impl SpatialSpec {
    pub fn position(&self, t: f32) -> (f32, f32, f32) {
        if self.x.is_some() || self.y.is_some() || self.z.is_some() {
            let x = self.x.as_ref().map_or(0.0, |p| p.eval(t));
            let y = self.y.as_ref().map_or(1.0, |p| p.eval(t));
            let z = self.z.as_ref().map_or(0.0, |p| p.eval(t));
            let d = m::sqrt(x * x + y * y + z * z).max(0.1);
            (m::atan2(x, y) * 180.0 / PI, m::asin((z / d).clamp(-1.0, 1.0)) * 180.0 / PI, d)
        } else {
            (self.az_deg.eval(t), self.el_deg.eval(t), self.dist_m.eval(t).clamp(0.1, 340.0))
        }
    }
    /// True when the source never moves (all parameters constant), so gains/filters are computed once.
    pub fn is_static(&self) -> bool {
        let c = |p: &Option<Param>| p.as_ref().map_or(true, |p| p.is_const());
        self.az_deg.is_const() && self.el_deg.is_const() && self.dist_m.is_const() && c(&self.x) && c(&self.y) && c(&self.z)
    }
    /// Closest approach over the trajectory (sampled), for causal Doppler referencing.
    pub fn min_dist(&self, dur: f32) -> f32 {
        (0..=256).map(|i| self.position(dur * i as f32 / 256.0).2).fold(f32::MAX, f32::min)
    }
    pub fn max_dist(&self, dur: f32) -> f32 {
        (0..=256).map(|i| self.position(dur * i as f32 / 256.0).2).fold(0.0, f32::max)
    }
}

pub struct Spatializer {
    delay: Vec<f32>,
    w: usize,
    itd_l: Vec<f32>,
    itd_r: Vec<f32>,
    iw: usize,
    air: OnePole,
    near: OnePole,
    far: OnePole,
    pub dmin: f32,
    sr: f32,
    g: (f32, f32, f32, f32), // L gain, R gain, delay samples, itd samples (signed: >0 delays left)
    air_on: bool,
    dop: bool,
    is_static: bool,
    ready: bool,
}

impl Spatializer {
    pub fn new(spec: &SpatialSpec, dur: f32, sr: f32) -> Self {
        let dmin = spec.min_dist(dur);
        let max_delay = if spec.doppler { ((spec.max_dist(dur) - dmin) / SPEED_OF_SOUND * sr) as usize + 8 } else { 8 };
        Self { delay: vec![0.0; max_delay + 4], w: 0, itd_l: vec![0.0; 64], itd_r: vec![0.0; 64], iw: 0,
               air: OnePole::lowpass(20000.0, sr), near: OnePole::lowpass(20000.0, sr), far: OnePole::lowpass(20000.0, sr),
               dmin, sr, g: (0.7, 0.7, 0.0, 0.0), air_on: spec.air_absorption, dop: spec.doppler, is_static: spec.is_static(), ready: false }
    }
    pub fn max_extra_samples(&self) -> usize { self.delay.len() }

    /// Control-rate update from the spec at local time `t`.
    pub fn update(&mut self, spec: &SpatialSpec, t: f32) {
        if self.is_static && self.ready { return; }
        self.ready = true;
        let (az, el, d) = spec.position(t);
        let a = az * PI / 180.0;
        let lat = m::sin(a); // -1 (left) .. +1 (right)
        let phi = (lat + 1.0) * PI * 0.25; // constant-power pan law
        let rear = if m::cos(a) < 0.0 { 0.85 } else { 1.0 };
        let elev = 1.0 - 0.25 * m::sin(el * PI / 180.0).abs();
        let dist_g = 1.0 / d.max(1.0);
        let k = dist_g * rear * elev;
        let delay = if self.dop { (d - self.dmin) / SPEED_OF_SOUND * self.sr } else { 0.0 };
        self.g = (m::cos(phi) * k * 1.414, m::sin(phi) * k * 1.414, delay, lat * 0.00066 * self.sr);
        if self.air_on { self.air.a = OnePole::coef(20000.0 / (1.0 + 0.05 * d) * if rear < 1.0 { 0.7 } else { 1.0 }, self.sr); }
        let shadow = OnePole::coef(20000.0 - 15000.0 * lat.abs(), self.sr);
        if lat > 0.0 { self.far.a = shadow; self.near.a = OnePole::coef(20000.0, self.sr); }
        else { self.near.a = OnePole::coef(20000.0, self.sr); self.far.a = shadow; }
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> (f32, f32) {
        let n = self.delay.len();
        self.delay[self.w] = x;
        let rp = self.w as f32 - self.g.2.clamp(0.0, (n - 3) as f32);
        let rp = if rp < 0.0 { rp + n as f32 } else { rp };
        let mut i0 = rp as usize;
        if i0 >= n { i0 -= n; }
        let i1 = if i0 + 1 >= n { 0 } else { i0 + 1 };
        let fr = rp - i0 as f32;
        let mut s = self.delay[i0] * (1.0 - fr) + self.delay[i1] * fr;
        self.w += 1;
        if self.w >= n { self.w = 0; }
        if self.air_on { s = self.air.tick(s); }
        // interaural time + level difference
        let (l_in, r_in) = (s, s);
        let it = self.g.3;
        self.itd_l[self.iw] = l_in; self.itd_r[self.iw] = r_in;
        let rd = |buf: &Vec<f32>, iw: usize, d: f32| -> f32 {
            let d = d.clamp(0.0, 60.0);
            let p = iw as f32 - d;
            let p = if p < 0.0 { p + 64.0 } else { p };
            let i = (p as usize) & 63;
            let f = p - (p as u32) as f32;
            buf[i] * (1.0 - f) + buf[(i + 1) & 63] * f
        };
        let l = rd(&self.itd_l, self.iw, if it > 0.0 { it } else { 0.0 });
        let r = rd(&self.itd_r, self.iw, if it < 0.0 { -it } else { 0.0 });
        self.iw = (self.iw + 1) & 63;
        let (l, r) = if it > 0.0 { (self.far.tick(l), self.near.tick(r)) } else { (self.near.tick(l), self.far.tick(r)) };
        (l * self.g.0, r * self.g.1)
    }
}
