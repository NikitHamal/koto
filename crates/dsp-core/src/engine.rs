//! Voice graph + scene renderer: exciter -> body -> filter -> envelope -> spatialiser,
//! summed into a dry bus and an FDN send bus, then looped / mastered.
use crate::curve::Param;
use crate::exciter::{Exciter, ExciterSpec};
use crate::fdn::{Fdn, RoomSpec};
use crate::filter::{FilterMode, Svf};
use crate::master::{self, Analysis, MasterSpec};
use crate::modal::{Material, ModalBank, ModeSpec};
use crate::rng::ChaCha8;
use crate::spatial::{SpatialSpec, Spatializer};
use crate::util::*;
use crate::waveguide::{GuideKind, Waveguide};
use serde::Deserialize;

pub const SAMPLE_RATE: u32 = 48_000;
const CTL: usize = 16; // control-rate block (samples)
pub const MAX_SECONDS: f32 = 120.0;

#[derive(Debug)]
pub enum KotoError { Parse(String), Invalid(String) }
impl std::fmt::Display for KotoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Parse(s) => write!(f, "scene parse error: {s}"), Self::Invalid(s) => write!(f, "invalid scene: {s}") }
    }
}
impl std::error::Error for KotoError {}

fn d_hz() -> f32 { 440.0 }
fn d_t60() -> f32 { 0.6 }
fn d_modes() -> u32 { 12 }
fn half() -> f32 { 0.5 }
fn d_q() -> f32 { 0.707 }
fn d_cut() -> f32 { 1000.0 }
fn d_send() -> f32 { -16.0 }
fn d_dur() -> f32 { 0.5 }
fn d_sr() -> u32 { SAMPLE_RATE }
fn yes() -> bool { true }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BodySpec {
    Modal { #[serde(default)] material: Material, #[serde(default = "d_hz")] hz: f32, #[serde(default = "d_t60")] t60_s: f32,
            #[serde(default = "d_modes")] modes: u32, #[serde(default = "half")] brightness: f32,
            #[serde(default)] explicit: Vec<ModeSpec>, #[serde(default)] dry: f32 },
    Waveguide { #[serde(default)] kind: GuideKind, #[serde(default = "d_hz")] hz: f32, #[serde(default = "d_t60")] t60_s: f32,
                #[serde(default = "half")] brightness: f32, #[serde(default)] dry: f32 },
}

#[derive(Deserialize, Clone, Debug)]
pub struct FilterSpec { #[serde(default)] pub mode: FilterMode, #[serde(default = "d_cut")] pub cutoff_hz: f32, #[serde(default = "d_q")] pub q: f32 }

#[derive(Deserialize, Clone, Debug, Default)]
pub struct AutoSpec {
    #[serde(default)] pub gain_db: Param,
    #[serde(default)] pub pitch_st: Param,
    #[serde(default)] pub cutoff_hz: Option<Param>,
    #[serde(default)] pub resonance: Option<Param>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct VoiceSpec {
    #[serde(default)] pub id: String,
    #[serde(default)] pub start_s: f32,
    #[serde(default = "d_dur")] pub dur_s: f32,
    #[serde(default)] pub tail_s: f32,
    #[serde(default)] pub gain_db: f32,
    pub exciter: ExciterSpec,
    #[serde(default)] pub body: Option<BodySpec>,
    #[serde(default)] pub filter: Option<FilterSpec>,
    #[serde(default)] pub auto: AutoSpec,
    #[serde(default)] pub spatial: Option<SpatialSpec>,
    #[serde(default = "d_send")] pub send_db: f32,
    /// Simple constant-power pan (-1 left .. +1 right) used when no `spatial` block is given.
    #[serde(default)] pub pan: f32,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SceneSpec {
    #[serde(default = "d_sr")] pub sample_rate: u32,
    #[serde(default)] pub duration_s: Option<f32>,
    #[serde(default)] pub seed: u64,
    pub voices: Vec<VoiceSpec>,
    #[serde(default)] pub room: Option<RoomSpec>,
    #[serde(default)] pub master: MasterSpec,
    /// Skip the post-master loudness report (saves ~1 ms per audio second).
    #[serde(default = "yes")] pub analyze: bool,
}

pub struct Rendered { pub left: Vec<f32>, pub right: Vec<f32>, pub sample_rate: u32, pub analysis: Analysis }

enum Body { None, Modal(ModalBank, f32), Guide(Waveguide, f32) }

fn render_voice(v: &VoiceSpec, idx: usize, seed: u64, sr: f32, l: &mut [f32], r: &mut [f32], send: &mut [f32]) {
    let mut rng = ChaCha8::from_seed(seed, idx as u64 + 1);
    let dur = clampf(v.dur_s, 0.001, 60.0, 0.1);
    let tail = clampf(v.tail_s, 0.0, 30.0, 0.0);
    let n_src = (dur * sr) as usize;
    let mut spat = v.spatial.as_ref().map(|s| Spatializer::new(s, dur + tail, sr));
    let extra = spat.as_ref().map_or(0, |s| s.max_extra_samples());
    let n_total = ((dur + tail) * sr) as usize + extra;
    let start = (clampf(v.start_s, 0.0, MAX_SECONDS, 0.0) * sr) as usize;
    let mut ex = Exciter::new(&v.exciter, sr, &mut rng);
    let mut body = match &v.body {
        None => Body::None,
        Some(BodySpec::Modal { material, hz, t60_s, modes, brightness, explicit, dry }) => {
            let mut jit = || rng.bipolar();
            Body::Modal(if explicit.is_empty() { ModalBank::from_material(*material, *hz, *t60_s, *modes as usize, *brightness, sr, &mut jit) }
                        else { ModalBank::from_modes(explicit, *hz, *t60_s, sr) }, *dry)
        }
        Some(BodySpec::Waveguide { kind, hz, t60_s, brightness, dry }) => Body::Guide(Waveguide::new(*kind, *hz, *t60_s, *brightness, sr), *dry),
    };
    let mut svf = v.filter.as_ref().map(|f| Svf::new(f.mode, sr));
    let gain0 = db_to_lin(clampf(v.gain_db, -120.0, 48.0, 0.0));
    let send_g = db_to_lin(clampf(v.send_db, -120.0, 24.0, -120.0));
    let (fade_in, fade_out) = match v.exciter { ExciterSpec::Impulse { .. } => (false, false), ExciterSpec::NoiseBurst { .. } => (false, true), _ => (true, true) };
    let fo = (480.min(n_src / 2)).max(1);
    let pphi = (clampf(v.pan, -1.0, 1.0, 0.0) + 1.0) * PI * 0.25;
    let (pgl, pgr) = (m::cos(pphi) * 1.414_213_6, m::sin(pphi) * 1.414_213_6);
    let (mut amp, mut step) = (db_to_lin(v.auto.gain_db.eval(0.0)), 0.0f32);
    for i in 0..n_total {
        let o = start + i;
        if o >= l.len() { break; }
        if i % CTL == 0 {
            let t = i as f32 / sr;
            let pm = semis_to_ratio(clampf(v.auto.pitch_st.eval(t), -96.0, 96.0, 0.0));
            ex.update(t, pm);
            match &mut body { Body::Modal(b, _) => b.retune(pm), Body::Guide(g, _) => g.set_pitch(pm), Body::None => {} }
            if let (Some(s), Some(f)) = (svf.as_mut(), v.filter.as_ref()) {
                let c = v.auto.cutoff_hz.as_ref().map_or(f.cutoff_hz, |p| p.eval(t));
                let q = v.auto.resonance.as_ref().map_or(f.q, |p| p.eval(t));
                s.set(c, q);
            }
            let target = db_to_lin(clampf(v.auto.gain_db.eval(t + CTL as f32 / sr), -120.0, 48.0, 0.0));
            step = (target - amp) / CTL as f32;
            if let (Some(s), Some(sp)) = (spat.as_mut(), v.spatial.as_ref()) { s.update(sp, t); }
        }
        let x = if i < n_src {
            let mut g = 1.0;
            if fade_in { g *= ((i + 1) as f32 / 48.0).min(1.0); }
            if fade_out { g *= ((n_src - i) as f32 / fo as f32).min(1.0); }
            ex.tick(&mut rng) * g
        } else { 0.0 };
        let mut y = match &mut body {
            Body::None => x,
            Body::Modal(b, dry) => b.tick(x) + *dry * x,
            Body::Guide(g, dry) => g.tick(x) + *dry * x,
        };
        if let Some(s) = svf.as_mut() { y = s.tick(y); }
        amp += step;
        y = sane(y * amp * gain0);
        if i + 240 > n_total { y *= (n_total - i) as f32 / 240.0; }
        send[o] += y * send_g;
        let (yl, yr) = match spat.as_mut() { Some(s) => s.tick(y), None => (y * pgl, y * pgr) };
        l[o] += yl; r[o] += yr;
    }
}

pub fn render_scene(spec: &SceneSpec) -> Result<Rendered, KotoError> {
    if spec.sample_rate != SAMPLE_RATE { return Err(KotoError::Invalid(format!("sample_rate must be {SAMPLE_RATE}"))); }
    if spec.voices.len() > 512 { return Err(KotoError::Invalid("at most 512 voices".into())); }
    let sr = SAMPLE_RATE as f32;
    let mut end = 0.1f32;
    for v in &spec.voices {
        let spat_extra = v.spatial.as_ref().map_or(0.0, |s| (s.max_dist(v.dur_s.max(0.0) + v.tail_s.max(0.0)) - s.min_dist(v.dur_s.max(0.0) + v.tail_s.max(0.0))) / SPEED_OF_SOUND);
        end = end.max(clampf(v.start_s, 0.0, MAX_SECONDS, 0.0) + clampf(v.dur_s, 0.001, 60.0, 0.1) + clampf(v.tail_s, 0.0, 30.0, 0.0) + spat_extra);
    }
    let room_tail = spec.room.as_ref().map_or(0.0, |r| clampf(r.rt60_s, 0.05, 20.0, 1.2).min(3.0));
    let total_s = match spec.duration_s { Some(d) => clampf(d, 0.05, MAX_SECONDS, 1.0), None => (end + room_tail).min(MAX_SECONDS) };
    let n = (total_s * sr) as usize;
    let (mut l, mut r, mut send) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for (i, v) in spec.voices.iter().enumerate() { render_voice(v, i, spec.seed, sr, &mut l, &mut r, &mut send); }
    if let Some(room) = &spec.room {
        let mut fdn = Fdn::new(room, sr);
        for i in 0..n { let (a, b) = fdn.tick(send[i]); l[i] += a; r[i] += b; }
    }
    for v in l.iter_mut().chain(r.iter_mut()) { *v = sane(*v); }
    if let Some(x) = spec.master.loop_xfade_s {
        let (a, b) = master::make_loop(&l, &r, (clampf(x, 0.0, 10.0, 0.0) * sr) as usize);
        l = a; r = b;
    }
    if let Some((target, ceil)) = spec.master.resolve() {
        master::master(&mut l, &mut r, target, ceil, spec.master.max_boost_db.unwrap_or(48.0), sr);
    }
    let analysis = if spec.analyze { master::analyze(&l, &r) } else { Analysis::default() };
    Ok(Rendered { left: l, right: r, sample_rate: SAMPLE_RATE, analysis })
}

pub fn render_json(json: &str) -> Result<Rendered, KotoError> {
    let spec: SceneSpec = serde_json::from_str(json).map_err(|e| KotoError::Parse(e.to_string()))?;
    render_scene(&spec)
}
