//! Mastering: ITU-R BS.1770-4 K-weighted loudness (integrated, LRA), 4x-oversampled
//! true-peak measurement, look-ahead true-peak limiter, loudness presets, loops.
use crate::util::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy)]
struct Bq { b: [f64; 3], a: [f64; 2], z: [f64; 2] }
impl Bq {
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}
/// K-weighting at 48 kHz: stage 1 high-shelf, stage 2 RLB high-pass (coefficients from BS.1770-4 Table).
fn k_stages() -> [Bq; 2] {
    [Bq { b: [1.53512485958697, -2.69169618940638, 1.19839281085285], a: [-1.69065929318241, 0.73248077421585], z: [0.0; 2] },
     Bq { b: [1.0, -2.0, 1.0], a: [-1.99004745483398, 0.99007225036621], z: [0.0; 2] }]
}

fn to_lufs(ms: f64) -> f64 { -0.691 + 10.0 * ms.max(1e-12).log10() }

/// Mean-square energy of each 100 ms hop of the K-weighted, channel-summed signal.
fn hop_energies(l: &[f32], r: &[f32]) -> Vec<f64> {
    let hop = 4800;
    let (mut sl, mut sr_) = (k_stages(), k_stages());
    let n = l.len().min(r.len());
    let mut out = Vec::with_capacity(n / hop + 1);
    let mut acc = 0.0f64;
    for i in 0..n {
        let (mut a, mut b) = (l[i] as f64, r[i] as f64);
        for s in sl.iter_mut() { a = s.tick(a); }
        for s in sr_.iter_mut() { b = s.tick(b); }
        acc += a * a + b * b;
        if (i + 1) % hop == 0 { out.push(acc / hop as f64); acc = 0.0; }
    }
    if n % hop != 0 && out.is_empty() { out.push(acc / (n % hop).max(1) as f64); }
    out
}

fn gated(blocks: &[f64], rel_db: f64) -> Option<f64> {
    let abs: Vec<f64> = blocks.iter().copied().filter(|&e| to_lufs(e) > -70.0).collect();
    if abs.is_empty() { return None; }
    let rel = to_lufs(abs.iter().sum::<f64>() / abs.len() as f64) + rel_db;
    let keep: Vec<f64> = abs.into_iter().filter(|&e| to_lufs(e) > rel).collect();
    if keep.is_empty() { None } else { Some(to_lufs(keep.iter().sum::<f64>() / keep.len() as f64)) }
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Analysis { pub integrated_lufs: f32, pub lra: f32, pub true_peak_dbtp: f32, pub sample_peak_db: f32, pub momentary_max_lufs: f32, pub short_term_max_lufs: f32 }

/// Gated integrated loudness only (cheap path used before normalisation).
pub fn integrated_lufs(l: &[f32], r: &[f32]) -> f32 {
    let hops = hop_energies(l, r);
    let mom: Vec<f64> = if hops.len() < 4 { vec![hops.iter().sum::<f64>() / hops.len().max(1) as f64] } else { hops.windows(4).map(|s| s.iter().sum::<f64>() / 4.0).collect() };
    gated(&mom, -10.0).unwrap_or_else(|| to_lufs(hops.iter().sum::<f64>() / hops.len().max(1) as f64)) as f32
}

pub fn analyze(l: &[f32], r: &[f32]) -> Analysis {
    let hops = hop_energies(l, r);
    // 400 ms momentary blocks (4 hops, 75% overlap) and 3 s short-term blocks (30 hops)
    let win = |w: usize| -> Vec<f64> {
        if hops.len() < w { vec![hops.iter().sum::<f64>() / hops.len().max(1) as f64] } else { hops.windows(w).map(|s| s.iter().sum::<f64>() / w as f64).collect() }
    };
    let mom = win(4);
    let st = win(30);
    let integ = gated(&mom, -10.0).unwrap_or_else(|| to_lufs(hops.iter().sum::<f64>() / hops.len().max(1) as f64));
    let lra = {
        let abs: Vec<f64> = st.iter().copied().filter(|&e| to_lufs(e) > -70.0).collect();
        if abs.len() < 2 { 0.0 } else {
            let rel = to_lufs(abs.iter().sum::<f64>() / abs.len() as f64) - 20.0;
            let mut v: Vec<f64> = abs.iter().map(|&e| to_lufs(e)).filter(|&x| x > rel).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if v.len() < 2 { 0.0 } else { v[((v.len() - 1) as f64 * 0.95) as usize] - v[((v.len() - 1) as f64 * 0.10) as usize] }
        }
    };
    let mx = |v: &[f64]| v.iter().map(|&e| to_lufs(e)).fold(-120.0, f64::max);
    let sp = l.iter().chain(r.iter()).fold(0.0f32, |a, &x| a.max(x.abs()));
    Analysis { integrated_lufs: integ as f32, lra: lra as f32, true_peak_dbtp: lin_to_db(true_peak(l).max(true_peak(r))),
               sample_peak_db: lin_to_db(sp), momentary_max_lufs: mx(&mom) as f32, short_term_max_lufs: mx(&st) as f32 }
}

/// 4x polyphase windowed-sinc kernel (12 taps/phase) for inter-sample peak estimation.
fn tp_kernel() -> [[f32; 12]; 3] {
    let mut k = [[0.0f32; 12]; 3];
    for (p, row) in k.iter_mut().enumerate() {
        let frac = (p + 1) as f32 / 4.0;
        for (j, c) in row.iter_mut().enumerate() {
            let x = (j as f32 - 5.0) - frac; // tap offset relative to interpolation point
            let sinc = if x.abs() < 1e-6 { 1.0 } else { m::sin(PI * x) / (PI * x) };
            let w = 0.42 + 0.5 * m::cos(PI * x / 6.0) + 0.08 * m::cos(2.0 * PI * x / 6.0); // Blackman over +-6
            *c = sinc * w;
        }
    }
    k
}

/// Inter-sample peak estimate per input sample (max of sample and 3 interpolated points).
/// Samples whose 12-tap neighbourhood provably cannot exceed `floor` (kernel L1 bound)
/// skip the interpolation and return their own magnitude.
fn tp_envelope_floor(x: &[f32], floor: f32) -> Vec<f32> {
    let k = tp_kernel();
    let l1 = k.iter().map(|r| r.iter().map(|c| c.abs()).sum::<f32>()).fold(1.0, f32::max);
    let mut out: Vec<f32> = x.iter().map(|v| v.abs()).collect();
    // zero-padded copy (5 before, 6 after) so every sample sees a full 12-tap window
    let mut pad = vec![0.0f32; x.len() + 11];
    pad[5..5 + x.len()].copy_from_slice(x);
    let chunk = 16usize;
    for s in (0..x.len()).step_by(chunk) {
        let e = (s + chunk).min(x.len());
        let wmax = pad[s..e + 11].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if wmax * l1 <= floor { continue; }
        for i in s..e {
            let w: &[f32] = &pad[i..i + 12];
            let mut pk = out[i];
            for row in k.iter() {
                let acc: f32 = row.iter().zip(w.iter()).map(|(c, v)| c * v).sum();
                pk = pk.max(acc.abs());
            }
            out[i] = pk;
        }
    }
    out
}
pub fn true_peak(x: &[f32]) -> f32 {
    let sp = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    tp_envelope_floor(x, sp).into_iter().fold(0.0, f32::max)
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct MasterSpec {
    #[serde(default)] pub preset: Option<String>,
    #[serde(default)] pub target_lufs: Option<f32>,
    #[serde(default)] pub ceiling_dbtp: Option<f32>,
    #[serde(default)] pub loop_xfade_s: Option<f32>,
    /// Maximum upward gain in dB (prevents amplifying near-silence).
    #[serde(default)] pub max_boost_db: Option<f32>,
}

impl MasterSpec {
    pub fn resolve(&self) -> Option<(f32, f32)> {
        let (t, c) = match self.preset.as_deref() {
            Some("game") => (-16.0, -1.0), Some("film") => (-24.0, -2.0), Some("web") => (-16.0, -1.0), Some("mobile") => (-14.0, -1.0),
            Some("none") => return None, _ => (-16.0, -1.0),
        };
        Some((self.target_lufs.unwrap_or(t), self.ceiling_dbtp.unwrap_or(c)))
    }
}

/// Normalise to target LUFS then enforce a true-peak ceiling with a look-ahead limiter.
pub fn master(l: &mut [f32], r: &mut [f32], target: f32, ceiling_db: f32, max_boost_db: f32, sr: f32) {
    let lufs = integrated_lufs(l, r);
    if lufs > -69.0 {
        let g = db_to_lin((target - lufs).min(max_boost_db));
        for v in l.iter_mut().chain(r.iter_mut()) { *v *= g; }
    }
    limit(l, r, db_to_lin(ceiling_db), sr);
}

pub fn limit(l: &mut [f32], r: &mut [f32], ceil: f32, sr: f32) {
    let n = l.len().min(r.len());
    if n == 0 { return; }
    let (el, er) = (tp_envelope_floor(&l[..n], ceil * 0.98), tp_envelope_floor(&r[..n], ceil * 0.98));
    let need: Vec<f32> = (0..n).map(|i| { let p = el[i].max(er[i]); if p > ceil { ceil / p } else { 1.0 } }).collect();
    let la = ((0.002 * sr) as usize).max(2);
    // sliding minimum over [j, j+la) via monotonic deque
    let mut mins = vec![1.0f32; n];
    let mut dq: std::collections::VecDeque<usize> = Default::default();
    for j in (0..n).rev() {
        while let Some(&b) = dq.back() { if need[b] >= need[j] { dq.pop_back(); } else { break; } }
        dq.push_back(j);
        while let Some(&f) = dq.front() { if f >= j + la { dq.pop_front(); } else { break; } }
        mins[j] = need[*dq.front().unwrap_or(&j)];
    }
    // release smoothing (forward), then boxcar average gives smooth, overshoot-free attack
    let rel = t60_coef(0.08, sr);
    let mut env = vec![1.0f32; n];
    let mut prev = 1.0f32;
    for j in 0..n { prev = mins[j].min(1.0 - (1.0 - prev) * rel); env[j] = prev; }
    // g[i] = mean(env[i-la+1..=i]); every env[j] <= min(need[j..j+la)) <= need[i], so g[i] <= need[i].
    let mut acc: f64 = la as f64; // virtual unity gain before the signal starts
    for i in 0..n {
        acc += env[i] as f64 - if i >= la { env[i - la] as f64 } else { 1.0 };
        let g = ((acc / la as f64) as f32).min(need[i]).min(1.0);
        l[i] *= g; r[i] *= g;
        l[i] = l[i].clamp(-ceil.max(0.001), ceil.max(0.001)); r[i] = r[i].clamp(-ceil.max(0.001), ceil.max(0.001));
    }
}

/// Seamless loop: cross-fade the tail into the head with an equal-power law.
pub fn make_loop(l: &[f32], r: &[f32], xfade: usize) -> (Vec<f32>, Vec<f32>) {
    let n = l.len().min(r.len());
    let x = xfade.min(n / 2);
    if x == 0 { return (l.to_vec(), r.to_vec()); }
    let f = |s: &[f32]| -> Vec<f32> {
        (0..n - x).map(|i| if i < x { let u = i as f32 / x as f32; s[i] * m::sin(PI * 0.5 * u) + s[n - x + i] * m::cos(PI * 0.5 * u) } else { s[i] }).collect()
    };
    (f(&l[..n]), f(&r[..n]))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sine(f: f32, amp: f32, secs: f32) -> Vec<f32> { (0..(48000.0 * secs) as usize).map(|i| amp * m::sin(TAU * f * i as f32 / 48000.0)).collect() }
    #[test]
    fn bs1770_reference_sine() {
        // BS.1770: a 997 Hz full-scale-referenced stereo sine at -23 dBFS peak per channel... mono-equivalent
        // sine of amplitude A on both channels reads  -0.691 + 10 log10(A^2) + ~0 dB K-weight at 1 kHz.
        let x = sine(997.0, 0.1, 5.0);
        let a = analyze(&x, &x);
        // Identical sine on both channels: LUFS equals its amplitude in dBFS (-20 for A = 0.1).
        let expect = 20.0 * 0.1f64.log10();
        assert!((a.integrated_lufs as f64 - expect).abs() < 0.4, "{} vs {}", a.integrated_lufs, expect);
    }
    #[test]
    fn limiter_respects_true_peak_ceiling() {
        let mut l = sine(11025.0, 1.8, 0.5); // fs/4 sine: inter-sample peaks exceed sample peaks
        let mut r = l.clone();
        master(&mut l, &mut r, -12.0, -1.0, 24.0, 48000.0);
        let tp = lin_to_db(true_peak(&l));
        assert!(tp <= -0.9, "true peak {tp}");
    }
    #[test]
    fn loop_is_continuous() {
        let x = sine(220.0, 0.5, 1.0);
        let (l, _) = make_loop(&x, &x, 4800);
        assert_eq!(l.len(), x.len() - 4800);
        assert!((l[l.len() - 1] - l[0]).abs() < 0.1);
    }
}
