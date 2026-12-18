//! Integration tests: numerical stability across extreme parameters, bit-exact
//! determinism, spatial/Doppler behaviour and the real-time-factor benchmark.
use koto_core::{audio_hash, render_json};
use std::time::Instant;

const RICH: &str = r#"{
 "seed": 42, "room": {"rt60_s": 1.4, "wet_db": -12},
 "master": {"preset": "game"},
 "voices": [
  {"id":"rain","start_s":0,"dur_s":4,"gain_db":-6,"exciter":{"type":"granular","rate":300,"jitter":1.0},
   "body":{"type":"modal","material":"metal","hz":900,"t60_s":0.25,"modes":10},
   "spatial":{"az_deg":-30,"dist_m":4}},
  {"id":"fly","start_s":0.5,"dur_s":3,"exciter":{"type":"turbulence","center_hz":900,"q":1.5},
   "filter":{"mode":"bandpass","cutoff_hz":900,"q":2},
   "auto":{"gain_db":[{"t":0,"v":-30},{"t":1.5,"v":0,"shape":"s_curve"},{"t":3,"v":-30}]},
   "spatial":{"x":[{"t":0,"v":-60},{"t":3,"v":60}],"y":8,"z":2}},
  {"id":"pluck","start_s":1,"dur_s":0.01,"tail_s":2.5,"exciter":{"type":"impulse"},
   "body":{"type":"waveguide","kind":"string","hz":196,"t60_s":2.5}},
  {"id":"drip","start_s":0,"dur_s":4,"exciter":{"type":"bubbles","rate":6},"gain_db":-8},
  {"id":"sweep","start_s":2,"dur_s":2,"exciter":{"type":"osc","wave":"saw","hz":80,"unison":5,"detune_cents":14},
   "auto":{"pitch_st":[{"t":0,"v":0},{"t":2,"v":36,"shape":"exponential"}]}}
 ]}"#;

#[test]
fn deterministic_bit_exact() {
    let a = render_json(RICH).unwrap();
    let b = render_json(RICH).unwrap();
    assert_eq!(audio_hash(&a.left, &a.right), audio_hash(&b.left, &b.right));
    let c = render_json(&RICH.replace("\"seed\": 42", "\"seed\": 43")).unwrap();
    assert_ne!(audio_hash(&a.left, &a.right), audio_hash(&c.left, &c.right));
}

#[test]
fn master_hits_ceiling_and_stays_finite() {
    let a = render_json(RICH).unwrap();
    assert!(a.left.iter().chain(a.right.iter()).all(|v| v.is_finite()));
    assert!(a.analysis.true_peak_dbtp <= -0.9, "tp {}", a.analysis.true_peak_dbtp);
    assert!(a.analysis.integrated_lufs > -24.0 && a.analysis.integrated_lufs < -12.0, "{}", a.analysis.integrated_lufs);
}

#[test]
fn extreme_parameters_never_nan_or_explode() {
    let hz = [-5.0f64, 0.0, 1.0, 20.0, 20000.0, 1e7, 1e30];
    for (i, h) in hz.iter().enumerate() {
        for exc in [
            format!(r#"{{"type":"osc","wave":"fm","hz":{h},"fm_depth":1e6,"unison":99}}"#),
            format!(r#"{{"type":"granular","rate":{h},"jitter":9,"grain_s":{h}}}"#),
            format!(r#"{{"type":"friction","velocity":{h},"pressure":{h},"grain_hz":{h}}}"#),
            format!(r#"{{"type":"turbulence","center_hz":{h},"q":{h}}}"#),
            format!(r#"{{"type":"bubbles","rate":{h},"r_min_mm":{h},"r_max_mm":{h}}}"#),
        ] {
            for body in [
                r#"null"#.to_string(),
                format!(r#"{{"type":"modal","material":"glass","hz":{h},"t60_s":{h},"modes":99}}"#),
                format!(r#"{{"type":"waveguide","kind":"pipe","hz":{h},"t60_s":{h},"brightness":{h}}}"#),
            ] {
                let scene = format!(r#"{{"seed":{i},"master":{{"preset":"none"}},"room":{{"rt60_s":{h},"size":{h},"damping":{h},"wet_db":{h}}},
                  "voices":[{{"dur_s":0.3,"tail_s":0.3,"gain_db":{h},"exciter":{exc},"body":{body},
                  "filter":{{"cutoff_hz":{h},"q":{h}}},"auto":{{"pitch_st":{h},"gain_db":{h}}},
                  "spatial":{{"az_deg":{h},"el_deg":{h},"dist_m":{h}}}}}]}}"#);
                let r = render_json(&scene).unwrap_or_else(|e| panic!("{e}\n{scene}"));
                let pk = r.left.iter().chain(r.right.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(pk.is_finite() && pk <= 64.0 * 4.0, "peak {pk} for {scene}");
            }
        }
    }
}

#[test]
fn doppler_flyby_pitch_drops_after_passing() {
    let s = r#"{"master":{"preset":"none"},"voices":[{"dur_s":3,"exciter":{"type":"osc","hz":1000},
      "spatial":{"x":[{"t":0,"v":-40},{"t":3,"v":40}],"y":3}}]}"#;
    let r = render_json(s).unwrap();
    let hz = |a: usize, b: usize| r.left[a..b].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f32 * 48000.0 / (b - a) as f32;
    let (before, after) = (hz(4800, 14400), hz(129600, 139200));
    assert!(before > 1040.0 && after < 960.0, "approach {before} Hz, recede {after} Hz");
}

#[test]
fn rejects_bad_input_without_panicking() {
    assert!(render_json("not json").is_err());
    assert!(render_json(r#"{"sample_rate":44100,"voices":[]}"#).is_err());
    assert!(render_json(r#"{"voices":[]}"#).is_ok());
}

#[test]
fn real_time_factor_below_0_015() {
    // Scene is 4 s of audio with 5 voices, spatial Doppler, FDN reverb and mastering.
    let _ = render_json(RICH).unwrap(); // warm
    let runs = 5;
    let t0 = Instant::now();
    for _ in 0..runs { let _ = render_json(RICH).unwrap(); }
    let secs = t0.elapsed().as_secs_f64() / runs as f64;
    let rtf = secs / 4.5;
    println!("RTF = {rtf:.5} ({:.2} ms per second of audio)", rtf * 1000.0);
    if !cfg!(debug_assertions) { assert!(rtf < 0.015, "RTF {rtf}"); }
}
