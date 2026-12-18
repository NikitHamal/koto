//! Per-component real-time-factor benchmark: `cargo run --release --example bench`.
use koto_core::render_json;
use std::time::Instant;
fn time(name: &str, voices: &str, extra: &str) {
    let s = format!(r#"{{"seed":1,"duration_s":4.0,{extra}"voices":[{voices}]}}"#);
    let _ = render_json(&s).unwrap();
    let t = Instant::now();
    for _ in 0..5 { let _ = render_json(&s).unwrap(); }
    println!("{name:<22} {:.2} ms per audio-second", t.elapsed().as_secs_f64() / 5.0 / 4.0 * 1000.0);
}
fn main() {
    let n = r#""master":{"preset":"none"},"#;
    time("empty+master", "", "");
    time("empty nomaster", "", n);
    time("room only", r#"{"dur_s":4,"exciter":{"type":"osc"}}"#, r#""master":{"preset":"none"},"room":{},"#);
    time("osc", r#"{"dur_s":4,"exciter":{"type":"osc"}}"#, n);
    time("osc saw x5 unison", r#"{"dur_s":4,"exciter":{"type":"osc","wave":"saw","unison":5}}"#, n);
    time("granular+modal10", r#"{"dur_s":4,"exciter":{"type":"granular","rate":300},"body":{"type":"modal","hz":900,"modes":10}}"#, n);
    time("turbulence+filter", r#"{"dur_s":4,"exciter":{"type":"turbulence"},"filter":{"cutoff_hz":900}}"#, n);
    time("waveguide", r#"{"dur_s":0.01,"tail_s":3.99,"exciter":{"type":"impulse"},"body":{"type":"waveguide"}}"#, n);
    time("bubbles", r#"{"dur_s":4,"exciter":{"type":"bubbles","rate":6}}"#, n);
    time("spatial doppler", r#"{"dur_s":4,"exciter":{"type":"osc"},"spatial":{"x":[{"t":0,"v":-60},{"t":4,"v":60}],"y":8}}"#, n);
}
