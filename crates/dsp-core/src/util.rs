//! Numeric helpers. All transcendental functions route through `libm` so that
//! native, Python and WASM builds execute the identical software implementation
//! and therefore produce bit-identical audio for the same scene + seed.

pub mod m {
    #[inline] pub fn sin(x: f32) -> f32 { libm::sinf(x) }
    #[inline] pub fn cos(x: f32) -> f32 { libm::cosf(x) }
    #[inline] pub fn tan(x: f32) -> f32 { libm::tanf(x) }
    #[inline] pub fn exp(x: f32) -> f32 { libm::expf(x) }
    #[inline] pub fn ln(x: f32) -> f32 { libm::logf(x) }
    #[inline] pub fn log10(x: f32) -> f32 { libm::log10f(x) }
    #[inline] pub fn pow(x: f32, y: f32) -> f32 { libm::powf(x, y) }
    #[inline] pub fn sqrt(x: f32) -> f32 { libm::sqrtf(x) }
    #[inline] pub fn atan2(y: f32, x: f32) -> f32 { libm::atan2f(y, x) }
    #[inline] pub fn asin(x: f32) -> f32 { libm::asinf(x) }
}

pub const TAU: f32 = core::f32::consts::TAU;
pub const PI: f32 = core::f32::consts::PI;
/// Natural-log constant for a 60 dB decay: ln(1000).
pub const LN1000: f32 = 6.907_755;
pub const SPEED_OF_SOUND: f32 = 343.0;

#[inline] pub fn db_to_lin(db: f32) -> f32 { m::pow(10.0, db * 0.05) }
#[inline] pub fn lin_to_db(x: f32) -> f32 { 20.0 * m::log10(x.max(1e-9)) }
#[inline] pub fn semis_to_ratio(st: f32) -> f32 { m::pow(2.0, st / 12.0) }
#[inline] pub fn midi_to_hz(n: f32) -> f32 { 440.0 * m::pow(2.0, (n - 69.0) / 12.0) }

/// Denormal / tiny-value guard for recursive state.
#[inline] pub fn flush(x: f32) -> f32 { if x.abs() < 1e-18 { 0.0 } else { x } }
/// Replace NaN/Inf with silence and bound runaway values.
#[inline] pub fn sane(x: f32) -> f32 { if x.is_finite() { x.clamp(-64.0, 64.0) } else { 0.0 } }
/// Per-sample decay coefficient so that a state reaches -60 dB after `t60` seconds.
#[inline] pub fn t60_coef(t60: f32, sr: f32) -> f32 { m::exp(-LN1000 / (t60.max(1e-4) * sr)) }

/// Sanitise a user parameter into `[lo, hi]`, mapping non-finite to `default`.
#[inline] pub fn clampf(x: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if x.is_finite() { x.clamp(lo, hi) } else { default }
}

pub fn is_prime(n: usize) -> bool {
    if n < 2 { return false; }
    let mut i = 2;
    while i * i <= n { if n % i == 0 { return false; } i += 1; }
    true
}
pub fn next_prime(mut n: usize) -> usize { while !is_prime(n) { n += 1; } n }

/// Sine of `p` cycles (period 1) via range reduction + odd Taylor series to x^11
/// (|error| < 6e-8). Pure arithmetic: fast, branch-light and identical on all targets.
#[inline]
pub fn fast_sin_cycles(p: f32) -> f32 {
    let q = p + 0.5;
    let i = q as i32; // truncation; adjust to floor for negatives (avoids a libm call on baseline x86-64)
    let fl = (i - (q < i as f32) as i32) as f32;
    let mut x = (p - fl) * TAU; // [-pi, pi)
    if x > PI * 0.5 { x = PI - x } else if x < -PI * 0.5 { x = -PI - x }
    let x2 = x * x;
    x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362_880.0 + x2 * (-1.0 / 39_916_800.0))))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_sin_matches_libm() {
        let mut worst = 0.0f32;
        for i in -4000..4000 { let p = i as f32 * 0.00025; worst = worst.max((fast_sin_cycles(p) - m::sin(TAU * p)).abs()); }
        assert!(worst < 2e-6, "{worst}");
    }
}

/// Floor for non-negative values via truncation (no libm call).
#[inline] pub fn ffloor_pos(x: f32) -> f32 { (x as u32) as f32 }
