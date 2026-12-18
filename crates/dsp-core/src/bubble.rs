//! Minnaert bubble oscillators: a gas bubble of radius `r` in water rings at
//! `f0 = 3.26 / r` Hz (r in metres), with viscous/thermal/radiative damping and an
//! upward chirp as the bubble shrinks. Poisson-distributed bubble births give
//! drips, splashes, streams and boiling.
use crate::rng::ChaCha8;
use crate::util::m;

#[derive(Clone, Copy, Default)]
struct Bubble {
    live: bool,
    phase: f32,
    f0: f32,
    chirp: f32, // relative frequency growth per second
    age: f32,
    amp: f32,
    env: f32,
    mult: f32,
}

pub struct BubbleField {
    pool: [Bubble; 32],
    mask: u32,
    next_birth: f32, // seconds until next bubble
    sr: f32,
}

impl BubbleField {
    pub fn new(sr: f32, rng: &mut ChaCha8, rate: f32) -> Self {
        Self { pool: [Bubble::default(); 32], mask: 0, next_birth: rng.exp_interval(rate.max(0.01)) * 0.5, sr }
    }

    /// Minnaert resonance in Hz for radius in millimetres.
    pub fn minnaert_hz(r_mm: f32) -> f32 { 3.26 / (r_mm.max(0.05) * 1e-3) }

    pub fn spawn(&mut self, rng: &mut ChaCha8, r_min: f32, r_max: f32, amp: f32, pitch: f32) {
        // log-uniform radius: small bubbles are far more common than large ones
        let lr = m::ln(r_min) + (m::ln(r_max) - m::ln(r_min)) * rng.uniform();
        let r = m::exp(lr);
        let f0 = (Self::minnaert_hz(r) * pitch).clamp(80.0, self.sr * 0.45);
        // empirical damping (van den Doel form): d = 0.043 f + 0.0014 f^1.5
        let decay = 0.043 * f0 + 0.0014 * f0 * m::sqrt(f0);
        // In dense splashes keep the strongest ringing modes instead of
        // repeatedly cutting off the last oscillator at full amplitude.
        let slot = if self.mask == u32::MAX {
            let mut quiet = 0;
            for i in 1..self.pool.len() {
                let strength = |b: &Bubble| b.amp.abs() * b.env;
                if strength(&self.pool[i]) < strength(&self.pool[quiet]) { quiet = i; }
            }
            quiet
        } else { (!self.mask).trailing_zeros() as usize };
        self.mask |= 1 << slot;
        self.pool[slot] = Bubble {
            live: true, phase: 0.0, f0, chirp: 0.1 * decay, age: 0.0, env: 1.0, mult: m::exp(-decay / self.sr),
            amp: amp * (0.25 + 0.75 * r / r_max.max(1e-3)) * (0.6 + 0.4 * rng.uniform()),
        };
    }

    #[inline]
    pub fn tick(&mut self, rng: &mut ChaCha8, rate: f32, r_min: f32, r_max: f32, amp: f32, pitch: f32) -> f32 {
        let dt = 1.0 / self.sr;
        self.next_birth -= dt;
        if self.next_birth <= 0.0 {
            self.spawn(rng, r_min, r_max, amp, pitch);
            self.next_birth += rng.exp_interval(rate.max(0.01));
        }
        let mut out = 0.0;
        let mut bits = self.mask;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let b = &mut self.pool[i];
            let env = b.env;
            b.env = crate::util::flush(b.env * b.mult);
            if env < 1e-4 { b.live = false; self.mask &= !(1 << i); continue; }
            // attack ramp over ~1/4 period avoids a click at birth
            let atk = (b.age * b.f0 * 4.0).min(1.0);
            out += b.amp * env * atk * crate::util::fast_sin_cycles(b.phase);
            // Small radii can start at the frequency ceiling. Clamp the
            // instantaneous resonance too so the upward sweep cannot fold.
            b.phase += (b.f0 * (1.0 + b.chirp * b.age)).min(self.sr * 0.45) * dt;
            if b.phase > 1.0 { b.phase -= 1.0; }
            b.age += dt;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minnaert_known_value() {
        // A 3 mm bubble rings near 1.09 kHz.
        let f = BubbleField::minnaert_hz(3.0);
        assert!((f - 1086.7).abs() < 2.0, "{f}");
    }
    #[test]
    fn saturated_field_reuses_weakest_mode() {
        let mut rng = ChaCha8::from_seed(1, 0);
        let mut field = BubbleField::new(48000.0, &mut rng, 1.0);
        for _ in 0..32 { field.spawn(&mut rng, 3.0, 3.0, 1.0, 1.0); }
        field.pool[7].env = 0.001;
        field.spawn(&mut rng, 1.0, 1.0, 1.0, 1.0);
        assert!(field.pool[7].f0 > 3000.0);
        assert!(field.pool[31].f0 < 1200.0);
    }
    #[test]
    fn chirp_stays_below_nyquist() {
        let mut rng = ChaCha8::from_seed(2, 0);
        let mut field = BubbleField::new(48000.0, &mut rng, 0.1);
        field.spawn(&mut rng, 0.06, 0.06, 1.0, 1.0);
        for _ in 0..48 {
            let prev = field.pool[0].phase;
            field.tick(&mut rng, 0.1, 0.06, 0.06, 1.0, 1.0);
            assert!((field.pool[0].phase - prev).rem_euclid(1.0) <= 0.45001);
        }
    }
    #[test]
    fn bounded_output() {
        let mut rng = ChaCha8::from_seed(3, 0);
        let mut bf = BubbleField::new(48000.0, &mut rng, 200.0);
        let mut peak = 0.0f32;
        for _ in 0..48000 { peak = peak.max(bf.tick(&mut rng, 200.0, 0.3, 8.0, 1.0, 1.0).abs()); }
        assert!(peak > 0.01 && peak < 40.0);
    }
}
