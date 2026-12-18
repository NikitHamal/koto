//! ChaCha8 stream cipher used as a deterministic PRNG (RFC 8439 quarter-round,
//! 8 rounds, original 64-bit counter / 64-bit nonce layout). Written from the
//! public specification; output is bit-exact on every platform.

#[derive(Clone)]
pub struct ChaCha8 {
    key: [u32; 8],
    counter: u64,
    nonce: [u32; 2],
    buf: [u32; 16],
    idx: usize,
}

#[inline]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]); s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]); s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl ChaCha8 {
    pub fn from_key(key: [u32; 8], counter: u64, nonce: [u32; 2]) -> Self {
        Self { key, counter, nonce, buf: [0; 16], idx: 16 }
    }
    /// Expand a 64-bit seed (+ independent stream id) into a full 256-bit key.
    pub fn from_seed(seed: u64, stream: u64) -> Self {
        let mut s = seed;
        let mut key = [0u32; 8];
        for i in 0..4 {
            let v = splitmix64(&mut s);
            key[2 * i] = v as u32;
            key[2 * i + 1] = (v >> 32) as u32;
        }
        Self::from_key(key, 0, [stream as u32, (stream >> 32) as u32])
    }
    fn refill(&mut self) {
        let mut s = [0u32; 16];
        s[0] = 0x6170_7865; s[1] = 0x3320_646e; s[2] = 0x7962_2d32; s[3] = 0x6b20_6574;
        s[4..12].copy_from_slice(&self.key);
        s[12] = self.counter as u32; s[13] = (self.counter >> 32) as u32;
        s[14] = self.nonce[0]; s[15] = self.nonce[1];
        let init = s;
        for _ in 0..4 {
            qr(&mut s, 0, 4, 8, 12); qr(&mut s, 1, 5, 9, 13);
            qr(&mut s, 2, 6, 10, 14); qr(&mut s, 3, 7, 11, 15);
            qr(&mut s, 0, 5, 10, 15); qr(&mut s, 1, 6, 11, 12);
            qr(&mut s, 2, 7, 8, 13); qr(&mut s, 3, 4, 9, 14);
        }
        for i in 0..16 { self.buf[i] = s[i].wrapping_add(init[i]); }
        self.counter = self.counter.wrapping_add(1);
        self.idx = 0;
    }
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 16 { self.refill(); }
        let v = self.buf[self.idx];
        self.idx += 1;
        v
    }
    /// Uniform in `[0, 1)` with 24 bits of resolution.
    #[inline] pub fn uniform(&mut self) -> f32 { (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0) }
    /// Uniform in `[-1, 1)`.
    #[inline] pub fn bipolar(&mut self) -> f32 { self.uniform() * 2.0 - 1.0 }
    /// Exponential variate with the given rate (events per unit); Poisson inter-arrivals.
    #[inline] pub fn exp_interval(&mut self, rate: f32) -> f32 {
        let u = 1.0 - self.uniform();
        -crate::util::m::ln(u) / rate.max(1e-6)
    }
    /// Approximately standard-normal (Irwin–Hall, n = 6; bounded tails, no transcendentals).
    #[inline] pub fn gauss(&mut self) -> f32 {
        let mut s = 0.0;
        for _ in 0..6 { s += self.uniform(); }
        (s - 3.0) * 1.414_213_6
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chacha8_reference_vector() {
        // ChaCha8, all-zero key/nonce/counter: first keystream bytes 3e 00 ef 2f 89 5f 40 d6 ...
        let mut r = ChaCha8::from_key([0; 8], 0, [0, 0]);
        assert_eq!(r.next_u32(), 0x2fef_003e);
        assert_eq!(r.next_u32(), 0xd640_5f89);
    }
    #[test]
    fn deterministic_and_independent_streams() {
        let (mut a, mut b, mut c) = (ChaCha8::from_seed(7, 0), ChaCha8::from_seed(7, 0), ChaCha8::from_seed(7, 1));
        let (va, vb, vc): (Vec<u32>, Vec<u32>, Vec<u32>) = (
            (0..64).map(|_| a.next_u32()).collect(), (0..64).map(|_| b.next_u32()).collect(), (0..64).map(|_| c.next_u32()).collect());
        assert_eq!(va, vb);
        assert_ne!(va, vc);
    }
    #[test]
    fn uniform_range() {
        let mut r = ChaCha8::from_seed(1, 0);
        for _ in 0..10_000 { let u = r.uniform(); assert!((0.0..1.0).contains(&u)); }
    }
}
