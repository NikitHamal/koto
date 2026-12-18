//! Continuous automation: breakpoint envelopes with per-segment interpolation shape.
use crate::util::{m, PI};
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    #[default]
    Linear,
    Exponential,
    EaseInOut,
    SCurve,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct Pt {
    pub t: f32,
    pub v: f32,
    /// Shape of the segment that *starts* at this point.
    #[serde(default)]
    pub shape: Shape,
}

/// A parameter is either a constant or a breakpoint curve (time in seconds from voice start).
#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Param {
    Const(f32),
    Points(Vec<Pt>),
}

impl Default for Param {
    fn default() -> Self { Param::Const(0.0) }
}

#[inline]
fn shape_u(shape: Shape, u: f32) -> f32 {
    match shape {
        Shape::Linear | Shape::Exponential => u,
        Shape::EaseInOut => 0.5 - 0.5 * m::cos(PI * u),
        Shape::SCurve => u * u * u * (u * (u * 6.0 - 15.0) + 10.0),
    }
}

impl Param {
    pub fn constant(v: f32) -> Self { Param::Const(v) }
    pub fn is_const(&self) -> bool {
        match self { Param::Const(_) => true, Param::Points(p) => p.len() <= 1 }
    }
    /// Evaluate at time `t` (clamped to the first/last breakpoint). Never returns NaN.
    pub fn eval(&self, t: f32) -> f32 {
        let v = match self {
            Param::Const(c) => *c,
            Param::Points(p) => {
                if p.is_empty() { return 0.0; }
                if t <= p[0].t { return fin(p[0].v); }
                let last = p[p.len() - 1];
                if t >= last.t { return fin(last.v); }
                // binary search for the segment containing t
                let (mut lo, mut hi) = (0usize, p.len() - 1);
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if p[mid].t <= t { lo = mid } else { hi = mid }
                }
                let (a, b) = (p[lo], p[hi]);
                let span = (b.t - a.t).max(1e-9);
                let u = ((t - a.t) / span).clamp(0.0, 1.0);
                if a.shape == Shape::Exponential && a.v * b.v > 0.0 {
                    a.v * m::pow(b.v / a.v, u)
                } else {
                    let w = shape_u(a.shape, u);
                    a.v + (b.v - a.v) * w
                }
            }
        };
        fin(v)
    }
    /// Min/max over the curve's breakpoints (used for sizing delay lines).
    pub fn bounds(&self) -> (f32, f32) {
        match self {
            Param::Const(c) => (*c, *c),
            Param::Points(p) => p.iter().fold((f32::MAX, f32::MIN), |(lo, hi), q| (lo.min(q.v), hi.max(q.v))),
        }
    }
}

#[inline] fn fin(v: f32) -> f32 { if v.is_finite() { v } else { 0.0 } }

#[cfg(test)]
mod tests {
    use super::*;
    fn pts(shape: Shape) -> Param {
        Param::Points(vec![Pt { t: 0.0, v: 1.0, shape }, Pt { t: 1.0, v: 100.0, shape }])
    }
    #[test]
    fn endpoints_and_clamp() {
        for s in [Shape::Linear, Shape::Exponential, Shape::EaseInOut, Shape::SCurve] {
            let p = pts(s);
            assert!((p.eval(-1.0) - 1.0).abs() < 1e-5 && (p.eval(0.0) - 1.0).abs() < 1e-5);
            assert!((p.eval(1.0) - 100.0).abs() < 1e-3 && (p.eval(5.0) - 100.0).abs() < 1e-3);
        }
    }
    #[test]
    fn exponential_midpoint_is_geometric_mean() {
        assert!((pts(Shape::Exponential).eval(0.5) - 10.0).abs() < 1e-3);
        assert!((pts(Shape::Linear).eval(0.5) - 50.5).abs() < 1e-3);
        assert!((pts(Shape::SCurve).eval(0.5) - 50.5).abs() < 1e-3);
    }
    #[test]
    fn parses_constant_or_points() {
        let a: Param = serde_json::from_str("3.5").unwrap();
        let b: Param = serde_json::from_str(r#"[{"t":0,"v":1},{"t":2,"v":3,"shape":"ease_in_out"}]"#).unwrap();
        assert_eq!(a.eval(9.0), 3.5);
        assert!((b.eval(1.0) - 2.0).abs() < 1e-5);
    }
}
