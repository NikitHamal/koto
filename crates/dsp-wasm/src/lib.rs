//! WebAssembly runtime: renders a flat render-graph JSON to interleaved-planar f32.
//! Same `libm` math as native, so output is bit-identical to Python/Rust.
use koto_core as core;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Render { left: Vec<f32>, right: Vec<f32>, analysis: String, hash: u64 }

#[wasm_bindgen]
impl Render {
    #[wasm_bindgen(getter)] pub fn left(&self) -> Vec<f32> { self.left.clone() }
    #[wasm_bindgen(getter)] pub fn right(&self) -> Vec<f32> { self.right.clone() }
    #[wasm_bindgen(getter)] pub fn analysis_json(&self) -> String { self.analysis.clone() }
    /// FNV-1a hash of the sample bits (hex string; compared against native for determinism).
    #[wasm_bindgen(getter)] pub fn hash_hex(&self) -> String { format!("{:016x}", self.hash) }
    #[wasm_bindgen(getter)] pub fn sample_rate(&self) -> u32 { core::SAMPLE_RATE }
}

#[wasm_bindgen]
pub fn render(scene_json: &str) -> Result<Render, JsError> {
    let out = core::render_json(scene_json).map_err(|e| JsError::new(&e.to_string()))?;
    let analysis = serde_json::to_string(&out.analysis).map_err(|e| JsError::new(&e.to_string()))?;
    let hash = core::audio_hash(&out.left, &out.right);
    Ok(Render { left: out.left, right: out.right, analysis, hash })
}

#[wasm_bindgen]
pub fn version() -> String { env!("CARGO_PKG_VERSION").to_string() }
