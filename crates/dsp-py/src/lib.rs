//! Python bindings: thin, zero-PyTorch bridge over `koto-dsp-core`. Audio crosses the
//! boundary as little-endian f32 byte buffers (wrapped by `numpy.frombuffer` in Python).
use koto_core as core;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn to_bytes(x: &[f32]) -> Vec<u8> { x.iter().flat_map(|v| v.to_le_bytes()).collect() }
fn from_bytes(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// Render a flat render-graph JSON. Returns (left_f32le, right_f32le, sample_rate, analysis_json, hash).
#[pyfunction]
fn render_json<'py>(py: Python<'py>, scene: &str) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, u32, String, u64)> {
    let scene = scene.to_owned();
    let out = py.allow_threads(|| core::render_json(&scene)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let analysis = serde_json::to_string(&out.analysis).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let hash = core::audio_hash(&out.left, &out.right);
    Ok((PyBytes::new(py, &to_bytes(&out.left)), PyBytes::new(py, &to_bytes(&out.right)), out.sample_rate, analysis, hash))
}

/// BS.1770-4 loudness / LRA / true-peak analysis of stereo f32le buffers.
#[pyfunction]
fn analyze(py: Python<'_>, left: &[u8], right: &[u8]) -> PyResult<String> {
    let (l, r) = (from_bytes(left), from_bytes(right));
    let a = py.allow_threads(|| core::analyze(&l, &r));
    serde_json::to_string(&a).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(render_json, m)?)?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
