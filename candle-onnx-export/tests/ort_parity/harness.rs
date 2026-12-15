//! Shared harness for the ONNX Runtime parity tests.

use std::{
    borrow::Cow,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use candle_core::{DType, Device, Tensor};
use candle_onnx_export::{ExportOptions, OnnxGraph};
use ort::{
    environment::Environment,
    session::{Session, SessionInputValue},
    value::{DynValue, Tensor as OrtTensor, ValueType},
};

pub type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Elementwise tolerance `|candle - ort| <= atol + rtol * |candle|`.
#[derive(Debug, Clone, Copy)]
pub struct Tol {
    pub atol: f32,
    pub rtol: f32,
}

impl Tol {
    /// Default for f32 graphs. Kernels differ (BLAS vs. MLAS, erf/exp approximations), so
    /// bit-exactness is not expected, but anything beyond this indicates a real mismatch.
    pub const F32: Tol = Tol {
        atol: 1e-5,
        rtol: 1e-4,
    };
    /// Pure data-movement graphs must be bit-exact.
    pub const EXACT: Tol = Tol {
        atol: 0.0,
        rtol: 0.0,
    };
    /// Longer reductions/recurrences accumulate more rounding.
    pub const LOOSE: Tol = Tol {
        atol: 1e-4,
        rtol: 1e-3,
    };
}

/// A runtime output converted to host data.
#[derive(Debug, Clone)]
pub enum Out {
    F32(Vec<usize>, Vec<f32>),
    I64(Vec<usize>, Vec<i64>),
}

impl Out {
    pub fn dims(&self) -> &[usize] {
        match self {
            Out::F32(d, _) | Out::I64(d, _) => d,
        }
    }
}

fn ort_env() -> &'static Environment {
    static ENV: OnceLock<Environment> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("candle-onnx-export-parity")
            .build()
            .expect("failed to initialise ONNX Runtime environment")
    })
}

/// Deterministic pseudo-random f32 values in `[-scale, scale)` (no RNG dependency, stable across
/// candle versions and platforms).
pub fn det_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    const A: u64 = 6364136223846793005;
    const C: u64 = 1442695040888963407;
    let mut state = seed.wrapping_mul(A).wrapping_add(C);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(A).wrapping_add(C);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Deterministic f32 tensor on CPU.
pub fn det_tensor(dims: &[usize], seed: u64, scale: f32) -> candle_core::Result<Tensor> {
    let len = dims.iter().product();
    Tensor::from_vec(det_values(len, seed, scale), dims, &Device::Cpu)
}

/// Export options for running `graph`: opset 18 unless an op requires more.
pub fn options_for(graph: &OnnxGraph) -> ExportOptions {
    ExportOptions {
        opset_version: graph.required_opset_version().unwrap_or(18).max(18),
        ..ExportOptions::default()
    }
}

/// Directory for exported models when `CANDLE_ONNX_EXPORT_DUMP_DIR` is set (for `onnx.checker`).
pub fn dump_dir() -> Option<PathBuf> {
    std::env::var_os("CANDLE_ONNX_EXPORT_DUMP_DIR").map(PathBuf::from)
}

fn to_ort_input(tensor: &Tensor) -> TestResult<SessionInputValue<'static>> {
    let dims = tensor.dims().to_vec();
    let flat = tensor.flatten_all()?;
    Ok(match tensor.dtype() {
        DType::F32 => OrtTensor::from_array((dims, flat.to_vec1::<f32>()?))?.into(),
        DType::I64 => OrtTensor::from_array((dims, flat.to_vec1::<i64>()?))?.into(),
        other => return Err(format!("unsupported parity input dtype {other:?}").into()),
    })
}

fn from_ort_output(value: &DynValue) -> TestResult<Out> {
    let ValueType::Tensor { ty, .. } = value.dtype() else {
        return Err("non-tensor output".into());
    };
    Ok(match ty {
        ort::value::TensorElementType::Float32 => {
            let (shape, data) = value.try_extract_tensor::<f32>()?;
            Out::F32(shape.iter().map(|&d| d as usize).collect(), data.to_vec())
        }
        ort::value::TensorElementType::Int64 => {
            let (shape, data) = value.try_extract_tensor::<i64>()?;
            Out::I64(shape.iter().map(|&d| d as usize).collect(), data.to_vec())
        }
        other => return Err(format!("unsupported parity output type {other:?}").into()),
    })
}

fn run_session(mut session: Session, inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let ort_inputs = inputs
        .iter()
        .map(|(name, t)| Ok((Cow::Owned((*name).to_string()), to_ort_input(t)?)))
        .collect::<TestResult<Vec<(Cow<'_, str>, SessionInputValue<'_>)>>>()?;
    let outputs = session.run(ort_inputs)?;
    outputs.values().map(|v| from_ort_output(&v)).collect()
}

/// Serialises `graph` with embedded weights, optionally dumps it for `onnx.checker`, and runs it
/// with ONNX Runtime. Returns every graph output in declaration order.
pub fn run_ort(graph: &OnnxGraph, inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let options = options_for(graph);
    let bytes = graph.to_embedded_bytes(&options);
    if let Some(dir) = dump_dir() {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("{}.onnx", graph.name())), &bytes)?;
    }
    let session = Session::builder(ort_env())?.commit_from_memory(&bytes)?;
    run_session(session, inputs)
}

/// Runs a model that was already saved to disk (e.g. with external weights).
pub fn run_ort_file(path: &Path, inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let session = Session::builder(ort_env())?.commit_from_file(path)?;
    run_session(session, inputs)
}

/// Asserts that a runtime output matches a candle tensor (f32 within `tol`, i64 exactly).
pub fn assert_matches(case: &str, expected: &Tensor, actual: &Out, tol: Tol) -> TestResult {
    assert_eq!(
        expected.dims(),
        actual.dims(),
        "{case}: output shape mismatch (candle vs ort)"
    );
    match actual {
        Out::F32(_, got) => {
            let want = expected
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut worst = 0f32;
            for (i, (e, a)) in want.iter().zip(got).enumerate() {
                let err = (e - a).abs();
                assert!(
                    err <= tol.atol + tol.rtol * e.abs() && !a.is_nan(),
                    "{case}: element {i} differs: candle={e} ort={a} |diff|={err} ({tol:?})"
                );
                worst = worst.max(err);
            }
            eprintln!(
                "{case}: {} f32 elements, max |diff| = {worst:e}",
                want.len()
            );
        }
        Out::I64(_, got) => {
            let want = expected
                .to_dtype(DType::I64)?
                .flatten_all()?
                .to_vec1::<i64>()?;
            assert_eq!(&want, got, "{case}: i64 output mismatch");
            eprintln!("{case}: {} i64 elements, exact", want.len());
        }
    }
    Ok(())
}

/// Convenience: run a single-output graph and compare it against `expected`.
pub fn check(
    case: &str,
    graph: &OnnxGraph,
    inputs: &[(&str, &Tensor)],
    expected: &Tensor,
    tol: Tol,
) -> TestResult {
    let outputs = run_ort(graph, inputs)?;
    assert_eq!(outputs.len(), 1, "{case}: expected a single output");
    assert_matches(case, expected, &outputs[0], tol)
}
