//! Shared harness for the parity tests.
//!
//! Every case computes a reference with candle on CPU, exports the equivalent ONNX graph, and
//! runs the serialized model through each enabled backend:
//!
//! - `ort-parity`: ONNX Runtime via the `ort` crate.
//! - `candle-onnx-roundtrip`: re-decode with candle-onnx's full upstream ONNX schema (and require
//!   a byte-identical re-encode), then evaluate with `candle_onnx::simple_eval`.
//!
//! With neither feature enabled the cases still build and serialize every graph.

// Comparison helpers are unused when no backend feature is enabled.
#![cfg_attr(
    not(any(feature = "ort-parity", feature = "candle-onnx-roundtrip")),
    allow(dead_code)
)]

use std::path::PathBuf;
#[cfg(feature = "ort-parity")]
use std::{borrow::Cow, path::Path, sync::OnceLock};

use candle_core::{DType, Device, Tensor};
use candle_onnx_export::{ExportOptions, OnnxGraph};
#[cfg(feature = "ort-parity")]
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

#[cfg(feature = "ort-parity")]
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

#[cfg(feature = "ort-parity")]
fn to_ort_input(tensor: &Tensor) -> TestResult<SessionInputValue<'static>> {
    let dims = tensor.dims().to_vec();
    let flat = tensor.flatten_all()?;
    Ok(match tensor.dtype() {
        DType::F32 => OrtTensor::from_array((dims, flat.to_vec1::<f32>()?))?.into(),
        DType::I64 => OrtTensor::from_array((dims, flat.to_vec1::<i64>()?))?.into(),
        other => return Err(format!("unsupported parity input dtype {other:?}").into()),
    })
}

#[cfg(feature = "ort-parity")]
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

#[cfg(feature = "ort-parity")]
fn run_session(mut session: Session, inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let ort_inputs = inputs
        .iter()
        .map(|(name, t)| Ok((Cow::Owned((*name).to_string()), to_ort_input(t)?)))
        .collect::<TestResult<Vec<(Cow<'_, str>, SessionInputValue<'_>)>>>()?;
    let outputs = session.run(ort_inputs)?;
    outputs.values().map(|v| from_ort_output(&v)).collect()
}

/// Serialises `graph` with embedded weights and optionally dumps it for `onnx.checker`.
pub fn export_bytes(graph: &OnnxGraph) -> TestResult<Vec<u8>> {
    let bytes = graph.to_embedded_bytes(&options_for(graph));
    if let Some(dir) = dump_dir() {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("{}.onnx", graph.name())), &bytes)?;
    }
    Ok(bytes)
}

/// Runs serialized model bytes with ONNX Runtime. Returns graph outputs in declaration order.
#[cfg(feature = "ort-parity")]
pub fn run_ort(bytes: &[u8], inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let session = Session::builder(ort_env())?.commit_from_memory(bytes)?;
    run_session(session, inputs)
}

/// Re-decodes model bytes with candle-onnx's full ONNX schema and evaluates them with
/// `candle_onnx::simple_eval`. Returns `None` if candle-onnx does not implement an op.
#[cfg(feature = "candle-onnx-roundtrip")]
pub fn run_candle_onnx(
    graph: &OnnxGraph,
    bytes: &[u8],
    inputs: &[(&str, &Tensor)],
) -> TestResult<Option<Vec<Out>>> {
    use prost::Message;

    let model = candle_onnx::onnx::ModelProto::decode(bytes)?;
    // Wire compatibility of the hand-written proto subset with the full upstream schema: nothing
    // may be dropped or re-interpreted when the full schema decodes and re-encodes the model.
    assert!(
        model.encode_to_vec() == bytes,
        "{}: full ONNX schema re-encode differs from candle-onnx-export output",
        graph.name()
    );

    let feeds = inputs
        .iter()
        .map(|(name, t)| ((*name).to_string(), (*t).clone()))
        .collect();
    let mut outputs = match candle_onnx::simple_eval(&model, feeds) {
        Ok(outputs) => outputs,
        Err(err) if err.to_string().contains("unsupported op_type") => {
            let msg = err.to_string();
            let op = msg.split_whitespace().nth(2).unwrap_or("?");
            eprintln!("{}: candle-onnx skipped (no {op} support)", graph.name());
            return Ok(None);
        }
        Err(err) => return Err(format!("{}: candle-onnx failed: {err}", graph.name()).into()),
    };
    graph
        .outputs()
        .iter()
        .map(|value| {
            let t = outputs
                .remove(&value.name)
                .ok_or_else(|| format!("candle-onnx did not produce output {}", value.name))?;
            let dims = t.dims().to_vec();
            let flat = t.flatten_all()?;
            Ok(match t.dtype() {
                DType::I64 => Out::I64(dims, flat.to_vec1::<i64>()?),
                _ => Out::F32(dims, flat.to_dtype(DType::F32)?.to_vec1::<f32>()?),
            })
        })
        .collect::<TestResult<Vec<_>>>()
        .map(Some)
}

/// Runs a model that was already saved to disk (e.g. with external weights).
#[cfg(feature = "ort-parity")]
pub fn run_ort_file(path: &Path, inputs: &[(&str, &Tensor)]) -> TestResult<Vec<Out>> {
    let session = Session::builder(ort_env())?.commit_from_file(path)?;
    run_session(session, inputs)
}

/// Compares a backend output with a candle tensor (f32 within `tol`, i64 exactly).
/// Returns `Ok(Ok(summary))` on a match and `Ok(Err(description))` on a mismatch.
pub fn compare(
    expected: &Tensor,
    actual: &Out,
    tol: Tol,
) -> TestResult<std::result::Result<String, String>> {
    if expected.dims() != actual.dims() {
        return Ok(Err(format!(
            "shape mismatch: candle {:?} vs backend {:?}",
            expected.dims(),
            actual.dims()
        )));
    }
    Ok(match actual {
        Out::F32(_, got) => {
            let want = expected
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut worst = 0f32;
            for (i, (e, a)) in want.iter().zip(got).enumerate() {
                let err = (e - a).abs();
                if err.is_nan() || err > tol.atol + tol.rtol * e.abs() {
                    return Ok(Err(format!(
                        "element {i} differs: candle={e} backend={a} |diff|={err} ({tol:?})"
                    )));
                }
                worst = worst.max(err);
            }
            Ok(format!(
                "{} f32 elements, max |diff| = {worst:e}",
                want.len()
            ))
        }
        Out::I64(_, got) => {
            let want = expected
                .to_dtype(DType::I64)?
                .flatten_all()?
                .to_vec1::<i64>()?;
            if &want == got {
                Ok(format!("{} i64 elements, exact", want.len()))
            } else {
                Err(format!("i64 mismatch: candle {want:?} vs backend {got:?}"))
            }
        }
    })
}

/// Panics with `case` context unless `actual` matches `expected`.
#[cfg_attr(not(feature = "ort-parity"), allow(dead_code))]
pub fn assert_matches(case: &str, expected: &Tensor, actual: &Out, tol: Tol) -> TestResult {
    match compare(expected, actual, tol)? {
        Ok(summary) => eprintln!("{case}: {summary}"),
        Err(mismatch) => panic!("{case}: {mismatch}"),
    }
    Ok(())
}

/// Exports a single-output graph and compares every enabled backend against `expected`.
pub fn check(
    case: &str,
    graph: &OnnxGraph,
    inputs: &[(&str, &Tensor)],
    expected: &Tensor,
    tol: Tol,
) -> TestResult {
    check_outputs(case, graph, inputs, &[expected], tol)
}

/// Exports a graph and compares every output on every enabled backend.
pub fn check_outputs(
    case: &str,
    graph: &OnnxGraph,
    inputs: &[(&str, &Tensor)],
    expected: &[&Tensor],
    tol: Tol,
) -> TestResult {
    assert_eq!(
        graph.outputs().len(),
        expected.len(),
        "{case}: output count"
    );
    let bytes = export_bytes(graph)?;
    let _ = (&bytes, inputs, tol);

    #[cfg(feature = "ort-parity")]
    {
        let outputs = run_ort(&bytes, inputs)?;
        assert_eq!(outputs.len(), expected.len(), "{case}/ort: output count");
        for (i, (want, got)) in expected.iter().zip(&outputs).enumerate() {
            assert_matches(&format!("{case}/ort[{i}]"), want, got, tol)?;
        }
    }

    #[cfg(feature = "candle-onnx-roundtrip")]
    check_candle_onnx(case, graph, &bytes, inputs, expected, tol)?;

    Ok(())
}

/// Exported graphs that are valid (they pass ONNX Runtime parity and `onnx.checker`) but that
/// `candle_onnx::simple_eval` evaluates incorrectly. These are import-side bugs in candle-onnx,
/// tracked here so the round trip stays green; a listed case that starts passing fails the test
/// so the entry gets removed.
#[cfg(feature = "candle-onnx-roundtrip")]
const CANDLE_ONNX_KNOWN_ISSUES: &[(&str, &str)] = &[
    (
        "reshape_zero_minus_one",
        "Reshape: `0` entries are not counted when inferring `-1`, so [0, -1] on [2, 3, 4] gives [2, 24]",
    ),
    (
        "reduce_mean_last",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "reduce_mean_axis0_keep",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "rms_norm",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "half_initializer_bf16",
        "BFLOAT16 initializers are rejected (`unsupported 'value' data-type Bfloat16`)",
    ),
    (
        "lstm_bidirectional",
        "LSTM only supports direction == \"forward\"",
    ),
    (
        "group_norm_4d",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "group_norm_3d",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "group_norm_instance",
        "ReduceMean reads axes only from the pre-opset-18 attribute and ignores the axes input",
    ),
    (
        "slice_steps_without_axes",
        "Slice treats the empty-name placeholder for omitted `axes` as a real input",
    ),
    (
        "lstm_forward",
        "LSTM Y is built by reshaping a [batch, seq, hidden] stack to [seq, 1, batch, hidden] (missing transpose) so batch > 1 is scrambled",
    ),
];

#[cfg(feature = "candle-onnx-roundtrip")]
fn check_candle_onnx(
    case: &str,
    graph: &OnnxGraph,
    bytes: &[u8],
    inputs: &[(&str, &Tensor)],
    expected: &[&Tensor],
    tol: Tol,
) -> TestResult {
    let known = CANDLE_ONNX_KNOWN_ISSUES
        .iter()
        .find(|(name, _)| *name == graph.name())
        .map(|(_, reason)| *reason);
    let result: std::result::Result<Vec<String>, String> =
        match run_candle_onnx(graph, bytes, inputs) {
            Ok(None) => return Ok(()), // op not implemented by candle-onnx
            Ok(Some(outputs)) => expected
                .iter()
                .zip(&outputs)
                .map(|(want, got)| compare(want, got, tol).map_err(|e| e.to_string())?)
                .collect(),
            Err(err) => Err(err.to_string()),
        };
    match (result, known) {
        (Ok(summaries), None) => {
            for (i, summary) in summaries.iter().enumerate() {
                eprintln!("{case}/candle-onnx[{i}]: {summary}");
            }
        }
        (Err(msg), Some(reason)) => {
            eprintln!("{case}/candle-onnx: known candle-onnx issue ({reason}): {msg}")
        }
        (Err(msg), None) => panic!("{case}/candle-onnx: {msg}"),
        (Ok(_), Some(reason)) => panic!(
            "{case}: listed in CANDLE_ONNX_KNOWN_ISSUES ({reason}) but candle-onnx now matches; \
             remove the entry"
        ),
    }
    Ok(())
}
