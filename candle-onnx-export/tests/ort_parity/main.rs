//! Numerical parity tests: candle forward pass vs. ONNX Runtime on the exported graph.
//!
//! These tests need ONNX Runtime and are gated behind the `ort-parity` feature:
//!
//! ```text
//! cargo test --features ort-parity --test ort_parity
//! ```
//!
//! Each case builds a small candle computation, runs it with candle on CPU, exports the
//! equivalent graph with `candle-onnx-export`, runs that graph through ONNX Runtime, and compares
//! outputs (see `harness::Tol` for tolerances).
//!
//! Set `CANDLE_ONNX_EXPORT_DUMP_DIR=<dir>` to also write every exported model to `<dir>` so that
//! `scripts/check_models.py` can run `onnx.checker` (with full shape inference) over them.

mod harness;

mod elementwise;
mod models;
mod nn;
mod shape;

use candle_core::{DType, Tensor};
use candle_onnx_export::{Dim, OnnxGraph, Shape, TensorElementType, Value};

/// Adds a graph input with the dtype and (static) dims of `like`.
pub fn input_like(graph: &mut OnnxGraph, name: &str, like: &Tensor) -> Value {
    let elem_type = match like.dtype() {
        DType::F32 => TensorElementType::Float32,
        DType::I64 => TensorElementType::Int64,
        other => panic!("unsupported parity input dtype {other:?}"),
    };
    graph.add_input(
        name,
        elem_type,
        Shape::from_dims(
            like.dims()
                .iter()
                .map(|&d| Dim::from(d))
                .collect::<Vec<_>>(),
        ),
    )
}
