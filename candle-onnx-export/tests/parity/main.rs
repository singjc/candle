//! Numerical parity tests: candle forward pass vs. runtimes executing the exported graph.
//!
//! Backends are opt-in features (see `harness.rs`):
//!
//! ```text
//! cargo test --features ort-parity --test parity                        # ONNX Runtime
//! cargo test --features candle-onnx-roundtrip --test parity             # candle-onnx (needs protoc)
//! cargo test --features ort-parity,candle-onnx-roundtrip --test parity  # both
//! ```
//!
//! Each case builds a small candle computation, runs it with candle on CPU, exports the
//! equivalent graph with `candle-onnx-export`, runs it through every enabled backend, and
//! compares outputs (see `harness::Tol` for tolerances).
//!
//! Set `CANDLE_ONNX_EXPORT_DUMP_DIR=<dir>` to also write every exported model to `<dir>` so that
//! `scripts/check_models.py` can run `onnx.checker` (with full shape inference) over them.

mod harness;

/// The BERT exporter from `examples/bert`, shared so the example is tested end to end.
#[path = "../../examples/bert/export.rs"]
mod bert_export;

mod bert;
mod cnn;
mod elementwise;
mod masks;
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
