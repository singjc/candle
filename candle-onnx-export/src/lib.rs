//! Explicit ONNX export helpers for Candle models.
//!
//! This crate intentionally does not trace arbitrary Rust `forward` methods. Instead, model
//! authors implement [`ToOnnx`] or use [`OnnxGraph`] directly to describe the same computation
//! graph that their Candle model executes. This is a smaller, reviewable path toward ONNX export
//! than trying to recover a symbolic graph from general Rust control flow.
//!
//! The crate supports both common ONNX weight storage modes:
//!
//! - embedded initializers, where tensor bytes live inside the `.onnx` protobuf;
//! - external initializers, where tensor bytes are written to a sidecar file such as
//!   `model.onnx.data`.
//!
//! # Example
//!
//! ```
//! use candle_onnx_export::{
//!     ops, Dim, ExportOptions, OnnxGraph, Shape, TensorData, TensorElementType, WeightFormat,
//! };
//!
//! # fn main() -> candle_onnx_export::Result<()> {
//! let mut graph = OnnxGraph::new("tiny");
//! let input = graph.add_input(
//!     "input",
//!     TensorElementType::Float32,
//!     Shape::from_dims([Dim::from("batch"), Dim::from(3usize)]),
//! );
//!
//! graph.add_initializer(TensorData::from_f32("linear.weight", &[2, 3], &[1., 0., 0., 0., 1., 0.])?);
//! graph.add_initializer(TensorData::from_f32("linear.bias", &[2], &[0.5, -0.5])?);
//!
//! let output = ops::linear(
//!     &mut graph,
//!     input,
//!     "linear.weight",
//!     Some("linear.bias"),
//!     "output",
//! )?;
//! graph.add_output(output);
//!
//! # let path = std::env::temp_dir().join("candle_onnx_export_doctest_tiny.onnx");
//! graph.save(
//!     &path,
//!     ExportOptions {
//!         weight_format: WeightFormat::Embedded,
//!         ..ExportOptions::default()
//!     },
//! )?;
//! # Ok(())
//! # }
//! ```
//!
//! Full model exporters usually live beside the model definition. They can use [`ExportContext`]
//! to build scoped names and [`ops`] to add common ONNX nodes while preserving enough type/shape
//! metadata for readable graph outputs.
//!
//! # Cargo features
//!
//! - `candle` (default): `candle::tensor_to_initializer` for converting Candle tensors. Disable
//!   it to use the graph builder without depending on `candle-core` (e.g. from a project pinned
//!   to a different candle release).
//! - `ort-parity`, `candle-onnx-roundtrip`: test-only backends for the numerical parity suite in
//!   `tests/parity` (ONNX Runtime and candle-onnx respectively).
//!
//! # Scope
//!
//! Inference graphs built from the helpers in [`ops`] plus raw [`Node`]s. There is no tracing,
//! control flow (`If`/`Loop`/`Scan`), quantization, or training-graph support.

mod dtype;
mod error;
mod export;
mod graph;
pub mod ops;
#[doc(hidden)]
pub mod proto;
mod shape_infer;
mod tensor;
mod traits;

#[cfg(feature = "candle")]
pub mod candle;

pub use dtype::TensorElementType;
pub use error::{Error, Result};
pub use export::{ExportOptions, WeightFormat};
pub use graph::{Attribute, Dim, Initializer, Node, OnnxGraph, Shape, Value};
pub use ops::*;
pub use tensor::TensorData;
pub use traits::{ExportContext, ToOnnx};

#[doc(hidden)]
pub use proto as onnx_proto;
