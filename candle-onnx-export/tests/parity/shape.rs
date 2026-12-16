//! Shape and data-movement ops. These must be bit-exact.

use candle_core::{DType, Device, Tensor};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, Dim, OnnxGraph, Shape, TensorElementType,
};

use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    input_like,
};

fn x234() -> candle_core::Result<Tensor> {
    det_tensor(&[2, 3, 4], 50, 4.0)
}

#[test]
fn reshape_flatten_transpose() -> TestResult {
    let x = x234()?;

    let mut graph = OnnxGraph::new("reshape_zero_minus_one");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::reshape_to(&mut graph, x_in, &[0, -1], "y")?;
    graph.add_output(y);
    check(
        "reshape_zero_minus_one",
        &graph,
        &[("x", &x)],
        &x.reshape((2, 12))?,
        Tol::EXACT,
    )?;

    let mut graph = OnnxGraph::new("flatten_axis2");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::flatten(&mut graph, x_in, 2, "y")?;
    graph.add_output(y);
    check(
        "flatten_axis2",
        &graph,
        &[("x", &x)],
        &x.reshape((6, 4))?,
        Tol::EXACT,
    )?;

    let mut graph = OnnxGraph::new("transpose_201");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::transpose(&mut graph, x_in, &[2, 0, 1], "y")?;
    graph.add_output(y);
    check(
        "transpose_201",
        &graph,
        &[("x", &x)],
        &x.permute((2, 0, 1))?.contiguous()?,
        Tol::EXACT,
    )
}

#[test]
fn slice_variants() -> TestResult {
    let x = x234()?;

    // Negative end on the last axis: x[..., 1:-1]
    let mut graph = OnnxGraph::new("slice_negative_end");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::slice_i64(&mut graph, x_in, &[1], &[-1], Some(&[2]), None, "y")?;
    graph.add_output(y);
    check(
        "slice_negative_end",
        &graph,
        &[("x", &x)],
        &x.narrow(2, 1, 2)?,
        Tol::EXACT,
    )?;

    // Step 2 on axis 1 (no explicit axes: steps must still line up with starts/ends).
    let mut graph = OnnxGraph::new("slice_step2");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::slice_i64(
        &mut graph,
        x_in,
        &[0, 0],
        &[i64::MAX, i64::MAX],
        Some(&[0, 1]),
        Some(&[1, 2]),
        "y",
    )?;
    graph.add_output(y);
    let idx = Tensor::new(&[0u32, 2], &Device::Cpu)?;
    check(
        "slice_step2",
        &graph,
        &[("x", &x)],
        &x.index_select(&idx, 1)?,
        Tol::EXACT,
    )?;

    // Steps without axes exercises the empty optional-input placeholder.
    let mut graph = OnnxGraph::new("slice_steps_without_axes");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::slice_i64(&mut graph, x_in, &[1], &[2], None, Some(&[1]), "y")?;
    graph.add_output(y);
    check(
        "slice_steps_without_axes",
        &graph,
        &[("x", &x)],
        &x.narrow(0, 1, 1)?,
        Tol::EXACT,
    )
}

#[test]
fn concat_squeeze_unsqueeze() -> TestResult {
    let x = x234()?;
    let z = det_tensor(&[2, 1, 4], 51, 1.0)?;

    let mut graph = OnnxGraph::new("concat_axis1");
    let x_in = input_like(&mut graph, "x", &x);
    let z_in = input_like(&mut graph, "z", &z);
    let y = ops::concat(&mut graph, &[x_in, z_in], 1, "y")?;
    graph.add_output(y);
    check(
        "concat_axis1",
        &graph,
        &[("x", &x), ("z", &z)],
        &Tensor::cat(&[&x, &z], 1)?,
        Tol::EXACT,
    )?;

    let mut graph = OnnxGraph::new("squeeze_axis1");
    let z_in = input_like(&mut graph, "z", &z);
    let y = ops::squeeze_axes(&mut graph, z_in, &[1], "y")?;
    graph.add_output(y);
    check(
        "squeeze_axis1",
        &graph,
        &[("z", &z)],
        &z.squeeze(1)?,
        Tol::EXACT,
    )?;

    let mut graph = OnnxGraph::new("unsqueeze_0_and_neg1");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::unsqueeze_axes(&mut graph, x_in, &[0, -1], "y")?;
    graph.add_output(y);
    check(
        "unsqueeze_0_and_neg1",
        &graph,
        &[("x", &x)],
        &x.unsqueeze(0)?.unsqueeze(4)?,
        Tol::EXACT,
    )
}

/// Embedding lookup: `Gather(table, ids)` vs `candle_nn::Embedding` with i64 ids.
#[test]
fn gather_embedding() -> TestResult {
    let table = det_tensor(&[10, 4], 52, 1.0)?;
    let ids = Tensor::new(&[[0i64, 3, 9], [9, 1, 1]], &Device::Cpu)?;
    let embedding = candle_nn::Embedding::new(table.clone(), 4);
    let expected = candle_core::Module::forward(&embedding, &ids)?;

    let mut graph = OnnxGraph::new("gather_embedding");
    let ids_in = graph.add_input(
        "ids",
        TensorElementType::Int64,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq")]),
    );
    let table_v = graph.add_initializer_value(tensor_to_initializer("embed.weight", &table)?);
    let y = ops::gather(&mut graph, table_v, ids_in, 0, "y")?;
    graph.add_output(y);
    check(
        "gather_embedding",
        &graph,
        &[("ids", &ids)],
        &expected,
        Tol::EXACT,
    )
}

#[test]
fn cast_and_shape() -> TestResult {
    let x = x234()?;

    // f32 -> i64 truncates toward zero in both ONNX and candle.
    let mut graph = OnnxGraph::new("cast_f32_i64");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::cast(&mut graph, x_in, TensorElementType::Int64, "y")?;
    graph.add_output(y);
    check(
        "cast_f32_i64",
        &graph,
        &[("x", &x)],
        &x.to_dtype(DType::I64)?,
        Tol::EXACT,
    )?;

    let mut graph = OnnxGraph::new("shape_of");
    let x_in = graph.add_input(
        "x",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("a"), Dim::from("b"), Dim::from(4usize)]),
    );
    let y = ops::shape(&mut graph, x_in, "y")?;
    graph.add_output(y);
    check(
        "shape_of",
        &graph,
        &[("x", &x)],
        &Tensor::new(&[2i64, 3, 4], &Device::Cpu)?,
        Tol::EXACT,
    )
}

/// `Constant` node feeding an elementwise op.
#[test]
fn constant_node() -> TestResult {
    let x = x234()?;
    let c = det_tensor(&[4], 53, 1.0)?;
    let mut graph = OnnxGraph::new("constant_node");
    let x_in = input_like(&mut graph, "x", &x);
    let c_v = ops::constant(&mut graph, tensor_to_initializer("c", &c)?, "c_out")?;
    let y = ops::add(&mut graph, x_in, c_v, "y")?;
    graph.add_output(y);
    check(
        "constant_node",
        &graph,
        &[("x", &x)],
        &x.broadcast_add(&c)?,
        Tol::EXACT,
    )
}
