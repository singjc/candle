//! Elementwise math, broadcasting and activations.

use candle_core::{Device, Tensor};
use candle_onnx_export::{candle::tensor_to_initializer, ops, OnnxGraph, TensorData, Value};

use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    input_like,
};

type BinaryOp = fn(&mut OnnxGraph, Value, &str, &str) -> candle_onnx_export::Result<Value>;

/// Add/Sub/Mul/Div/Pow against a row-vector initializer and a scalar initializer, exercising
/// ONNX multidirectional broadcasting the same way candle's `broadcast_*` ops do.
#[test]
fn binary_ops_broadcast() -> TestResult {
    let x = det_tensor(&[2, 3, 4], 20, 2.0)?;
    // Keep the divisor away from zero and the Pow base positive.
    let row = (det_tensor(&[4], 21, 0.5)?.abs()? + 0.5)?;
    let x_pos = (x.abs()? + 0.1)?;

    let cases: [(&str, BinaryOp, Tensor, &Tensor); 5] = [
        (
            "add",
            |g, a, b, n| ops::add(g, a, b, n),
            x.broadcast_add(&row)?,
            &x,
        ),
        (
            "sub",
            |g, a, b, n| ops::sub(g, a, b, n),
            x.broadcast_sub(&row)?,
            &x,
        ),
        (
            "mul",
            |g, a, b, n| ops::mul(g, a, b, n),
            x.broadcast_mul(&row)?,
            &x,
        ),
        (
            "div",
            |g, a, b, n| ops::div(g, a, b, n),
            x.broadcast_div(&row)?,
            &x,
        ),
        (
            "pow",
            |g, a, b, n| ops::pow(g, a, b, n),
            x_pos.broadcast_pow(&row)?,
            &x_pos,
        ),
    ];

    for (name, op, expected, input) in cases {
        let case = format!("binary_{name}_row");
        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", input);
        graph.add_initializer(tensor_to_initializer("row", &row)?);
        let y = op(&mut graph, x_in, "row", "y")?;
        graph.add_output(y);
        check(&case, &graph, &[("x", input)], &expected, Tol::F32)?;
    }

    // Scalar broadcast and two dynamic inputs of different rank.
    let mut graph = OnnxGraph::new("binary_scalar_and_dynamic");
    let x_in = input_like(&mut graph, "x", &x);
    let r_in = input_like(&mut graph, "r", &row);
    graph.add_initializer(TensorData::scalar_f32("three", 3.0)?);
    let scaled = ops::mul(&mut graph, x_in, "three", "scaled")?;
    let y = ops::sub(&mut graph, scaled, r_in, "y")?;
    graph.add_output(y);
    let expected = (x.clone() * 3.0)?.broadcast_sub(&row)?;
    check(
        "binary_scalar_and_dynamic",
        &graph,
        &[("x", &x), ("r", &row)],
        &expected,
        Tol::F32,
    )
}

type UnaryOp = fn(&mut OnnxGraph, Value, &str) -> candle_onnx_export::Result<Value>;

#[test]
fn unary_ops() -> TestResult {
    let x = det_tensor(&[3, 5], 30, 3.0)?;
    let x_pos = (x.abs()? + 0.05)?;

    let cases: [(&str, UnaryOp, &Tensor, Tensor); 12] = [
        ("relu", ops::relu, &x, x.relu()?),
        ("sigmoid", ops::sigmoid, &x, candle_nn::ops::sigmoid(&x)?),
        ("tanh", ops::tanh, &x, x.tanh()?),
        ("exp", ops::exp, &x, x.exp()?),
        ("neg", ops::neg, &x, x.neg()?),
        ("erf", ops::erf, &x, x.erf()?),
        ("gelu", ops::gelu, &x, x.gelu_erf()?),
        ("gelu_erf", ops::gelu_erf, &x, x.gelu_erf()?),
        ("gelu_tanh", ops::gelu_tanh, &x, x.gelu()?),
        ("silu", ops::silu, &x, x.silu()?),
        ("sqrt", ops::sqrt, &x_pos, x_pos.sqrt()?),
        ("log", ops::log, &x_pos, x_pos.log()?),
    ];

    for (name, op, input, expected) in cases {
        let case = format!("unary_{name}");
        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", input);
        let y = op(&mut graph, x_in, "y")?;
        graph.add_output(y);
        check(&case, &graph, &[("x", input)], &expected, Tol::F32)?;
    }
    Ok(())
}

/// PReLU with a per-channel slope, matching `candle_nn::PReLU` on `[batch, channels]`.
#[test]
fn prelu_per_channel() -> TestResult {
    let x = det_tensor(&[4, 3], 40, 2.0)?;
    let slope = Tensor::new(&[0.1f32, 0.25, -0.5], &Device::Cpu)?;
    let prelu = candle_nn::PReLU::new(slope.clone(), false);
    let expected = candle_core::Module::forward(&prelu, &x)?;

    let mut graph = OnnxGraph::new("prelu_per_channel");
    let x_in = input_like(&mut graph, "x", &x);
    graph.add_initializer(tensor_to_initializer("slope", &slope)?);
    let y = ops::prelu(&mut graph, x_in, "slope", "y")?;
    graph.add_output(y);
    check(
        "prelu_per_channel",
        &graph,
        &[("x", &x)],
        &expected,
        Tol::F32,
    )
}

/// Half-precision initializers: `tensor_to_initializer` writes f16/bf16 raw bytes, which the
/// graph upcasts with `Cast` before use.
#[test]
fn half_precision_initializers() -> TestResult {
    let x = det_tensor(&[3, 4], 41, 2.0)?;
    let w32 = det_tensor(&[4], 42, 1.5)?;
    for (dtype, name) in [
        (candle_core::DType::F16, "f16"),
        (candle_core::DType::BF16, "bf16"),
    ] {
        let case = format!("half_initializer_{name}");
        let w = w32.to_dtype(dtype)?;
        let expected = x.broadcast_mul(&w.to_dtype(candle_core::DType::F32)?)?;

        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", &x);
        let w_v = graph.add_initializer_value(tensor_to_initializer("w", &w)?);
        let w_f32 = ops::cast(
            &mut graph,
            w_v,
            candle_onnx_export::TensorElementType::Float32,
            "w_f32",
        )?;
        let y = ops::mul(&mut graph, x_in, w_f32, "y")?;
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::EXACT)?;
    }
    Ok(())
}
