//! Comparison, masking and position ops used by transformer blocks: comparisons, `Where`,
//! `Expand`, `Trilu`, `Range` and rotary embeddings.

use candle_core::{DType, Device, Tensor};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, Dim, OnnxGraph, TensorData, TensorElementType, Value,
};

use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    input_like,
};

fn fixed(dims: &[i64]) -> Vec<Dim> {
    dims.iter().copied().map(Dim::Fixed).collect()
}

type CompareOp = fn(&mut OnnxGraph, Value, Value, &str) -> candle_onnx_export::Result<Value>;

/// Each ONNX comparison (cast BOOL -> INT64) vs the candle `u8` result.
#[test]
fn comparisons() -> TestResult {
    // Rounded values so that ties (the interesting case for `le`/`ge`/`eq`) actually occur.
    let x = det_tensor(&[3, 4], 70, 3.0)?.round()?;
    let y = det_tensor(&[4], 71, 3.0)?.round()?;
    let cases: [(&str, CompareOp, Tensor); 5] = [
        (
            "cmp_equal",
            |g, a, b, n| ops::equal(g, a, b, n),
            x.broadcast_eq(&y)?,
        ),
        (
            "cmp_less",
            |g, a, b, n| ops::less(g, a, b, n),
            x.broadcast_lt(&y)?,
        ),
        (
            "cmp_less_or_equal",
            |g, a, b, n| ops::less_or_equal(g, a, b, n),
            x.broadcast_le(&y)?,
        ),
        (
            "cmp_greater",
            |g, a, b, n| ops::greater(g, a, b, n),
            x.broadcast_gt(&y)?,
        ),
        (
            "cmp_greater_or_equal",
            |g, a, b, n| ops::greater_or_equal(g, a, b, n),
            x.broadcast_ge(&y)?,
        ),
    ];
    for (case, op, expected) in cases {
        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        let y_in = input_like(&mut graph, "y", &y);
        let mask = op(&mut graph, x_in, y_in, "mask")?;
        assert_eq!(mask.elem_type, TensorElementType::Bool);
        let out = ops::cast(&mut graph, mask, TensorElementType::Int64, "out")?;
        graph.add_output(out);
        check(case, &graph, &[("x", &x), ("y", &y)], &expected, Tol::EXACT)?;
    }

    // `ne` = Not(Equal).
    let mut graph = OnnxGraph::new("cmp_not_equal");
    let x_in = input_like(&mut graph, "x", &x);
    let y_in = input_like(&mut graph, "y", &y);
    let eq = ops::equal(&mut graph, x_in, y_in, "eq")?;
    let ne = ops::not(&mut graph, eq, "ne")?;
    let out = ops::cast(&mut graph, ne, TensorElementType::Int64, "out")?;
    graph.add_output(out);
    check(
        "cmp_not_equal",
        &graph,
        &[("x", &x), ("y", &y)],
        &x.broadcast_ne(&y)?,
        Tol::EXACT,
    )
}

#[test]
fn expand_and_range() -> TestResult {
    let x = det_tensor(&[3, 1], 72, 2.0)?;
    let mut graph = OnnxGraph::new("expand_to");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::expand_to(&mut graph, x_in, &[2, 3, 4], "y")?;
    assert_eq!(y.shape.dims, fixed(&[2, 3, 4]));
    graph.add_output(y);
    check(
        "expand_to",
        &graph,
        &[("x", &x)],
        &x.broadcast_as((2, 3, 4))?.contiguous()?,
        Tol::EXACT,
    )?;

    for (case, start, limit, delta) in [("range_up", 0, 10, 3), ("range_down", 5, -4, -2)] {
        let mut graph = OnnxGraph::new(case);
        let r = ops::range_i64(&mut graph, start, limit, delta, "r")?;
        let expected = Tensor::arange_step(start, limit, delta, &Device::Cpu)?;
        assert_eq!(r.shape.dims, fixed(&[expected.dim(0)? as i64]));
        graph.add_output(r);
        check(case, &graph, &[], &expected, Tol::EXACT)?;
    }
    Ok(())
}

/// A causal attention mask built the way candle-transformers models do it:
/// `scores.masked_fill(tril == 0, -inf)` with the triangle from `Trilu` over a ones matrix.
#[test]
fn causal_mask_where() -> TestResult {
    let (b, h, t) = (2, 3, 5);
    let scores = det_tensor(&[b, h, t, t], 73, 2.0)?;
    let neg = -1e9f32;

    // Candle reference.
    let tril = Tensor::tril2(t, DType::F32, &Device::Cpu)?;
    let mask = tril.eq(0f32)?.broadcast_as(scores.shape())?;
    let fill = Tensor::new(neg, &Device::Cpu)?.broadcast_as(scores.shape())?;
    let expected = mask.where_cond(&fill, &scores)?;

    let mut graph = OnnxGraph::new("causal_mask_where");
    let s_in = input_like(&mut graph, "scores", &scores);
    graph.add_initializer(TensorData::scalar_f32("zero", 0.0)?);
    graph.add_initializer(TensorData::scalar_f32("neg_inf", neg)?);
    // A rank-0 initializer (not a `Constant` node) so `Expand` can infer the output shape.
    let one = graph.add_initializer_value(TensorData::scalar_f32("one", 1.0)?);
    let ones = ops::expand_to(&mut graph, one, &[t as i64, t as i64], "ones")?;
    let tri = ops::trilu(&mut graph, ones, 0, false, "tril")?;
    let masked = ops::equal(&mut graph, tri, "zero", "masked")?;
    let y = ops::where_cond(&mut graph, masked, "neg_inf", s_in, "y")?;
    assert_eq!(y.shape.dims.len(), 4);
    graph.add_output(y);
    check(
        "causal_mask_where",
        &graph,
        &[("scores", &scores)],
        &expected,
        Tol::EXACT,
    )?;

    // Upper triangle with an offset, directly against `triu2` shifted by one.
    let x = det_tensor(&[4, 4], 74, 1.0)?;
    let mut graph = OnnxGraph::new("trilu_upper_k1");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::trilu(&mut graph, x_in, 1, true, "y")?;
    graph.add_output(y);
    let strict_upper =
        (Tensor::triu2(4, DType::F32, &Device::Cpu)? - Tensor::eye(4, DType::F32, &Device::Cpu)?)?;
    check(
        "trilu_upper_k1",
        &graph,
        &[("x", &x)],
        &(&x * strict_upper)?,
        Tol::EXACT,
    )
}

/// Both RoPE layouts vs the fused `candle_nn::rotary_emb` kernels.
#[test]
fn rotary_embeddings() -> TestResult {
    let (b, h, t, d) = (2, 3, 5, 8);
    let x = det_tensor(&[b, h, t, d], 75, 2.0)?;
    let cos = det_tensor(&[t, d / 2], 76, 1.0)?;
    let sin = det_tensor(&[t, d / 2], 77, 1.0)?;

    for (case, interleaved) in [("rope", false), ("rope_interleaved", true)] {
        let expected = if interleaved {
            candle_nn::rotary_emb::rope_i(&x, &cos, &sin)?
        } else {
            candle_nn::rotary_emb::rope(&x, &cos, &sin)?
        };
        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("cos", &cos)?);
        graph.add_initializer(tensor_to_initializer("sin", &sin)?);
        let y = if interleaved {
            ops::rope_interleaved(&mut graph, x_in, "cos", "sin", "y")?
        } else {
            ops::rope(&mut graph, x_in, "cos", "sin", "y")?
        };
        assert_eq!(
            y.shape.dims,
            fixed(&[b as i64, h as i64, t as i64, d as i64])
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}
