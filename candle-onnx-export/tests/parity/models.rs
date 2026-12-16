//! Multi-layer graphs: MLP, a pre-LN transformer block, and external-weight round trips.

use candle_core::{Module, Tensor};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, ops::AttentionOptions, Dim, OnnxGraph, Shape,
    TensorElementType,
};
#[cfg(feature = "ort-parity")]
use candle_onnx_export::{ExportOptions, WeightFormat};

#[cfg(feature = "ort-parity")]
use crate::harness::{assert_matches, dump_dir, options_for, run_ort_file};
use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    nn::{sdpa_reference, AttnCfg},
};

struct Mlp {
    l0: candle_nn::Linear,
    l1: candle_nn::Linear,
    params: Vec<(&'static str, Tensor)>,
}

fn mlp() -> candle_core::Result<Mlp> {
    let w0 = det_tensor(&[8, 4], 10, 0.5)?;
    let b0 = det_tensor(&[8], 11, 0.1)?;
    let w1 = det_tensor(&[3, 8], 12, 0.5)?;
    let b1 = det_tensor(&[3], 13, 0.1)?;
    Ok(Mlp {
        l0: candle_nn::Linear::new(w0.clone(), Some(b0.clone())),
        l1: candle_nn::Linear::new(w1.clone(), Some(b1.clone())),
        params: vec![
            ("l0.weight", w0),
            ("l0.bias", b0),
            ("l1.weight", w1),
            ("l1.bias", b1),
        ],
    })
}

fn mlp_graph(name: &str, model: &Mlp) -> candle_onnx_export::Result<OnnxGraph> {
    let mut graph = OnnxGraph::new(name);
    let input = graph.add_input(
        "features",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(4usize)]),
    );
    for (name, t) in &model.params {
        graph.add_initializer(tensor_to_initializer(*name, t)?);
    }
    let h = ops::linear(&mut graph, input, "l0.weight", Some("l0.bias"), "h")?;
    let h = ops::relu(&mut graph, h, "h_relu")?;
    let y = ops::linear(&mut graph, h, "l1.weight", Some("l1.bias"), "prediction")?;
    graph.add_output(y);
    Ok(graph)
}

/// Two-layer MLP, mirroring `examples/simple_mlp.rs`: Linear -> ReLU -> Linear.
#[test]
fn mlp_matches_candle() -> TestResult {
    let model = mlp()?;
    let x = det_tensor(&[7, 4], 14, 2.0)?;
    let expected = model.l1.forward(&model.l0.forward(&x)?.relu()?)?;
    let graph = mlp_graph("mlp", &model)?;
    check("mlp", &graph, &[("features", &x)], &expected, Tol::F32)
}

/// Same MLP saved with every initializer in a `.onnx.data` sidecar and loaded from disk.
#[cfg(feature = "ort-parity")]
#[test]
fn mlp_external_weights_round_trip() -> TestResult {
    let model = mlp()?;
    let x = det_tensor(&[3, 4], 15, 2.0)?;
    let expected = model.l1.forward(&model.l0.forward(&x)?.relu()?)?;
    let graph = mlp_graph("mlp_external", &model)?;

    let tmp = tempfile::tempdir()?;
    let dir = dump_dir().unwrap_or_else(|| tmp.path().to_path_buf());
    std::fs::create_dir_all(&dir)?;
    // Threshold 16 bytes: the 3-element bias (12 bytes) stays embedded, everything else moves out.
    let path = dir.join("mlp_external.onnx");
    graph.save(
        &path,
        ExportOptions {
            weight_format: WeightFormat::External {
                data_filename: "mlp_external.onnx.data".into(),
                size_threshold: 16,
            },
            ..options_for(&graph)
        },
    )?;
    assert!(dir.join("mlp_external.onnx.data").exists());

    let outputs = run_ort_file(&path, &[("features", &x)])?;
    assert_matches("mlp_external", &expected, &outputs[0], Tol::F32)
}

/// A pre-LN transformer encoder block with causal multi-head attention:
///
/// ```text
/// h   = x + Wo · Attention(Wq·LN1(x), Wk·LN1(x), Wv·LN1(x))
/// out = h + W2 · GELU(W1 · LN2(h))
/// ```
///
/// This is the "representative graph" for transformer exports: rank-3 linears, LayerNorm,
/// opset-24 Attention, exact GELU and residual adds, with symbolic batch/seq dims.
#[test]
fn transformer_block_matches_candle() -> TestResult {
    let (b, s, d, heads, ffn) = (2usize, 6usize, 8usize, 2usize, 16usize);
    let eps = 1e-5;
    let mut seed = 100u64;
    let mut param = |dims: &[usize], scale: f32| {
        seed += 1;
        det_tensor(dims, seed, scale)
    };
    let names_and_tensors = vec![
        ("ln1.weight", (param(&[d], 0.2)? + 1.0)?),
        ("ln1.bias", param(&[d], 0.1)?),
        ("q.weight", param(&[d, d], 0.4)?),
        ("q.bias", param(&[d], 0.1)?),
        ("k.weight", param(&[d, d], 0.4)?),
        ("k.bias", param(&[d], 0.1)?),
        ("v.weight", param(&[d, d], 0.4)?),
        ("v.bias", param(&[d], 0.1)?),
        ("o.weight", param(&[d, d], 0.4)?),
        ("o.bias", param(&[d], 0.1)?),
        ("ln2.weight", (param(&[d], 0.2)? + 1.0)?),
        ("ln2.bias", param(&[d], 0.1)?),
        ("fc1.weight", param(&[ffn, d], 0.4)?),
        ("fc1.bias", param(&[ffn], 0.1)?),
        ("fc2.weight", param(&[d, ffn], 0.4)?),
        ("fc2.bias", param(&[d], 0.1)?),
    ];
    let p = |name: &str| -> Tensor {
        names_and_tensors
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, t)| t.clone())
            .expect("param")
    };
    let lin =
        |n: &str| candle_nn::Linear::new(p(&format!("{n}.weight")), Some(p(&format!("{n}.bias"))));
    let ln = |n: &str| {
        candle_nn::LayerNorm::new(p(&format!("{n}.weight")), p(&format!("{n}.bias")), eps)
    };

    let x = det_tensor(&[b, s, d], 99, 2.0)?;

    // candle reference
    let n1 = ln("ln1").forward(&x)?;
    let attn = sdpa_reference(
        &lin("q").forward(&n1)?,
        &lin("k").forward(&n1)?,
        &lin("v").forward(&n1)?,
        AttnCfg {
            q_heads: heads,
            kv_heads: heads,
            scale: None,
            causal: true,
        },
        None,
    )?;
    let h = (&x + lin("o").forward(&attn)?)?;
    let n2 = ln("ln2").forward(&h)?;
    let expected = (&h + lin("fc2").forward(&lin("fc1").forward(&n2)?.gelu_erf()?)?)?;

    // ONNX export
    let mut graph = OnnxGraph::new("transformer_block");
    let x_in = graph.add_input(
        "x",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(d)]),
    );
    for (name, t) in &names_and_tensors {
        graph.add_initializer(tensor_to_initializer(*name, t)?);
    }
    let g = &mut graph;
    let n1 = ops::layer_normalization(
        g,
        x_in.clone(),
        "ln1.weight",
        Some("ln1.bias"),
        -1,
        eps as f32,
        "n1",
    )?;
    let q = ops::linear(g, n1.clone(), "q.weight", Some("q.bias"), "q")?;
    let k = ops::linear(g, n1.clone(), "k.weight", Some("k.bias"), "k")?;
    let v = ops::linear(g, n1, "v.weight", Some("v.bias"), "v")?;
    let attn = ops::attention(
        g,
        q,
        k,
        v,
        None,
        AttentionOptions::new(heads as i64).causal(),
        "attn",
    )?;
    assert_eq!(attn.shape, x_in.shape, "Attention output shape is inferred");
    let o = ops::linear(g, attn, "o.weight", Some("o.bias"), "o")?;
    let h = ops::add(g, x_in, o, "h")?;
    let n2 = ops::layer_normalization(
        g,
        h.clone(),
        "ln2.weight",
        Some("ln2.bias"),
        -1,
        eps as f32,
        "n2",
    )?;
    let f1 = ops::linear(g, n2, "fc1.weight", Some("fc1.bias"), "f1")?;
    let f1 = ops::gelu(g, f1, "f1_gelu")?;
    let f2 = ops::linear(g, f1, "fc2.weight", Some("fc2.bias"), "f2")?;
    let out = ops::add(g, h, f2, "out")?;
    graph.add_output(out);

    check(
        "transformer_block",
        &graph,
        &[("x", &x)],
        &expected,
        Tol::LOOSE,
    )
}
