//! Layers: Linear, Softmax, LayerNorm, reductions, Conv1d, LSTM, Attention.

use std::collections::HashMap;

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{rnn::RNN, VarBuilder};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, ops::AttentionOptions, Dim, OnnxGraph, Shape,
    TensorElementType, Value,
};

use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    input_like,
};

#[derive(Clone, Copy, Debug)]
enum Activation {
    None,
    Relu,
    Sigmoid,
    Tanh,
    GeluErf,
}

impl Activation {
    const ALL: [Activation; 5] = [
        Activation::None,
        Activation::Relu,
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::GeluErf,
    ];

    fn candle(self, xs: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Activation::None => Ok(xs.clone()),
            Activation::Relu => xs.relu(),
            Activation::Sigmoid => candle_nn::ops::sigmoid(xs),
            Activation::Tanh => xs.tanh(),
            Activation::GeluErf => xs.gelu_erf(),
        }
    }

    fn onnx(
        self,
        graph: &mut OnnxGraph,
        xs: Value,
        name: &str,
    ) -> candle_onnx_export::Result<Value> {
        match self {
            Activation::None => Ok(xs),
            Activation::Relu => ops::relu(graph, xs, name),
            Activation::Sigmoid => ops::sigmoid(graph, xs, name),
            Activation::Tanh => ops::tanh(graph, xs, name),
            Activation::GeluErf => ops::gelu_erf(graph, xs, name),
        }
    }
}

/// `act(Linear(x))` on a 2D input with a symbolic batch dim: exported as `Gemm(transB=1)`.
#[test]
fn linear_rank2_with_activations() -> TestResult {
    let (in_dim, out_dim, batch) = (6usize, 4usize, 5usize);
    let weight = det_tensor(&[out_dim, in_dim], 1, 0.5)?;
    let bias = det_tensor(&[out_dim], 2, 0.1)?;
    let linear = candle_nn::Linear::new(weight.clone(), Some(bias.clone()));
    // Scale 3.0 so activations see both saturated and linear regions.
    let x = det_tensor(&[batch, in_dim], 3, 3.0)?;

    for act in Activation::ALL {
        let case = format!("linear_{act:?}").to_lowercase();
        let expected = act.candle(&linear.forward(&x)?)?;

        let mut graph = OnnxGraph::new(case.clone());
        let input = graph.add_input(
            "x",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from(in_dim)]),
        );
        graph.add_initializer(tensor_to_initializer("fc.weight", &weight)?);
        graph.add_initializer(tensor_to_initializer("fc.bias", &bias)?);
        let hidden = ops::linear(&mut graph, input, "fc.weight", Some("fc.bias"), "fc_out")?;
        assert!(graph.nodes().iter().any(|n| n.op_type == "Gemm"));
        let out = act.onnx(&mut graph, hidden, "y")?;
        graph.add_output(out);

        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

/// Rank-3 `[batch, seq, in]` input, as in every transformer block. `Gemm` is 2D-only in ONNX,
/// so `linear` must switch to `MatMul + Add` here.
#[test]
fn linear_rank3_and_no_bias() -> TestResult {
    let weight = det_tensor(&[5, 8], 4, 0.5)?;
    let bias = det_tensor(&[5], 5, 0.1)?;
    let x = det_tensor(&[2, 3, 8], 6, 2.0)?;

    for with_bias in [true, false] {
        let case = format!("linear_rank3_bias_{with_bias}");
        let linear = candle_nn::Linear::new(weight.clone(), with_bias.then(|| bias.clone()));
        let expected = linear.forward(&x)?;

        let mut graph = OnnxGraph::new(case.clone());
        let input = graph.add_input(
            "x",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
        );
        graph.add_initializer(tensor_to_initializer("fc.weight", &weight)?);
        if with_bias {
            graph.add_initializer(tensor_to_initializer("fc.bias", &bias)?);
        }
        let y = ops::linear(
            &mut graph,
            input,
            "fc.weight",
            with_bias.then_some("fc.bias"),
            "y",
        )?;
        assert_eq!(
            y.shape.dims().unwrap(),
            vec![Dim::from("batch"), Dim::from("seq"), Dim::from(5usize)]
        );
        assert!(!graph.nodes().iter().any(|n| n.op_type == "Gemm"));
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }

    // `linear_matmul` on a 2D input must agree with the Gemm form.
    let x2 = det_tensor(&[4, 8], 7, 2.0)?;
    let expected = candle_nn::Linear::new(weight.clone(), Some(bias.clone())).forward(&x2)?;
    let mut graph = OnnxGraph::new("linear_matmul_rank2");
    let input = input_like(&mut graph, "x", &x2);
    graph.add_initializer(tensor_to_initializer("fc.weight", &weight)?);
    graph.add_initializer(tensor_to_initializer("fc.bias", &bias)?);
    let y = ops::linear_matmul(&mut graph, input, "fc.weight", Some("fc.bias"), "y")?;
    graph.add_output(y);
    check(
        "linear_matmul_rank2",
        &graph,
        &[("x", &x2)],
        &expected,
        Tol::F32,
    )
}

#[test]
fn matmul_batched() -> TestResult {
    let a = det_tensor(&[2, 3, 4], 8, 1.0)?;
    let b = det_tensor(&[2, 4, 5], 9, 1.0)?;
    let mut graph = OnnxGraph::new("matmul_batched");
    let a_in = input_like(&mut graph, "a", &a);
    let b_in = input_like(&mut graph, "b", &b);
    let y = ops::matmul(&mut graph, a_in, b_in, "y")?;
    graph.add_output(y);
    check(
        "matmul_batched",
        &graph,
        &[("a", &a), ("b", &b)],
        &a.matmul(&b)?,
        Tol::F32,
    )
}

#[test]
fn softmax_axes() -> TestResult {
    // Large logits check the max-subtraction path in both implementations.
    let x = det_tensor(&[2, 3, 7], 60, 20.0)?;
    for (axis, expected) in [
        (-1i64, candle_nn::ops::softmax_last_dim(&x)?),
        (1, candle_nn::ops::softmax(&x, 1)?),
    ] {
        let case = format!("softmax_axis{axis}").replace('-', "m");
        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", &x);
        let y = ops::softmax(&mut graph, x_in, axis, "y")?;
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

#[test]
fn layer_norm_with_and_without_bias() -> TestResult {
    let x = det_tensor(&[2, 5, 8], 61, 3.0)?;
    let w = (det_tensor(&[8], 62, 0.5)? + 1.0)?;
    let b = det_tensor(&[8], 63, 0.2)?;
    let eps = 1e-5;

    for with_bias in [true, false] {
        let case = format!("layer_norm_bias_{with_bias}");
        let ln = if with_bias {
            candle_nn::LayerNorm::new(w.clone(), b.clone(), eps)
        } else {
            candle_nn::LayerNorm::new_no_bias(w.clone(), eps)
        };
        let expected = ln.forward(&x)?;

        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("ln.weight", &w)?);
        if with_bias {
            graph.add_initializer(tensor_to_initializer("ln.bias", &b)?);
        }
        let y = ops::layer_normalization(
            &mut graph,
            x_in,
            "ln.weight",
            with_bias.then_some("ln.bias"),
            -1,
            eps as f32,
            "y",
        )?;
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

/// Decomposed RMSNorm vs `candle_nn::RmsNorm` (the fused candle kernel).
#[test]
fn rms_norm_matches_candle() -> TestResult {
    let x = det_tensor(&[2, 5, 8], 65, 3.0)?;
    let w = (det_tensor(&[8], 66, 0.5)? + 1.0)?;
    let eps = 1e-6;
    let expected = candle_nn::RmsNorm::new(w.clone(), eps).forward(&x)?;

    let mut graph = OnnxGraph::new("rms_norm");
    let x_in = input_like(&mut graph, "x", &x);
    graph.add_initializer(tensor_to_initializer("norm.weight", &w)?);
    let y = ops::rms_normalization(&mut graph, x_in, "norm.weight", eps as f32, "y")?;
    assert_eq!(y.shape.dims().unwrap().len(), 3);
    graph.add_output(y);
    check("rms_norm", &graph, &[("x", &x)], &expected, Tol::F32)
}

#[test]
fn reductions() -> TestResult {
    let x = det_tensor(&[2, 3, 4], 64, 2.0)?;
    let cases: [(&str, bool, &[i64], bool, Tensor); 4] = [
        ("sum_axis1_keep", true, &[1], true, x.sum_keepdim(1)?),
        ("sum_axes02", true, &[0, 2], false, x.sum((0, 2))?),
        ("mean_last", false, &[-1], false, x.mean(D::Minus1)?),
        ("mean_axis0_keep", false, &[0], true, x.mean_keepdim(0)?),
    ];
    for (name, is_sum, axes, keepdims, expected) in cases {
        let case = format!("reduce_{name}");
        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", &x);
        let y = if is_sum {
            ops::reduce_sum_axes(&mut graph, x_in, axes, keepdims, "y")?
        } else {
            ops::reduce_mean_axes(&mut graph, x_in, axes, keepdims, "y")?
        };
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

#[test]
fn conv1d_padding_stride_dilation_groups() -> TestResult {
    let x = det_tensor(&[2, 4, 11], 70, 1.0)?;
    // (padding, stride, dilation, groups)
    for (padding, stride, dilation, groups) in [(0, 1, 1, 1), (1, 2, 1, 1), (2, 1, 2, 2)] {
        let case = format!("conv1d_p{padding}_s{stride}_d{dilation}_g{groups}");
        let weight = det_tensor(&[6, 4 / groups, 3], 71, 0.5)?;
        let bias = det_tensor(&[6], 72, 0.1)?;
        let config = candle_nn::Conv1dConfig {
            padding,
            stride,
            dilation,
            groups,
            cudnn_fwd_algo: None,
        };
        let conv = candle_nn::Conv1d::new(weight.clone(), Some(bias.clone()), config);
        let expected = conv.forward(&x)?;

        let mut graph = OnnxGraph::new(case.clone());
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("conv.weight", &weight)?);
        graph.add_initializer(tensor_to_initializer("conv.bias", &bias)?);
        let y = ops::conv1d_with_options(
            &mut graph,
            x_in,
            "conv.weight",
            Some("conv.bias"),
            ops::Conv1dOptions::from_candle(padding, stride, dilation, groups),
            "y",
        )?;
        graph.add_output(y);
        check(&case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

/// `candle_nn::LSTM` vs ONNX `LSTM`, using `lstm_params_from_ifgo` for the gate reorder.
#[test]
fn lstm_matches_candle() -> TestResult {
    let (batch, seq, input_size, hidden) = (2usize, 5usize, 3usize, 4usize);
    let w_ih = det_tensor(&[4 * hidden, input_size], 80, 0.5)?;
    let w_hh = det_tensor(&[4 * hidden, hidden], 81, 0.5)?;
    let b_ih = det_tensor(&[4 * hidden], 82, 0.2)?;
    let b_hh = det_tensor(&[4 * hidden], 83, 0.2)?;
    let x = det_tensor(&[batch, seq, input_size], 84, 1.5)?;

    let tensors = HashMap::from([
        ("weight_ih_l0".to_string(), w_ih.clone()),
        ("weight_hh_l0".to_string(), w_hh.clone()),
        ("bias_ih_l0".to_string(), b_ih.clone()),
        ("bias_hh_l0".to_string(), b_hh.clone()),
    ]);
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let lstm = candle_nn::lstm(input_size, hidden, Default::default(), vb)?;
    let expected = lstm.states_to_tensor(&lstm.seq(&x)?)?; // [batch, seq, hidden]

    let params = ops::lstm_params_from_ifgo(
        "lstm",
        input_size,
        hidden,
        &w_ih.flatten_all()?.to_vec1::<f32>()?,
        &w_hh.flatten_all()?.to_vec1::<f32>()?,
        Some(&b_ih.to_vec1::<f32>()?),
        Some(&b_hh.to_vec1::<f32>()?),
    )?;

    let mut graph = OnnxGraph::new("lstm_forward");
    let x_in = input_like(&mut graph, "x", &x);
    let (w, r, b) = (
        params.w.name.clone(),
        params.r.name.clone(),
        params.b.clone(),
    );
    graph.add_initializer(params.w);
    graph.add_initializer(params.r);
    let b_name = b.as_ref().map(|b| b.name.clone());
    if let Some(b) = b {
        graph.add_initializer(b);
    }
    // ONNX LSTM layout 0 is sequence-major: [seq, batch, input].
    let x_t = ops::transpose(&mut graph, x_in, &[1, 0, 2], "x_seq_major")?;
    let y = ops::lstm(
        &mut graph,
        x_t,
        &w,
        &r,
        b_name.as_deref(),
        None,
        None,
        None,
        hidden as i64,
        None,
        "lstm_y",
    )?; // [seq, 1, batch, hidden]
    let y = ops::squeeze_axes(&mut graph, y, &[1], "lstm_y_squeezed")?;
    let y = ops::transpose(&mut graph, y, &[1, 0, 2], "y")?;
    graph.add_output(y);
    check("lstm_forward", &graph, &[("x", &x)], &expected, Tol::LOOSE)
}

/// Attention configuration shared by the candle reference and the exported node.
#[derive(Debug, Clone, Copy)]
pub struct AttnCfg {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub scale: Option<f32>,
    pub causal: bool,
}

impl AttnCfg {
    pub fn onnx(self) -> AttentionOptions {
        let mut options =
            AttentionOptions::new(self.q_heads as i64).with_kv_num_heads(self.kv_heads as i64);
        if let Some(scale) = self.scale {
            options = options.with_scale(scale);
        }
        if self.causal {
            options = options.causal();
        }
        options
    }
}

/// Reference scaled-dot-product attention on 3D `[batch, seq, heads * head_dim]` inputs with ONNX
/// Attention semantics (GQA by repeating kv heads, optional causal mask, optional additive mask).
pub fn sdpa_reference(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cfg: AttnCfg,
    additive_mask: Option<&Tensor>,
) -> candle_core::Result<Tensor> {
    let AttnCfg {
        q_heads,
        kv_heads,
        scale,
        causal,
    } = cfg;
    let (b, sq, hq) = q.dims3()?;
    let (_, skv, hk) = k.dims3()?;
    let d = hq / q_heads;
    let dv = v.dim(2)? / kv_heads;
    let split = |t: &Tensor, s: usize, heads: usize, dim: usize| -> candle_core::Result<Tensor> {
        t.reshape((b, s, heads, dim))?.transpose(1, 2)?.contiguous()
    };
    let q4 = split(q, sq, q_heads, d)?;
    let mut k4 = split(k, skv, kv_heads, hk / kv_heads)?;
    let mut v4 = split(v, skv, kv_heads, dv)?;
    if kv_heads != q_heads {
        let groups = q_heads / kv_heads;
        let repeat = |t: &Tensor| -> candle_core::Result<Tensor> {
            let idx: Vec<u32> = (0..q_heads).map(|h| (h / groups) as u32).collect();
            t.index_select(&Tensor::new(idx.as_slice(), t.device())?, 1)
        };
        k4 = repeat(&k4)?;
        v4 = repeat(&v4)?;
    }
    let scale = scale.map_or(1.0 / (d as f64).sqrt(), f64::from);
    let mut scores = (q4.matmul(&k4.t()?)? * scale)?;
    if let Some(mask) = additive_mask {
        scores = scores.broadcast_add(mask)?;
    }
    if causal {
        let mask: Vec<f32> = (0..sq)
            .flat_map(|i| (0..skv).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(mask, (sq, skv), q.device())?;
        scores = scores.broadcast_add(&mask)?;
    }
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    probs
        .matmul(&v4)?
        .transpose(1, 2)?
        .reshape((b, sq, q_heads * dv))
}

/// Opset-24 `Attention` vs a candle SDPA reference: MHA, GQA, causal, and an additive mask.
#[test]
fn attention_opset24() -> TestResult {
    let (b, s, d) = (2usize, 5usize, 4usize);
    let mask = det_tensor(&[s, s], 90, 1.0)?;

    let cfg = |q_heads, kv_heads, scale, causal| AttnCfg {
        q_heads,
        kv_heads,
        scale,
        causal,
    };
    let cases = [
        ("mha", cfg(2, 2, None, false), false),
        ("gqa_scaled", cfg(4, 2, Some(0.3), false), false),
        ("causal", cfg(2, 2, None, true), false),
        ("additive_mask", cfg(2, 1, None, false), true),
    ];
    for (name, cfg, use_mask) in cases {
        let case = format!("attention_{name}");
        let q = det_tensor(&[b, s, cfg.q_heads * d], 91, 1.0)?;
        let k = det_tensor(&[b, s, cfg.kv_heads * d], 92, 1.0)?;
        let v = det_tensor(&[b, s, cfg.kv_heads * d], 93, 1.0)?;
        let expected = sdpa_reference(&q, &k, &v, cfg, use_mask.then_some(&mask))?;

        let mut graph = OnnxGraph::new(case.clone());
        let q_in = input_like(&mut graph, "q", &q);
        let k_in = input_like(&mut graph, "k", &k);
        let v_in = input_like(&mut graph, "v", &v);
        let mask_in = use_mask.then(|| input_like(&mut graph, "mask", &mask));
        let y = ops::attention(&mut graph, q_in, k_in, v_in, mask_in, cfg.onnx(), "y")?;
        graph.add_output(y);

        let mut inputs = vec![("q", &q), ("k", &k), ("v", &v)];
        if use_mask {
            inputs.push(("mask", &mask));
        }
        check(&case, &graph, &inputs, &expected, Tol::F32)?;
    }
    Ok(())
}

/// Random PyTorch-layout weights for one recurrent direction with `gates` gate blocks.
struct RnnDir {
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
}

impl RnnDir {
    fn new(gates: usize, input: usize, hidden: usize, seed: u64) -> candle_core::Result<Self> {
        Ok(Self {
            w_ih: det_tensor(&[gates * hidden, input], seed, 0.5)?,
            w_hh: det_tensor(&[gates * hidden, hidden], seed + 1, 0.5)?,
            b_ih: det_tensor(&[gates * hidden], seed + 2, 0.2)?,
            b_hh: det_tensor(&[gates * hidden], seed + 3, 0.2)?,
        })
    }

    fn var_builder(&self, suffix: &str) -> VarBuilder<'static> {
        let tensors = HashMap::from([
            (format!("weight_ih_l0{suffix}"), self.w_ih.clone()),
            (format!("weight_hh_l0{suffix}"), self.w_hh.clone()),
            (format!("bias_ih_l0{suffix}"), self.b_ih.clone()),
            (format!("bias_hh_l0{suffix}"), self.b_hh.clone()),
        ]);
        VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu)
    }

    fn flat(&self) -> candle_core::Result<[Vec<f32>; 4]> {
        Ok([
            self.w_ih.flatten_all()?.to_vec1()?,
            self.w_hh.flatten_all()?.to_vec1()?,
            self.b_ih.to_vec1()?,
            self.b_hh.to_vec1()?,
        ])
    }
}

fn rnn_weights(flat: &[Vec<f32>; 4]) -> ops::RnnWeights<'_> {
    ops::RnnWeights {
        weight_ih: &flat[0],
        weight_hh: &flat[1],
        bias_ih: Some(&flat[2]),
        bias_hh: Some(&flat[3]),
    }
}

fn reverse_seq(x: &Tensor) -> candle_core::Result<Tensor> {
    x.flip(&[1])
}

fn add_rnn_params(graph: &mut OnnxGraph, params: ops::RnnParams) -> (String, String, String) {
    let names = (
        params.w.name.clone(),
        params.r.name.clone(),
        params.b.as_ref().expect("bias").name.clone(),
    );
    graph.add_initializer(params.w);
    graph.add_initializer(params.r);
    graph.add_initializer(params.b.expect("bias"));
    names
}

/// `[seq, 2, batch, hidden]` -> `[batch, seq, 2 * hidden]` (forward features, then backward).
fn bidirectional_to_batch_major(
    graph: &mut OnnxGraph,
    y: candle_onnx_export::Value,
    dims: (usize, usize, usize),
) -> candle_onnx_export::Result<candle_onnx_export::Value> {
    let (batch, seq, hidden) = dims;
    let y = ops::transpose(graph, y, &[2, 0, 1, 3], "y_batch_major")?;
    ops::reshape_to(
        graph,
        y,
        &[batch as i64, seq as i64, 2 * hidden as i64],
        "y",
    )
}

/// PyTorch-style bidirectional LSTM: a forward LSTM plus a `_reverse` LSTM run over the
/// reversed sequence, concatenated on the feature axis.
#[test]
fn bidirectional_lstm_matches_candle() -> TestResult {
    let (batch, seq, input_size, hidden) = (2usize, 5usize, 3usize, 4usize);
    let x = det_tensor(&[batch, seq, input_size], 110, 1.5)?;
    let (fwd, bwd) = (
        RnnDir::new(4, input_size, hidden, 111)?,
        RnnDir::new(4, input_size, hidden, 115)?,
    );

    let lstm_f = candle_nn::lstm(input_size, hidden, Default::default(), fwd.var_builder(""))?;
    let backward_cfg = candle_nn::LSTMConfig {
        direction: candle_nn::rnn::Direction::Backward,
        ..Default::default()
    };
    let lstm_b = candle_nn::lstm(
        input_size,
        hidden,
        backward_cfg,
        bwd.var_builder("_reverse"),
    )?;
    let y_f = lstm_f.states_to_tensor(&lstm_f.seq(&x)?)?;
    let y_b = reverse_seq(&lstm_b.states_to_tensor(&lstm_b.seq(&reverse_seq(&x)?)?)?)?;
    let expected = Tensor::cat(&[y_f, y_b], 2)?;

    let (ff, bf) = (fwd.flat()?, bwd.flat()?);
    let params = ops::lstm_params_bidirectional_from_ifgo(
        "bilstm",
        input_size,
        hidden,
        rnn_weights(&ff),
        rnn_weights(&bf),
    )?;
    assert_eq!(params.w.dims, vec![2, 4 * hidden as i64, input_size as i64]);

    let mut graph = OnnxGraph::new("lstm_bidirectional");
    let x_in = input_like(&mut graph, "x", &x);
    let (w, r, b) = add_rnn_params(&mut graph, params);
    let x_t = ops::transpose(&mut graph, x_in, &[1, 0, 2], "x_seq_major")?;
    let y = ops::lstm(
        &mut graph,
        x_t,
        &w,
        &r,
        Some(&b),
        None,
        None,
        None,
        hidden as i64,
        Some("bidirectional"),
        "lstm_y",
    )?;
    let y = bidirectional_to_batch_major(&mut graph, y, (batch, seq, hidden))?;
    graph.add_output(y);
    check(
        "lstm_bidirectional",
        &graph,
        &[("x", &x)],
        &expected,
        Tol::LOOSE,
    )
}

/// `candle_nn::GRU` vs ONNX `GRU` (`linear_before_reset = 1`), forward and bidirectional.
#[test]
fn gru_matches_candle() -> TestResult {
    let (batch, seq, input_size, hidden) = (2usize, 6usize, 3usize, 5usize);
    let x = det_tensor(&[batch, seq, input_size], 120, 1.5)?;
    let (fwd, bwd) = (
        RnnDir::new(3, input_size, hidden, 121)?,
        RnnDir::new(3, input_size, hidden, 125)?,
    );
    let gru_f = candle_nn::gru(input_size, hidden, Default::default(), fwd.var_builder(""))?;
    let gru_b = candle_nn::gru(input_size, hidden, Default::default(), bwd.var_builder(""))?;
    // `GRU::states_to_tensor` concatenates (unlike `LSTM`, which stacks): [batch, seq * hidden].
    let y_f = gru_f
        .states_to_tensor(&gru_f.seq(&x)?)?
        .reshape((batch, seq, hidden))?;
    let y_b = gru_b
        .states_to_tensor(&gru_b.seq(&reverse_seq(&x)?)?)?
        .reshape((batch, seq, hidden))?;
    let y_b = reverse_seq(&y_b)?;
    let (ff, bf) = (fwd.flat()?, bwd.flat()?);

    // Forward only.
    let params = ops::gru_params_from_rzn("gru", input_size, hidden, rnn_weights(&ff))?;
    let mut graph = OnnxGraph::new("gru_forward");
    let x_in = input_like(&mut graph, "x", &x);
    let (w, r, b) = add_rnn_params(&mut graph, params);
    let x_t = ops::transpose(&mut graph, x_in, &[1, 0, 2], "x_seq_major")?;
    let y = ops::gru(
        &mut graph,
        x_t,
        &w,
        &r,
        Some(&b),
        None,
        None,
        hidden as i64,
        None,
        "gru_y",
    )?;
    let y = ops::squeeze_axes(&mut graph, y, &[1], "gru_y_squeezed")?;
    let y = ops::transpose(&mut graph, y, &[1, 0, 2], "y")?;
    graph.add_output(y);
    check("gru_forward", &graph, &[("x", &x)], &y_f, Tol::LOOSE)?;

    // Bidirectional.
    let params = ops::gru_params_bidirectional_from_rzn(
        "bigru",
        input_size,
        hidden,
        rnn_weights(&ff),
        rnn_weights(&bf),
    )?;
    let mut graph = OnnxGraph::new("gru_bidirectional");
    let x_in = input_like(&mut graph, "x", &x);
    let (w, r, b) = add_rnn_params(&mut graph, params);
    let x_t = ops::transpose(&mut graph, x_in, &[1, 0, 2], "x_seq_major")?;
    let y = ops::gru(
        &mut graph,
        x_t,
        &w,
        &r,
        Some(&b),
        None,
        None,
        hidden as i64,
        Some("bidirectional"),
        "gru_y",
    )?;
    let y = bidirectional_to_batch_major(&mut graph, y, (batch, seq, hidden))?;
    graph.add_output(y);
    let expected = Tensor::cat(&[y_f, y_b], 2)?;
    check(
        "gru_bidirectional",
        &graph,
        &[("x", &x)],
        &expected,
        Tol::LOOSE,
    )
}
