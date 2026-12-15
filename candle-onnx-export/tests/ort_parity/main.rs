//! Numerical parity tests: candle forward pass vs. ONNX Runtime on the exported graph.
//!
//! These tests need ONNX Runtime and are gated behind the `ort-parity` feature:
//!
//! ```text
//! cargo test --features ort-parity --test ort_parity
//! ```
//!
//! Each case builds a small candle model, runs it with candle on CPU, exports the equivalent graph
//! with `candle-onnx-export`, runs that graph through ONNX Runtime, and compares outputs.
//!
//! Set `CANDLE_ONNX_EXPORT_DUMP_DIR=<dir>` to also write every exported model to `<dir>` so that
//! `scripts/check_models.py` can run `onnx.checker` (with full shape inference) over them.

use std::sync::OnceLock;

use candle_core::{DType, Device, Module, Tensor};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, Dim, ExportOptions, OnnxGraph, Shape, TensorElementType,
    Value,
};
use ort::{environment::Environment, session::Session, value::Tensor as OrtTensor};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Default tolerances for f32 graphs. Kernels differ (BLAS vs. MLAS, erf approximations), so
/// bit-exactness is not expected, but anything beyond these bounds indicates a real mismatch.
const ATOL: f32 = 1e-5;
const RTOL: f32 = 1e-4;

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
fn det_values(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn det_tensor(dims: &[usize], seed: u64, scale: f32) -> candle_core::Result<Tensor> {
    let len = dims.iter().product();
    Tensor::from_vec(det_values(len, seed, scale), dims, &Device::Cpu)
}

/// Serialises `graph`, optionally dumps it for `onnx.checker`, runs it with ONNX Runtime on a
/// single f32 input and returns the first output as `(dims, values)`.
fn run_ort(
    graph: &OnnxGraph,
    input_name: &str,
    input: &Tensor,
) -> std::result::Result<(Vec<usize>, Vec<f32>), Box<dyn std::error::Error>> {
    let options = ExportOptions {
        opset_version: graph.required_opset_version().unwrap_or(18).max(18),
        ..ExportOptions::default()
    };
    let bytes = graph.to_embedded_bytes(&options);

    if let Some(dir) = std::env::var_os("CANDLE_ONNX_EXPORT_DUMP_DIR") {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            std::path::Path::new(&dir).join(format!("{}.onnx", graph.name())),
            &bytes,
        )?;
    }

    let mut session = Session::builder(ort_env())?.commit_from_memory(&bytes)?;

    let dims = input.dims().to_vec();
    let data = input.flatten_all()?.to_vec1::<f32>()?;
    let ort_input = OrtTensor::from_array((dims, data))?;
    let outputs = session.run(ort::inputs![input_name => ort_input])?;

    let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
    let shape = shape.iter().map(|&d| d as usize).collect();
    Ok((shape, values.to_vec()))
}

/// Asserts `|a - b| <= atol + rtol * |b|` elementwise and reports the worst offender.
fn assert_allclose(case: &str, candle: &Tensor, ort: &(Vec<usize>, Vec<f32>)) -> TestResult {
    assert_eq!(
        candle.dims(),
        ort.0.as_slice(),
        "{case}: output shape mismatch"
    );
    let expected = candle.flatten_all()?.to_vec1::<f32>()?;
    let mut worst = (0usize, 0f32);
    for (i, (e, a)) in expected.iter().zip(&ort.1).enumerate() {
        let err = (e - a).abs();
        assert!(
            err <= ATOL + RTOL * e.abs(),
            "{case}: element {i} differs: candle={e} ort={a} |diff|={err}"
        );
        if err > worst.1 {
            worst = (i, err);
        }
    }
    eprintln!(
        "{case}: {} elements within atol={ATOL} rtol={RTOL}, max |diff|={:e} at {}",
        expected.len(),
        worst.1,
        worst.0
    );
    Ok(())
}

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

/// Smallest useful case: `act(Linear(x))`, exported as `Gemm(transB=1)` + activation, with a
/// symbolic batch dimension that is bound to a concrete size only at inference time.
#[test]
fn linear_activation_matches_candle() -> TestResult {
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
        let out = act.onnx(&mut graph, hidden, "y")?;
        graph.add_output(out);

        let actual = run_ort(&graph, "x", &x)?;
        assert_allclose(&case, &expected, &actual)?;
    }
    Ok(())
}

/// Two-layer MLP, mirroring `examples/simple_mlp.rs`: Linear -> ReLU -> Linear.
#[test]
fn mlp_matches_candle() -> TestResult {
    let w0 = det_tensor(&[8, 4], 10, 0.5)?;
    let b0 = det_tensor(&[8], 11, 0.1)?;
    let w1 = det_tensor(&[3, 8], 12, 0.5)?;
    let b1 = det_tensor(&[3], 13, 0.1)?;
    let x = det_tensor(&[7, 4], 14, 2.0)?;

    let l0 = candle_nn::Linear::new(w0.clone(), Some(b0.clone()));
    let l1 = candle_nn::Linear::new(w1.clone(), Some(b1.clone()));
    let expected = l1.forward(&l0.forward(&x)?.relu()?)?;
    assert_eq!(expected.dtype(), DType::F32);

    let mut graph = OnnxGraph::new("mlp");
    let input = graph.add_input(
        "features",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(4usize)]),
    );
    for (name, t) in [
        ("l0.weight", &w0),
        ("l0.bias", &b0),
        ("l1.weight", &w1),
        ("l1.bias", &b1),
    ] {
        graph.add_initializer(tensor_to_initializer(name, t)?);
    }
    let h = ops::linear(&mut graph, input, "l0.weight", Some("l0.bias"), "h")?;
    let h = ops::relu(&mut graph, h, "h_relu")?;
    let y = ops::linear(&mut graph, h, "l1.weight", Some("l1.bias"), "prediction")?;
    graph.add_output(y);

    let actual = run_ort(&graph, "features", &x)?;
    assert_allclose("mlp", &expected, &actual)
}
