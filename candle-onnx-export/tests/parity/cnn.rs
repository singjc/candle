//! 2D convolution, pooling and batch normalization vs candle-nn.

use candle_core::{ModuleT, D};
use candle_nn::{BatchNorm, Conv2d, Conv2dConfig, Module};
use candle_onnx_export::{
    candle::tensor_to_initializer,
    ops::{self, BatchNormParams, Conv2dOptions},
    Dim, OnnxGraph,
};

use crate::{
    harness::{check, det_tensor, TestResult, Tol},
    input_like,
};

fn fixed(dims: &[usize]) -> Vec<Dim> {
    dims.iter().map(|&d| Dim::from(d)).collect()
}

#[test]
fn conv2d_matches_candle() -> TestResult {
    let x = det_tensor(&[2, 4, 9, 7], 80, 2.0)?;
    // (case, out_channels, groups, padding, stride, dilation, kernel)
    let cases = [
        ("conv2d_basic", 6, 1, 0, 1, 1, 3),
        ("conv2d_pad_stride", 6, 1, 1, 2, 1, 3),
        ("conv2d_dilated_grouped", 4, 2, 2, 1, 2, 3),
        ("conv2d_depthwise", 4, 4, 1, 1, 1, 3),
    ];
    for (i, (case, out_c, groups, padding, stride, dilation, k)) in cases.into_iter().enumerate() {
        let seed = 81 + 2 * i as u64;
        let w = det_tensor(&[out_c, 4 / groups, k, k], seed, 0.5)?;
        let b = det_tensor(&[out_c], seed + 1, 0.5)?;
        let cfg = Conv2dConfig {
            padding,
            stride,
            dilation,
            groups,
            ..Default::default()
        };
        let expected = Conv2d::new(w.clone(), Some(b.clone()), cfg).forward(&x)?;

        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("w", &w)?);
        graph.add_initializer(tensor_to_initializer("b", &b)?);
        let options = Conv2dOptions::from_candle(padding, stride, dilation, groups);
        let y = ops::conv2d(&mut graph, x_in, "w", Some("b"), options, "y")?;
        assert_eq!(
            y.shape.dims().unwrap(),
            fixed(expected.dims()),
            "{case}: inferred shape"
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

#[test]
fn pooling_matches_candle() -> TestResult {
    let x = det_tensor(&[2, 3, 8, 7], 90, 3.0)?;
    for (case, kernel, stride) in [
        ("max_pool2d_2x2", [2, 2], [2, 2]),
        ("max_pool2d_3x2_s1", [3, 2], [1, 1]),
        ("avg_pool2d_2x2", [2, 2], [2, 2]),
        ("avg_pool2d_3x3_s2", [3, 3], [2, 2]),
    ] {
        let k = (kernel[0] as usize, kernel[1] as usize);
        let s = (stride[0] as usize, stride[1] as usize);
        let max = case.starts_with("max");
        let expected = if max {
            x.max_pool2d_with_stride(k, s)?
        } else {
            x.avg_pool2d_with_stride(k, s)?
        };
        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        let y = if max {
            ops::max_pool2d(&mut graph, x_in, kernel, stride, "y")?
        } else {
            ops::avg_pool2d(&mut graph, x_in, kernel, stride, "y")?
        };
        assert_eq!(
            y.shape.dims().unwrap(),
            fixed(expected.dims()),
            "{case}: inferred shape"
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }

    let expected = x.mean_keepdim(D::Minus1)?.mean_keepdim(D::Minus2)?;
    let mut graph = OnnxGraph::new("global_avg_pool");
    let x_in = input_like(&mut graph, "x", &x);
    let y = ops::global_avg_pool(&mut graph, x_in, "y")?;
    assert_eq!(y.shape.dims().unwrap(), fixed(&[2, 3, 1, 1]));
    graph.add_output(y);
    check("global_avg_pool", &graph, &[("x", &x)], &expected, Tol::F32)
}

#[test]
fn batch_norm_matches_candle() -> TestResult {
    let x = det_tensor(&[2, 5, 4, 3], 95, 3.0)?;
    let mean = det_tensor(&[5], 96, 1.0)?;
    let var = (det_tensor(&[5], 97, 0.5)?.abs()? + 0.5)?;
    let weight = (det_tensor(&[5], 98, 0.5)? + 1.0)?;
    let bias = det_tensor(&[5], 99, 0.5)?;
    let eps = 1e-5;
    let bn = BatchNorm::new(
        5,
        mean.clone(),
        var.clone(),
        weight.clone(),
        bias.clone(),
        eps,
    )?;
    let expected = bn.forward_t(&x, false)?;

    let mut graph = OnnxGraph::new("batch_norm");
    let x_in = input_like(&mut graph, "x", &x);
    for (name, t) in [
        ("bn.weight", &weight),
        ("bn.bias", &bias),
        ("bn.mean", &mean),
        ("bn.var", &var),
    ] {
        graph.add_initializer(tensor_to_initializer(name, t)?);
    }
    let params = BatchNormParams::new("bn.weight", "bn.bias", "bn.mean", "bn.var");
    let y = ops::batch_normalization(&mut graph, x_in, params, eps as f32, "y")?;
    graph.add_output(y);
    check("batch_norm", &graph, &[("x", &x)], &expected, Tol::F32)?;

    // A small CNN stem: Conv2d -> BatchNorm -> ReLU -> MaxPool -> GlobalAveragePool.
    let w = det_tensor(&[5, 2, 3, 3], 100, 0.5)?;
    let input = det_tensor(&[1, 2, 10, 10], 101, 2.0)?;
    let conv = Conv2d::new(
        w.clone(),
        None,
        Conv2dConfig {
            padding: 1,
            ..Default::default()
        },
    );
    let expected = bn
        .forward_t(&conv.forward(&input)?, false)?
        .relu()?
        .max_pool2d(2)?
        .mean_keepdim(D::Minus1)?
        .mean_keepdim(D::Minus2)?;

    let mut graph = OnnxGraph::new("cnn_stem");
    let x_in = input_like(&mut graph, "x", &input);
    graph.add_initializer(tensor_to_initializer("conv.weight", &w)?);
    for (name, t) in [
        ("bn.weight", &weight),
        ("bn.bias", &bias),
        ("bn.mean", &mean),
        ("bn.var", &var),
    ] {
        graph.add_initializer(tensor_to_initializer(name, t)?);
    }
    let h = ops::conv2d(
        &mut graph,
        x_in,
        "conv.weight",
        None,
        Conv2dOptions::from_candle(1, 1, 1, 1),
        "conv",
    )?;
    let params = BatchNormParams::new("bn.weight", "bn.bias", "bn.mean", "bn.var");
    let h = ops::batch_normalization(&mut graph, h, params, eps as f32, "bn")?;
    let h = ops::relu(&mut graph, h, "relu")?;
    let h = ops::max_pool2d(&mut graph, h, [2, 2], [2, 2], "pool")?;
    let y = ops::global_avg_pool(&mut graph, h, "y")?;
    assert_eq!(y.shape.dims().unwrap(), fixed(&[1, 5, 1, 1]));
    graph.add_output(y);
    check("cnn_stem", &graph, &[("x", &input)], &expected, Tol::F32)
}

#[test]
fn conv_transpose_matches_candle() -> TestResult {
    use candle_nn::{
        ConvTranspose1d, ConvTranspose1dConfig, ConvTranspose2d, ConvTranspose2dConfig,
    };
    use candle_onnx_export::ops::ConvTransposeOptions;

    // 1D: (case, groups, padding, output_padding, stride, dilation)
    let x = det_tensor(&[2, 4, 7], 130, 2.0)?;
    for (i, (case, groups, padding, output_padding, stride, dilation)) in [
        ("conv_transpose1d_basic", 1, 0, 0, 1, 1),
        ("conv_transpose1d_stride_pad", 1, 1, 1, 2, 1),
        ("conv_transpose1d_grouped_dilated", 2, 1, 0, 2, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 131 + 2 * i as u64;
        let w = det_tensor(&[4, 6 / groups, 3], seed, 0.5)?;
        let b = det_tensor(&[6], seed + 1, 0.5)?;
        let cfg = ConvTranspose1dConfig {
            padding,
            output_padding,
            stride,
            dilation,
            groups,
        };
        // Reference computed one batch element at a time: candle's CPU `conv_transpose1d`
        // fast path (no padding/dilation) is wrong for batch > 1, because the batched matmul
        // of a transposed lhs with a stride-0 broadcast rhs miscomputes every batch but the first.
        let layer = ConvTranspose1d::new(w.clone(), Some(b.clone()), cfg);
        let per_batch = (0..x.dim(0)?)
            .map(|i| layer.forward(&x.narrow(0, i, 1)?))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let expected = candle_core::Tensor::cat(&per_batch, 0)?;

        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("w", &w)?);
        graph.add_initializer(tensor_to_initializer("b", &b)?);
        let options =
            ConvTransposeOptions::from_candle(padding, output_padding, stride, dilation, groups);
        let y = ops::conv_transpose1d(&mut graph, x_in, "w", Some("b"), options, "y")?;
        assert_eq!(
            y.shape.dims().unwrap(),
            fixed(expected.dims()),
            "{case}: inferred shape"
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }

    // 2D (candle has no groups here).
    let x = det_tensor(&[2, 3, 5, 4], 140, 2.0)?;
    for (i, (case, padding, output_padding, stride, dilation)) in [
        ("conv_transpose2d_basic", 0, 0, 1, 1),
        ("conv_transpose2d_upsample", 1, 1, 2, 1),
        ("conv_transpose2d_dilated", 0, 0, 1, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 141 + 2 * i as u64;
        let w = det_tensor(&[3, 4, 3, 3], seed, 0.5)?;
        let b = det_tensor(&[4], seed + 1, 0.5)?;
        let cfg = ConvTranspose2dConfig {
            padding,
            output_padding,
            stride,
            dilation,
        };
        let expected = ConvTranspose2d::new(w.clone(), Some(b.clone()), cfg).forward(&x)?;

        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("w", &w)?);
        graph.add_initializer(tensor_to_initializer("b", &b)?);
        let options =
            ConvTransposeOptions::from_candle(padding, output_padding, stride, dilation, 1);
        let y = ops::conv_transpose2d(&mut graph, x_in, "w", Some("b"), options, "y")?;
        assert_eq!(
            y.shape.dims().unwrap(),
            fixed(expected.dims()),
            "{case}: inferred shape"
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}

#[test]
fn group_norm_matches_candle() -> TestResult {
    for (case, dims, groups) in [
        ("group_norm_4d", vec![2usize, 6, 4, 3], 3usize),
        ("group_norm_3d", vec![2, 8, 5], 2),
        ("group_norm_instance", vec![1, 4, 3, 3], 4),
    ] {
        let c = dims[1];
        let x = det_tensor(&dims, 150, 3.0)?;
        let w = (det_tensor(&[c], 151, 0.5)? + 1.0)?;
        let b = det_tensor(&[c], 152, 0.5)?;
        let eps = 1e-5;
        let expected =
            candle_nn::GroupNorm::new(w.clone(), b.clone(), c, groups, eps)?.forward(&x)?;

        let mut graph = OnnxGraph::new(case);
        let x_in = input_like(&mut graph, "x", &x);
        graph.add_initializer(tensor_to_initializer("gn.weight", &w)?);
        graph.add_initializer(tensor_to_initializer("gn.bias", &b)?);
        let y = ops::group_normalization(
            &mut graph,
            x_in,
            groups as i64,
            "gn.weight",
            "gn.bias",
            eps as f32,
            "y",
        )?;
        assert_eq!(
            y.shape.dims().unwrap(),
            fixed(&dims),
            "{case}: inferred shape"
        );
        graph.add_output(y);
        check(case, &graph, &[("x", &x)], &expected, Tol::F32)?;
    }
    Ok(())
}
