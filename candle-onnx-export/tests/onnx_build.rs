use std::fs;

use candle_onnx_export::{
    onnx_proto::ModelProto, ops, Dim, ExportContext, ExportOptions, OnnxGraph, Shape, TensorData,
    TensorElementType, WeightFormat,
};
use prost::Message;

fn tiny_graph() -> candle_onnx_export::Result<OnnxGraph> {
    let mut graph = OnnxGraph::new("tiny");
    let input = graph.add_input(
        "input",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(3usize)]),
    );
    graph.add_initializer(TensorData::from_f32(
        "linear.weight",
        &[2, 3],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )?);
    graph.add_initializer(TensorData::from_f32("linear.bias", &[2], &[0.5, -0.5])?);
    let output = ops::linear(
        &mut graph,
        input,
        "linear.weight",
        Some("linear.bias"),
        "output",
    )?;
    graph.add_output(output);
    Ok(graph)
}

#[test]
fn embedded_export_writes_initializers_into_model_proto() -> candle_onnx_export::Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("tiny.onnx");

    tiny_graph()?.save(&model_path, ExportOptions::default())?;

    let bytes = fs::read(&model_path).unwrap();
    let model = ModelProto::decode(bytes.as_slice())?;
    let graph = model.graph.expect("graph");

    assert_eq!(graph.name, "tiny");
    assert_eq!(graph.node.len(), 1);
    assert_eq!(graph.node[0].op_type, "Gemm");
    assert_eq!(graph.initializer.len(), 2);
    assert!(graph
        .initializer
        .iter()
        .all(|tensor| !tensor.raw_data.is_empty()));
    assert!(graph
        .initializer
        .iter()
        .all(|tensor| tensor.external_data.is_empty()));

    Ok(())
}

#[test]
fn external_export_writes_sidecar_data_file() -> candle_onnx_export::Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let model_path = dir.path().join("tiny.onnx");
    let data_path = dir.path().join("tiny.onnx.data");

    tiny_graph()?.save(
        &model_path,
        ExportOptions {
            weight_format: WeightFormat::External {
                data_filename: "tiny.onnx.data".to_string(),
                size_threshold: 0,
            },
            ..ExportOptions::default()
        },
    )?;

    assert!(data_path.exists());
    assert_eq!(fs::metadata(&data_path).unwrap().len(), 32);

    let bytes = fs::read(&model_path).unwrap();
    let model = ModelProto::decode(bytes.as_slice())?;
    let graph = model.graph.expect("graph");
    assert_eq!(graph.initializer.len(), 2);
    assert!(graph
        .initializer
        .iter()
        .all(|tensor| tensor.raw_data.is_empty()));
    assert!(graph.initializer.iter().all(|tensor| tensor
        .external_data
        .iter()
        .any(|entry| entry.key == "location")));

    Ok(())
}

#[test]
fn missing_initializer_is_reported() {
    let mut graph = OnnxGraph::new("bad");
    let input = graph.add_input(
        "input",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(3usize)]),
    );

    let err = ops::linear(&mut graph, input, "missing.weight", None, "output")
        .expect_err("missing weight should fail");

    assert!(err.to_string().contains("missing.weight"));
}

#[test]
fn generic_ops_can_use_dynamic_values_and_static_shape_helpers() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("generic_ops");
    let input = graph.add_input(
        "input",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(4usize)]),
    );
    let residual = graph.add_input(
        "residual",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(4usize)]),
    );

    let sliced = ops::slice_i64(
        &mut graph,
        input,
        &[0],
        &[2],
        Some(&[2_i64][..]),
        None,
        "first_two_features",
    )?;
    let cast = ops::cast(
        &mut graph,
        sliced,
        TensorElementType::Float32,
        "first_two_features_f32",
    )?;
    let reshaped = ops::reshape_to(&mut graph, cast, &[0, -1], "flat_features")?;
    let output = ops::add(&mut graph, reshaped, residual, "with_residual")?;
    graph.add_output(output);

    let node_types = graph
        .nodes()
        .iter()
        .map(|node| node.op_type.as_str())
        .collect::<Vec<_>>();
    assert_eq!(node_types, ["Slice", "Cast", "Reshape", "Add"]);
    assert!(graph
        .initializers()
        .iter()
        .any(|initializer| initializer.tensor.name.starts_with("slice_starts_")));
    assert!(graph
        .initializers()
        .iter()
        .any(|initializer| initializer.tensor.name.starts_with("reshape_shape_")));

    Ok(())
}

#[test]
fn constant_layer_norm_and_gelu_export_to_runtime_friendly_nodes() -> candle_onnx_export::Result<()>
{
    let mut graph = OnnxGraph::new("transformer_primitives");
    let input = graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
    );
    graph.add_initializer(TensorData::from_f32("ln.weight", &[8], &[1.0; 8])?);
    graph.add_initializer(TensorData::from_f32("ln.bias", &[8], &[0.0; 8])?);

    let normed = ops::layer_normalization(
        &mut graph,
        input,
        "ln.weight",
        Some("ln.bias"),
        -1,
        1e-5,
        "hidden_norm",
    )?;
    let output = ops::gelu(&mut graph, normed, "hidden_gelu")?;
    graph.add_output(output);

    assert!(graph
        .nodes()
        .iter()
        .any(|node| node.op_type == "LayerNormalization"));
    assert!(graph.nodes().iter().any(|node| node.op_type == "Erf"));
    assert!(!graph.nodes().iter().any(|node| node.op_type == "Gelu"));

    Ok(())
}

#[test]
fn standard_attention_requests_opset_24() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("attention");
    let q = graph.add_input(
        "q",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
    );
    let k = graph.add_input(
        "k",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
    );
    let v = graph.add_input(
        "v",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
    );

    let output = ops::attention(
        &mut graph,
        q,
        k,
        v,
        None,
        ops::AttentionOptions::new(2).with_scale(0.5),
        "attn",
    )?;
    graph.add_output(output);

    assert_eq!(graph.required_opset_version(), Some(24));

    let model = graph.to_model_proto(&ExportOptions::default());
    assert_eq!(model.opset_import[0].domain, "");
    assert_eq!(model.opset_import[0].version, 24);

    let graph = model.graph.expect("graph");
    assert_eq!(graph.node.len(), 1);
    assert_eq!(graph.node[0].op_type, "Attention");

    Ok(())
}

#[test]
fn export_context_creates_scoped_initializer_values() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("ctx");
    let mut ctx = ExportContext::with_prefix(&mut graph, "block0");

    let axes = ctx.vec_i64("axes", &[1, 2])?;
    let scale = ctx.scalar_f32("scale", 0.5)?;

    assert_eq!(axes.elem_type, TensorElementType::Int64);
    assert_eq!(scale.elem_type, TensorElementType::Float32);
    assert!(ctx.graph.has_initializer(&axes.name));
    assert!(axes.name.starts_with("block0_axes_"));

    Ok(())
}

#[test]
fn unknown_rank_outputs_are_not_declared_as_scalars() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("unknown_rank");
    let input = graph.add_input("x", TensorElementType::Float32, Shape::unknown());
    let output = ops::relu(&mut graph, input, "y")?;
    graph.add_output(output);

    let model = graph.to_model_proto(&ExportOptions::default());
    let graph = model.graph.expect("graph");
    for value in graph.input.iter().chain(&graph.output) {
        let Some(candle_onnx_export::onnx_proto::type_proto::Value::TensorType(tensor)) =
            value.r#type.as_ref().and_then(|t| t.value.as_ref())
        else {
            panic!("tensor type expected");
        };
        // An empty dim list would mean rank 0; unknown rank must omit the shape entirely.
        assert!(tensor.shape.is_none(), "{} declared a shape", value.name);
    }
    Ok(())
}

#[test]
fn scalar_shapes_are_distinct_from_unknown_rank() -> candle_onnx_export::Result<()> {
    assert_ne!(Shape::scalar(), Shape::unknown());
    assert_eq!(Shape::scalar().rank(), Some(0));
    assert_eq!(Shape::unknown().rank(), None);
    assert_eq!(Shape::default(), Shape::unknown());

    // A `Constant` scalar keeps rank 0, so `Expand` can infer its output from the target alone.
    let mut graph = OnnxGraph::new("scalars");
    let one = ops::constant(&mut graph, TensorData::scalar_f32("one", 1.0)?, "one")?;
    assert_eq!(one.shape, Shape::scalar());
    let ones = ops::expand_to(&mut graph, one, &[2, 3], "ones")?;
    assert_eq!(ones.shape, Shape::from_dims([Dim::Fixed(2), Dim::Fixed(3)]));
    // Reducing every axis without keepdims gives a scalar output, written as an empty dim list.
    let total = ops::reduce_sum(&mut graph, ones, None, false, "total")?;
    assert_eq!(total.shape, Shape::scalar());
    graph.add_output(total);

    let model = graph.to_model_proto(&ExportOptions::default());
    let output = &model.graph.expect("graph").output[0];
    let Some(candle_onnx_export::onnx_proto::type_proto::Value::TensorType(tensor)) =
        output.r#type.as_ref().and_then(|t| t.value.as_ref())
    else {
        panic!("tensor type expected");
    };
    assert_eq!(tensor.shape.as_ref().map(|s| s.dim.len()), Some(0));
    Ok(())
}

#[test]
fn op_helpers_track_output_shapes() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("shapes");
    let x = graph.add_input(
        "x",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(8usize)]),
    );
    graph.add_initializer(TensorData::from_f32("w", &[4, 8], &[0.0; 32])?);

    let y = ops::linear(&mut graph, x.clone(), "w", None, "y")?;
    assert_eq!(
        y.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from("seq"), Dim::from(4usize)]
    );

    let t = ops::transpose(&mut graph, y, &[0, 2, 1], "t")?;
    assert_eq!(
        t.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from(4usize), Dim::from("seq")]
    );

    let r = ops::reduce_mean_axes(&mut graph, t, &[-1], false, "r")?;
    assert_eq!(
        r.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from(4usize)]
    );

    let u = ops::unsqueeze_axes(&mut graph, r, &[1], "u")?;
    assert_eq!(
        u.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from(1usize), Dim::from(4usize)]
    );

    let s = ops::slice_i64(&mut graph, x, &[2], &[-2], Some(&[2]), None, "s")?;
    assert_eq!(
        s.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from("seq"), Dim::from(4usize)]
    );

    let b = ops::add(&mut graph, u, s, "b")?;
    assert_eq!(
        b.shape.dims().unwrap(),
        [Dim::from("batch"), Dim::from("seq"), Dim::from(4usize)]
    );
    Ok(())
}

#[test]
fn mask_and_rope_helpers_validate_and_infer_shapes() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("masks");
    let x = graph.add_input(
        "x",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::Fixed(4), Dim::Fixed(7)]),
    );

    // Odd or dynamic head dims cannot be split in half statically.
    assert!(ops::rope(&mut graph, x.clone(), "cos", "sin", "r").is_err());
    assert!(ops::range_i64(&mut graph, 0, 4, 0, "bad_range").is_err());

    for (start, limit, delta, len) in [(0, 10, 3, 4), (5, -4, -2, 5), (3, 3, 1, 0), (0, 3, -1, 0)] {
        let r = ops::range_i64(&mut graph, start, limit, delta, "r")?;
        assert_eq!(r.shape.dims().unwrap(), vec![Dim::Fixed(len)]);
        assert_eq!(r.elem_type, TensorElementType::Int64);
    }

    let mask = ops::less(&mut graph, x.clone(), x.clone(), "lt")?;
    assert_eq!(mask.elem_type, TensorElementType::Bool);
    assert_eq!(mask.shape, x.shape);

    let y = ops::expand_to(&mut graph, x.clone(), &[2, 1, 4, 1], "expanded")?;
    assert_eq!(
        y.shape.dims().unwrap(),
        vec![
            Dim::Fixed(2),
            Dim::from("batch"),
            Dim::Fixed(4),
            Dim::Fixed(7)
        ]
    );
    Ok(())
}

#[test]
fn recurrent_and_conv_transpose_helpers_validate_inputs() -> candle_onnx_export::Result<()> {
    // GRU gate reorder r, z, n -> z, r, h, stacked per direction.
    let (i, h) = (1usize, 1usize);
    fn weights(w: &[f32]) -> ops::RnnWeights<'_> {
        ops::RnnWeights {
            weight_ih: w,
            weight_hh: w,
            bias_ih: None,
            bias_hh: None,
        }
    }
    let (fwd, bwd) = ([1.0f32, 2.0, 3.0], [4.0f32, 5.0, 6.0]);
    let params = ops::gru_params_bidirectional_from_rzn("g", i, h, weights(&fwd), weights(&bwd))?;
    assert_eq!(params.w.dims, vec![2, 3, 1]);
    let w: Vec<f32> = params
        .w
        .raw_data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(w, vec![2.0, 1.0, 3.0, 5.0, 4.0, 6.0]);
    assert!(params.b.is_none());
    // Wrong weight length is reported, not silently truncated.
    assert!(ops::gru_params_from_rzn("g", 2, h, weights(&fwd)).is_err());

    let mut graph = OnnxGraph::new("convt");
    let x = graph.add_input(
        "x",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::Fixed(4), Dim::Fixed(7)]),
    );
    graph.add_initializer(TensorData::from_f32("w3", &[4, 3, 3], &[0.0; 36])?);
    graph.add_initializer(TensorData::from_f32("w2", &[4, 3], &[0.0; 12])?);
    assert!(
        ops::conv_transpose1d(&mut graph, x.clone(), "w2", None, Default::default(), "bad")
            .is_err()
    );
    let options = ops::ConvTransposeOptions::from_candle(1, 1, 2, 1, 2);
    let y = ops::conv_transpose1d(&mut graph, x.clone(), "w3", None, options, "y")?;
    // (7 - 1) * 2 + 1 + (3 - 1) + 1 - 2 = 14, channels = 3 * groups.
    assert_eq!(
        y.shape.dims().unwrap(),
        vec![Dim::from("batch"), Dim::Fixed(6), Dim::Fixed(14)]
    );

    graph.add_initializer(TensorData::from_f32("gn.w", &[4], &[1.0; 4])?);
    graph.add_initializer(TensorData::from_f32("gn.b", &[4], &[0.0; 4])?);
    assert!(
        ops::group_normalization(&mut graph, x.clone(), 3, "gn.w", "gn.b", 1e-5, "bad").is_err()
    );
    assert!(
        ops::group_normalization(&mut graph, x.clone(), 2, "gn.w", "missing", 1e-5, "bad").is_err()
    );
    let y = ops::group_normalization(&mut graph, x.clone(), 2, "gn.w", "gn.b", 1e-5, "gn")?;
    assert_eq!(y.shape, x.shape);
    Ok(())
}
