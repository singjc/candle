//! Convenience builders for common ONNX operations.
//!
//! These helpers intentionally stay close to ONNX's operator surface. Each helper also records
//! best-effort output shape metadata (rank plus any statically known or symbolic dims), following
//! the ONNX operator specs. That metadata is what gets written for graph outputs, which ONNX
//! requires to be annotated; dims that cannot be determined statically are left unknown.

use crate::{
    shape_infer, Attribute, Dim, Error, Node, OnnxGraph, Result, Shape, TensorData,
    TensorElementType, Value,
};

/// A named ONNX input consumed by a node.
///
/// An operand may be a model input, an intermediate value, or an initializer. Conversions from
/// [`Value`] preserve element type and shape metadata; conversions from names such as `&str` only
/// carry the ONNX value name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operand {
    name: String,
    elem_type: Option<TensorElementType>,
    shape: Option<Shape>,
}

impl Operand {
    /// Creates an operand from a raw ONNX value name.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            elem_type: None,
            shape: None,
        }
    }

    /// Creates an operand from a graph value and preserves its metadata.
    pub fn value(value: Value) -> Self {
        Self {
            name: value.name,
            elem_type: Some(value.elem_type),
            shape: Some(value.shape),
        }
    }

    /// Returns the ONNX value name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the element type when this operand was built from a typed graph value.
    pub fn elem_type(&self) -> Option<TensorElementType> {
        self.elem_type
    }

    /// Returns the shape when this operand was built from a typed graph value.
    pub fn shape(&self) -> Option<&Shape> {
        self.shape.as_ref()
    }
}

impl From<Value> for Operand {
    fn from(value: Value) -> Self {
        Operand::value(value)
    }
}

impl From<&Value> for Operand {
    fn from(value: &Value) -> Self {
        Operand::value(value.clone())
    }
}

impl From<String> for Operand {
    fn from(value: String) -> Self {
        Operand::named(value)
    }
}

impl From<&String> for Operand {
    fn from(value: &String) -> Self {
        Operand::named(value.clone())
    }
}

impl From<&str> for Operand {
    fn from(value: &str) -> Self {
        Operand::named(value)
    }
}

/// Adds Candle's `Linear` layer: `y = x @ weight.T + bias`.
///
/// `weight` (`[out_features, in_features]`) and `bias` (`[out_features]`) must be initializers.
///
/// - If `input` is known to be rank 2, or its rank is unknown, this emits a single
///   `Gemm(transB=1)` node, which is the fastest form on most runtimes but only accepts 2D inputs.
/// - If `input` is known to have rank 3 or more (e.g. `[batch, seq, hidden]`), it emits
///   `MatMul(x, Transpose(weight))` followed by `Add(bias)`, which broadcasts over the leading
///   dimensions like Candle's `Linear::forward`.
///
/// Use [`linear_matmul`] to force the `MatMul` form when the input rank is unknown.
pub fn linear(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    output_name: &str,
) -> Result<Value> {
    if input.shape.rank().is_some_and(|rank| rank >= 3) {
        return linear_matmul(graph, input, weight, bias, output_name);
    }
    let out_features = check_linear_params(graph, weight, bias)?;

    let mut inputs = vec![input.name.clone(), weight.to_string()];
    if let Some(bias) = bias {
        inputs.push(bias.to_string());
    }

    // Historical behaviour: unknown-rank inputs are labelled with a `batch` leading dimension.
    let leading = match input.shape.dims() {
        Some([first, _]) => first.clone(),
        _ => Dim::Symbol("batch".into()),
    };
    let output = Value::new(
        output_name,
        input.elem_type,
        Shape::from_dims([leading, out_features]),
    );
    let node_name = graph.unique_name("gemm");
    let node = Node::new(node_name, "Gemm", inputs, vec![output.name.clone()])
        .with_attr(Attribute::int("transB", 1));
    graph.add_node(node);
    Ok(output)
}

/// Adds Candle's `Linear` layer as `MatMul(x, Transpose(weight)) [+ Add(bias)]`.
///
/// Works for any input rank >= 1. See [`linear`], which picks this form automatically for inputs
/// known to have rank 3 or more.
pub fn linear_matmul(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    output_name: &str,
) -> Result<Value> {
    let out_features = check_linear_params(graph, weight, bias)?;

    let weight_t_name = graph.unique_name(&format!("{weight}_t"));
    let weight_t = transpose(
        graph,
        Value::new(weight, input.elem_type, Shape::unknown()),
        &[1, 0],
        &weight_t_name,
    )?;

    let mut out_shape = input.shape.clone();
    if let Some(last) = out_shape.dims_mut().and_then(|dims| dims.last_mut()) {
        *last = out_features;
    }

    let mut output = match bias {
        None => matmul(graph, input, weight_t, output_name)?,
        Some(bias) => {
            let mm_name = graph.unique_name(&format!("{output_name}_matmul"));
            let mm = matmul(graph, input, weight_t, &mm_name)?;
            add(graph, mm, bias, output_name)?
        }
    };
    output.shape = out_shape;
    Ok(output)
}

fn check_linear_params(graph: &OnnxGraph, weight: &str, bias: Option<&str>) -> Result<Dim> {
    let weight_dims =
        initializer_dims(graph, weight).ok_or_else(|| Error::MissingTensor(weight.to_string()))?;
    if weight_dims.len() != 2 {
        return Err(Error::InvalidGraph(format!(
            "linear weight {weight} must be rank 2 [out_features, in_features], got {weight_dims:?}"
        )));
    }
    if let Some(bias) = bias {
        if !graph.has_initializer(bias) {
            return Err(Error::MissingTensor(bias.to_string()));
        }
    }
    Ok(Dim::Fixed(weight_dims[0]))
}

fn initializer_dims(graph: &OnnxGraph, name: &str) -> Option<Vec<i64>> {
    graph
        .initializers()
        .iter()
        .find(|initializer| initializer.tensor.name == name)
        .map(|initializer| initializer.tensor.dims.clone())
}

/// Adds a `MatMul` node.
pub fn matmul<R>(graph: &mut OnnxGraph, lhs: Value, rhs: R, output_name: &str) -> Result<Value>
where
    R: Into<Operand>,
{
    let lhs_operand = Operand::from(lhs);
    let rhs_operand = rhs.into();
    let elem_type = lhs_operand.elem_type.unwrap_or(TensorElementType::Float32);
    let shape = match (
        operand_shape(graph, &lhs_operand),
        operand_shape(graph, &rhs_operand),
    ) {
        (Some(l), Some(r)) => shape_infer::matmul(&l, &r),
        _ => Shape::unknown(),
    };
    let output = Value::new(output_name, elem_type, shape);
    add_plain_node(
        graph,
        "MatMul",
        &[lhs_operand, rhs_operand],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds an `Add` node.
pub fn add<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    binary_like(graph, "Add", lhs, rhs, output_name)
}

/// Adds a `Sub` node.
pub fn sub<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    binary_like(graph, "Sub", lhs, rhs, output_name)
}

/// Adds a `Mul` node.
pub fn mul<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    binary_like(graph, "Mul", lhs, rhs, output_name)
}

/// Adds a `Div` node.
pub fn div<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    binary_like(graph, "Div", lhs, rhs, output_name)
}

/// Adds a `Pow` node.
pub fn pow<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    binary_like(graph, "Pow", lhs, rhs, output_name)
}

/// Adds a `PRelu` node.
pub fn prelu<S>(graph: &mut OnnxGraph, input: Value, slope: S, output_name: &str) -> Result<Value>
where
    S: Into<Operand>,
{
    let input_operand = Operand::from(input);
    let slope_operand = slope.into();
    let output = value_like(output_name, &[&input_operand]);
    add_plain_node(
        graph,
        "PRelu",
        &[input_operand, slope_operand],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds a `Relu` node.
pub fn relu(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Relu", input, output_name)
}

/// Adds a `Sigmoid` node.
pub fn sigmoid(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Sigmoid", input, output_name)
}

/// Adds a `Tanh` node.
pub fn tanh(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Tanh", input, output_name)
}

/// Adds a `Sqrt` node.
pub fn sqrt(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Sqrt", input, output_name)
}

/// Adds an `Erf` node.
pub fn erf(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Erf", input, output_name)
}

/// Adds an `Exp` node.
pub fn exp(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Exp", input, output_name)
}

/// Adds a `Log` node.
pub fn log(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Log", input, output_name)
}

/// Adds a `Neg` node.
pub fn neg(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Neg", input, output_name)
}

/// Adds a `Softmax` node.
pub fn softmax(graph: &mut OnnxGraph, input: Value, axis: i64, output_name: &str) -> Result<Value> {
    let output = Value::new(output_name, input.elem_type, input.shape.clone());
    let node_name = graph.unique_name("softmax");
    let node = Node::new(
        node_name,
        "Softmax",
        vec![input.name],
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("axis", axis));
    graph.add_node(node);
    Ok(output)
}

/// Attributes for [`attention`].
///
/// Mirrors the attributes of the opset-24 `ai.onnx::Attention` operator that this crate emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionOptions {
    /// Number of query heads (`q_num_heads`). Required for 3D inputs.
    pub q_num_heads: i64,
    /// Number of key/value heads (`kv_num_heads`). Smaller than `q_num_heads` for GQA/MQA.
    pub kv_num_heads: i64,
    /// Softmax scale. `None` uses the ONNX default `1 / sqrt(head_dim)`.
    pub scale: Option<f32>,
    /// Apply a causal (upper-triangular) mask in addition to any explicit mask.
    pub is_causal: bool,
}

impl AttentionOptions {
    /// Multi-head attention with `num_heads` query and key/value heads.
    pub fn new(num_heads: i64) -> Self {
        Self {
            q_num_heads: num_heads,
            kv_num_heads: num_heads,
            scale: None,
            is_causal: false,
        }
    }

    /// Sets the number of key/value heads (grouped-query attention).
    pub fn with_kv_num_heads(mut self, kv_num_heads: i64) -> Self {
        self.kv_num_heads = kv_num_heads;
        self
    }

    /// Sets an explicit softmax scale.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = Some(scale);
        self
    }

    /// Enables causal masking.
    pub fn causal(mut self) -> Self {
        self.is_causal = true;
        self
    }
}

/// Adds a standard-domain ONNX `Attention` node (opset 24).
///
/// Calling this raises the graph's required opset to 24 (see
/// [`OnnxGraph::required_opset_version`]); ONNX Runtime supports it from 1.23.
///
/// Inputs may use the 3D layout `[batch, seq, hidden]`, in which case
/// `hidden = num_heads * head_dim`, or the 4D layout `[batch, num_heads, seq, head_dim]`.
/// `attn_mask`, when present, is passed directly as the fourth input and must follow ONNX
/// Attention mask semantics: either a boolean keep-mask, or a floating additive bias that is
/// broadcastable to `[batch, q_num_heads, q_sequence_length, kv_sequence_length]`.
pub fn attention(
    graph: &mut OnnxGraph,
    q: Value,
    k: Value,
    v: Value,
    attn_mask: Option<Value>,
    options: AttentionOptions,
    output_name: &str,
) -> Result<Value> {
    let AttentionOptions {
        q_num_heads,
        kv_num_heads,
        scale,
        is_causal,
    } = options;
    if q_num_heads <= 0 {
        return Err(Error::InvalidGraph(format!(
            "Attention q_num_heads must be positive, got {q_num_heads}"
        )));
    }
    if kv_num_heads <= 0 || q_num_heads % kv_num_heads != 0 {
        return Err(Error::InvalidGraph(format!(
            "Attention kv_num_heads must be positive and divide q_num_heads ({q_num_heads}), got {kv_num_heads}"
        )));
    }

    graph.require_opset_version(24);

    let elem_type = q.elem_type;
    let out_shape = shape_infer::attention(&q.shape, &v.shape, q_num_heads, kv_num_heads);
    let mut inputs = vec![q.name, k.name, v.name];
    if let Some(mask) = attn_mask {
        inputs.push(mask.name);
    }

    let output = Value::new(output_name, elem_type, out_shape);
    let mut node = Node::new(
        graph.unique_name("attention"),
        "Attention",
        inputs,
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("q_num_heads", q_num_heads))
    .with_attr(Attribute::int("kv_num_heads", kv_num_heads));

    if let Some(scale) = scale {
        node = node.with_attr(Attribute::float("scale", scale));
    }
    if is_causal {
        node = node.with_attr(Attribute::int("is_causal", 1));
    }

    graph.add_node(node);
    Ok(output)
}

/// Adds a portable exact-GELU decomposition using primitive ONNX ops.
///
/// The emitted expression is `0.5 * x * (1 + erf(x / sqrt(2)))`, which avoids relying on contrib
/// or newer standard-domain `Gelu` operator availability.
pub fn gelu(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    gelu_erf(graph, input, output_name)
}

/// Adds a portable exact-GELU decomposition using primitive ONNX ops.
pub fn gelu_erf(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    let sqrt_2 = scalar_f32_initializer(graph, "gelu_sqrt_2", std::f32::consts::SQRT_2)?;
    let one = scalar_f32_initializer(graph, "gelu_one", 1.0)?;
    let half = scalar_f32_initializer(graph, "gelu_half", 0.5)?;

    let scaled_name = graph.unique_name("gelu_scaled");
    let scaled = div(graph, input.clone(), sqrt_2, &scaled_name)?;
    let erf_name = graph.unique_name("gelu_erf");
    let erf_value = erf(graph, scaled, &erf_name)?;
    let cdf_name = graph.unique_name("gelu_cdf");
    let cdf = add(graph, erf_value, one, &cdf_name)?;
    let weighted_name = graph.unique_name("gelu_weighted");
    let weighted = mul(graph, input, cdf, &weighted_name)?;
    mul(graph, weighted, half, output_name)
}

/// Adds tanh-approximate GELU, matching Candle's `Tensor::gelu` (the default `Activation::Gelu`
/// in many candle-transformers models), decomposed into primitive ops:
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
///
/// Use [`gelu`] / [`gelu_erf`] for the exact erf form (`Tensor::gelu_erf`).
pub fn gelu_tanh(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    let coeff = scalar_f32_initializer(graph, "gelu_tanh_coeff", 0.044715)?;
    let scale = scalar_f32_initializer(
        graph,
        "gelu_tanh_sqrt_2_over_pi",
        (2.0f32 / std::f32::consts::PI).sqrt(),
    )?;
    let one = scalar_f32_initializer(graph, "gelu_tanh_one", 1.0)?;
    let half = scalar_f32_initializer(graph, "gelu_tanh_half", 0.5)?;

    let n = |graph: &mut OnnxGraph, p: &str| graph.unique_name(p);
    let x2_name = n(graph, "gelu_tanh_x2");
    let x2 = mul(graph, input.clone(), input.clone(), &x2_name)?;
    let x3_name = n(graph, "gelu_tanh_x3");
    let x3 = mul(graph, x2, input.clone(), &x3_name)?;
    let cx3_name = n(graph, "gelu_tanh_cx3");
    let cx3 = mul(graph, x3, coeff, &cx3_name)?;
    let inner_name = n(graph, "gelu_tanh_inner");
    let inner = add(graph, input.clone(), cx3, &inner_name)?;
    let scaled_name = n(graph, "gelu_tanh_scaled");
    let scaled = mul(graph, inner, scale, &scaled_name)?;
    let t_name = n(graph, "gelu_tanh_t");
    let t = tanh(graph, scaled, &t_name)?;
    let cdf_name = n(graph, "gelu_tanh_cdf");
    let cdf = add(graph, t, one, &cdf_name)?;
    let weighted_name = n(graph, "gelu_tanh_weighted");
    let weighted = mul(graph, input, cdf, &weighted_name)?;
    mul(graph, weighted, half, output_name)
}

/// Adds SiLU / Swish, `x * sigmoid(x)`, matching Candle's `Tensor::silu`.
pub fn silu(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    let sig_name = graph.unique_name("silu_sigmoid");
    let sig = sigmoid(graph, input.clone(), &sig_name)?;
    mul(graph, input, sig, output_name)
}

/// Adds RMS normalization over the last axis, matching `candle_nn::RmsNorm`:
/// `x / sqrt(mean(x^2, axis=-1) + epsilon) * scale`.
///
/// This is decomposed into opset-18 primitives (`Mul`, `ReduceMean`, `Add`, `Sqrt`, `Div`) so it
/// runs on runtimes without the opset-23 `RMSNormalization` operator.
pub fn rms_normalization<S>(
    graph: &mut OnnxGraph,
    input: Value,
    scale: S,
    epsilon: f32,
    output_name: &str,
) -> Result<Value>
where
    S: Into<Operand>,
{
    let eps = scalar_f32_initializer(graph, "rms_norm_eps", epsilon)?;
    let sq_name = graph.unique_name("rms_norm_sq");
    let sq = mul(graph, input.clone(), input.clone(), &sq_name)?;
    let mean_name = graph.unique_name("rms_norm_mean");
    let mean = reduce_mean_axes(graph, sq, &[-1], true, &mean_name)?;
    let var_name = graph.unique_name("rms_norm_var");
    let var = add(graph, mean, eps, &var_name)?;
    let rms_name = graph.unique_name("rms_norm_rms");
    let rms = sqrt(graph, var, &rms_name)?;
    let normed_name = graph.unique_name("rms_norm_normed");
    let normed = div(graph, input, rms, &normed_name)?;
    mul(graph, normed, scale, output_name)
}

/// Adds an `Equal` node. The output is `BOOL`; candle's `Tensor::eq` returns `u8`, so [`cast`]
/// the result if a numeric mask is needed.
pub fn equal<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    compare_like(graph, "Equal", lhs, rhs, output_name)
}

/// Adds a `Less` node (`BOOL` output), matching `Tensor::lt`.
pub fn less<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    compare_like(graph, "Less", lhs, rhs, output_name)
}

/// Adds a `LessOrEqual` node (`BOOL` output), matching `Tensor::le`.
pub fn less_or_equal<L, R>(
    graph: &mut OnnxGraph,
    lhs: L,
    rhs: R,
    output_name: &str,
) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    compare_like(graph, "LessOrEqual", lhs, rhs, output_name)
}

/// Adds a `Greater` node (`BOOL` output), matching `Tensor::gt`.
pub fn greater<L, R>(graph: &mut OnnxGraph, lhs: L, rhs: R, output_name: &str) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    compare_like(graph, "Greater", lhs, rhs, output_name)
}

/// Adds a `GreaterOrEqual` node (`BOOL` output), matching `Tensor::ge`.
pub fn greater_or_equal<L, R>(
    graph: &mut OnnxGraph,
    lhs: L,
    rhs: R,
    output_name: &str,
) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    compare_like(graph, "GreaterOrEqual", lhs, rhs, output_name)
}

/// Adds a logical `Not` node on a `BOOL` tensor. Combine with [`equal`] for `Tensor::ne`.
pub fn not(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    unary_like(graph, "Not", input, output_name)
}

/// Adds a `Where` node: `condition ? on_true : on_false`, with multidirectional broadcasting.
///
/// Matches `condition.where_cond(on_true, on_false)` in candle, except that ONNX requires a
/// `BOOL` condition (candle uses `u8`/`u32`; [`cast`] a numeric mask to `BOOL` first).
pub fn where_cond<C, T, F>(
    graph: &mut OnnxGraph,
    condition: C,
    on_true: T,
    on_false: F,
    output_name: &str,
) -> Result<Value>
where
    C: Into<Operand>,
    T: Into<Operand>,
    F: Into<Operand>,
{
    let (condition, on_true, on_false) = (condition.into(), on_true.into(), on_false.into());
    let elem_type = on_true
        .elem_type
        .or(on_false.elem_type)
        .or_else(|| initializer_elem_type(graph, &on_true.name))
        .or_else(|| initializer_elem_type(graph, &on_false.name))
        .unwrap_or(TensorElementType::Float32);
    let shapes = [&condition, &on_true, &on_false].map(|o| operand_shape(graph, o));
    let shape = match shapes {
        [Some(c), Some(t), Some(f)] => {
            let ct = shape_infer::broadcast(&c, &t);
            match shape_infer::known(&ct) {
                Some(ct) => shape_infer::broadcast(ct, &f),
                None => Shape::unknown(),
            }
        }
        _ => Shape::unknown(),
    };
    let output = Value::new(output_name, elem_type, shape);
    add_plain_node(
        graph,
        "Where",
        &[condition, on_true, on_false],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds an `Expand` node using an existing `INT64` shape operand.
///
/// ONNX `Expand` broadcasts in both directions (a target dim of `1` keeps the input dim), which
/// is a superset of candle's `Tensor::broadcast_as`.
pub fn expand<S>(graph: &mut OnnxGraph, input: Value, shape: S, output_name: &str) -> Result<Value>
where
    S: Into<Operand>,
{
    let shape = shape.into();
    let out_shape = match (
        operand_shape(graph, &Operand::from(&input)),
        initializer_i64(graph, &shape.name),
    ) {
        (Some(dims), Some(target)) => shape_infer::broadcast(
            &dims,
            &target.iter().copied().map(Dim::Fixed).collect::<Vec<_>>(),
        ),
        _ => Shape::unknown(),
    };
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        "Expand",
        &[Operand::from(input), shape],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds an `Expand` node and creates an `INT64` initializer for the target shape.
pub fn expand_to(
    graph: &mut OnnxGraph,
    input: Value,
    dims: &[i64],
    output_name: &str,
) -> Result<Value> {
    let shape_name = graph.unique_name("expand_shape");
    graph.add_initializer(TensorData::vec_i64(shape_name.clone(), dims)?);
    expand(graph, input, shape_name, output_name)
}

/// Adds a `Trilu` node over the last two axes.
///
/// `upper = false` keeps the lower triangle (`j <= i + k`), `upper = true` keeps the upper
/// triangle (`j >= i + k`). For a `[n, n]` tensor of ones this matches candle's
/// `Tensor::tril2(n)` / `Tensor::triu2(n)` at `k = 0`.
pub fn trilu(
    graph: &mut OnnxGraph,
    input: Value,
    k: i64,
    upper: bool,
    output_name: &str,
) -> Result<Value> {
    let k_name = graph.unique_name("trilu_k");
    graph.add_initializer(TensorData::scalar_i64(k_name.clone(), k)?);
    let output = Value::new(output_name, input.elem_type, input.shape.clone());
    add_plain_node(
        graph,
        "Trilu",
        &[Operand::from(input), Operand::named(k_name)],
        &output,
        vec![Attribute::int("upper", i64::from(upper))],
    );
    Ok(output)
}

/// Adds a `Range` node from scalar `start`, `limit` and `delta` operands of the same type.
///
/// The output is 1D with a data-dependent length. See [`range_i64`] for static bounds.
pub fn range<S, L, D>(
    graph: &mut OnnxGraph,
    start: S,
    limit: L,
    delta: D,
    output_name: &str,
) -> Result<Value>
where
    S: Into<Operand>,
    L: Into<Operand>,
    D: Into<Operand>,
{
    let (start, limit, delta) = (start.into(), limit.into(), delta.into());
    let elem_type = start
        .elem_type
        .or_else(|| initializer_elem_type(graph, &start.name))
        .unwrap_or(TensorElementType::Int64);
    let output = Value::new(output_name, elem_type, Shape::from_dims([Dim::Unknown]));
    add_plain_node(graph, "Range", &[start, limit, delta], &output, Vec::new());
    Ok(output)
}

/// Adds an `INT64` `Range` node with static bounds, matching `Tensor::arange_step`.
pub fn range_i64(
    graph: &mut OnnxGraph,
    start: i64,
    limit: i64,
    delta: i64,
    output_name: &str,
) -> Result<Value> {
    if delta == 0 {
        return Err(Error::InvalidGraph(
            "Range delta must be non-zero".to_string(),
        ));
    }
    let mut names = Vec::with_capacity(3);
    for (prefix, value) in [
        ("range_start", start),
        ("range_limit", limit),
        ("range_delta", delta),
    ] {
        let name = graph.unique_name(prefix);
        graph.add_initializer(TensorData::scalar_i64(name.clone(), value)?);
        names.push(name);
    }
    let [start_name, limit_name, delta_name]: [String; 3] =
        names.try_into().expect("three range operands");
    let mut output = range(graph, start_name, limit_name, delta_name, output_name)?;
    let len = ((limit - start) as f64 / delta as f64).ceil().max(0.0) as i64;
    output.shape = Shape::from_dims([Dim::Fixed(len)]);
    Ok(output)
}

/// Adds rotary position embeddings in the non-interleaved ("rotate half") layout, matching
/// `candle_nn::rotary_emb::rope`.
///
/// `input` is `[batch, heads, seq, head_dim]` with a statically known `head_dim`; `cos` and `sin`
/// are `[seq, head_dim / 2]` (or anything that broadcasts against `[.., seq, head_dim / 2]`).
/// The result is `cat(x1 * cos - x2 * sin, x1 * sin + x2 * cos)` where `x1`/`x2` are the two
/// halves of the last axis.
pub fn rope<C, S>(
    graph: &mut OnnxGraph,
    input: Value,
    cos: C,
    sin: S,
    output_name: &str,
) -> Result<Value>
where
    C: Into<Operand>,
    S: Into<Operand>,
{
    let head_dim = match input.shape.dim(-1) {
        Some(Dim::Fixed(d)) if d % 2 == 0 => *d,
        _ => {
            return Err(Error::InvalidGraph(format!(
                "rope requires a static, even last dimension on {}",
                input.name
            )))
        }
    };
    let half = head_dim / 2;
    let x1_name = graph.unique_name("rope_x1");
    let x1 = slice_i64(
        graph,
        input.clone(),
        &[0],
        &[half],
        Some(&[-1]),
        None,
        &x1_name,
    )?;
    let x2_name = graph.unique_name("rope_x2");
    let x2 = slice_i64(
        graph,
        input,
        &[half],
        &[head_dim],
        Some(&[-1]),
        None,
        &x2_name,
    )?;
    let (lo, hi) = rotate_pair(graph, x1, x2, cos.into(), sin.into(), "rope")?;
    concat(graph, &[lo, hi], -1, output_name)
}

/// Adds rotary position embeddings in the interleaved layout (pairs `(x[2i], x[2i + 1])`),
/// matching `candle_nn::rotary_emb::rope_i`.
///
/// `input` is `[batch, heads, seq, head_dim]`; `cos` and `sin` are `[seq, head_dim / 2]`.
pub fn rope_interleaved<C, S>(
    graph: &mut OnnxGraph,
    input: Value,
    cos: C,
    sin: S,
    output_name: &str,
) -> Result<Value>
where
    C: Into<Operand>,
    S: Into<Operand>,
{
    let rank = shape_infer::known(&input.shape)
        .map(<[Dim]>::len)
        .ok_or_else(|| {
            Error::InvalidGraph(format!(
                "rope_interleaved requires a known rank on {}",
                input.name
            ))
        })?;
    // Prefer exact target dims; fall back to `0`/`-1` placeholders for dynamic axes.
    let target = input
        .shape
        .dims()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, dim)| match dim {
            Dim::Fixed(d) => *d,
            _ if i + 1 == rank => -1,
            _ => 0,
        })
        .collect::<Vec<_>>();
    let x0_name = graph.unique_name("rope_i_x0");
    let x0 = slice_i64(
        graph,
        input.clone(),
        &[0],
        &[i64::MAX],
        Some(&[-1]),
        Some(&[2]),
        &x0_name,
    )?;
    let x1_name = graph.unique_name("rope_i_x1");
    let x1 = slice_i64(
        graph,
        input,
        &[1],
        &[i64::MAX],
        Some(&[-1]),
        Some(&[2]),
        &x1_name,
    )?;
    let (even, odd) = rotate_pair(graph, x0, x1, cos.into(), sin.into(), "rope_i")?;
    let even_name = graph.unique_name("rope_i_even");
    let even = unsqueeze_axes(graph, even, &[-1], &even_name)?;
    let odd_name = graph.unique_name("rope_i_odd");
    let odd = unsqueeze_axes(graph, odd, &[-1], &odd_name)?;
    let pairs_name = graph.unique_name("rope_i_pairs");
    let pairs = concat(graph, &[even, odd], -1, &pairs_name)?;
    reshape_to(graph, pairs, &target, output_name)
}

/// `(a * cos - b * sin, a * sin + b * cos)`.
fn rotate_pair(
    graph: &mut OnnxGraph,
    a: Value,
    b: Value,
    cos: Operand,
    sin: Operand,
    prefix: &str,
) -> Result<(Value, Value)> {
    let tmp =
        |graph: &mut OnnxGraph, suffix: &str| graph.unique_name(&format!("{prefix}_{suffix}"));
    let n = tmp(graph, "a_cos");
    let a_cos = mul(graph, a.clone(), cos.clone(), &n)?;
    let n = tmp(graph, "b_sin");
    let b_sin = mul(graph, b.clone(), sin.clone(), &n)?;
    let n = tmp(graph, "a_sin");
    let a_sin = mul(graph, a, sin, &n)?;
    let n = tmp(graph, "b_cos");
    let b_cos = mul(graph, b, cos, &n)?;
    let n = tmp(graph, "first");
    let first = sub(graph, a_cos, b_sin, &n)?;
    let n = tmp(graph, "second");
    let second = add(graph, a_sin, b_cos, &n)?;
    Ok((first, second))
}

/// Adds a `Cast` node.
pub fn cast(
    graph: &mut OnnxGraph,
    input: Value,
    to: TensorElementType,
    output_name: &str,
) -> Result<Value> {
    let output = Value::new(output_name, to, input.shape.clone());
    let node_name = graph.unique_name("cast");
    let node = Node::new(
        node_name,
        "Cast",
        vec![input.name],
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("to", to.as_i32() as i64));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Constant` node with a tensor-valued attribute.
pub fn constant(graph: &mut OnnxGraph, tensor: TensorData, output_name: &str) -> Result<Value> {
    let output = Value::new(
        output_name,
        tensor.elem_type,
        Shape::from_dims(
            tensor
                .dims
                .iter()
                .copied()
                .map(Dim::Fixed)
                .collect::<Vec<_>>(),
        ),
    );
    let node_name = graph.unique_name("constant");
    let node = Node::new(
        node_name,
        "Constant",
        Vec::<String>::new(),
        vec![output.name.clone()],
    )
    .with_attr(Attribute::tensor("value", tensor));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Shape` node.
pub fn shape(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    let rank_dim = input
        .shape
        .rank()
        .map_or(Dim::Unknown, |rank| Dim::Fixed(rank as i64));
    let output = Value::new(
        output_name,
        TensorElementType::Int64,
        Shape::from_dims([rank_dim]),
    );
    let node_name = graph.unique_name("shape");
    graph.add_node(Node::new(
        node_name,
        "Shape",
        vec![input.name],
        vec![output.name.clone()],
    ));
    Ok(output)
}

/// Adds a `Reshape` node using an existing shape operand.
pub fn reshape<S>(graph: &mut OnnxGraph, input: Value, shape: S, output_name: &str) -> Result<Value>
where
    S: Into<Operand>,
{
    let shape = shape.into();
    let out_shape = match initializer_i64(graph, &shape.name) {
        Some(target) => shape_infer::reshape(&input.shape, &target),
        None => match shape.shape.as_ref().and_then(Shape::dims) {
            // A 1D shape operand of static length `n` gives an output of rank `n`.
            Some([Dim::Fixed(n)]) => Shape::from_dims(vec![Dim::Unknown; *n as usize]),
            _ => Shape::unknown(),
        },
    };
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        "Reshape",
        &[Operand::from(input), shape],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds a `Reshape` node and creates an `INT64` initializer for the target shape.
pub fn reshape_to(
    graph: &mut OnnxGraph,
    input: Value,
    dims: &[i64],
    output_name: &str,
) -> Result<Value> {
    let shape_name = graph.unique_name("reshape_shape");
    graph.add_initializer(TensorData::vec_i64(shape_name.clone(), dims)?);
    reshape(graph, input, shape_name, output_name)
}

/// Adds a `Flatten` node.
pub fn flatten(graph: &mut OnnxGraph, input: Value, axis: i64, output_name: &str) -> Result<Value> {
    let output = Value::new(
        output_name,
        input.elem_type,
        shape_infer::flatten(&input.shape, axis),
    );
    let node_name = graph.unique_name("flatten");
    let node = Node::new(
        node_name,
        "Flatten",
        vec![input.name],
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("axis", axis));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Slice` node using existing starts, ends, axes, and steps operands.
pub fn slice<S, E, A, T>(
    graph: &mut OnnxGraph,
    data: Value,
    starts: S,
    ends: E,
    axes: Option<A>,
    steps: Option<T>,
    output_name: &str,
) -> Result<Value>
where
    S: Into<Operand>,
    E: Into<Operand>,
    A: Into<Operand>,
    T: Into<Operand>,
{
    let elem_type = data.elem_type;
    let data_shape = data.shape.clone();
    let (starts, ends) = (starts.into(), ends.into());
    let axes = axes.map(Into::into);
    let steps = steps.map(Into::into);
    let lookup = |operand: &Option<Operand>| match operand {
        None => Some(None),
        Some(operand) => initializer_i64(graph, &operand.name).map(Some),
    };
    let out_shape = match (
        initializer_i64(graph, &starts.name),
        initializer_i64(graph, &ends.name),
        lookup(&axes),
        lookup(&steps),
    ) {
        (Some(s), Some(e), Some(a), Some(t)) => {
            shape_infer::slice(&data_shape, &s, &e, a.as_deref(), t.as_deref())
        }
        // Dynamic parameters: rank is preserved, sizes are not known.
        _ => match shape_infer::known(&data_shape) {
            Some(dims) => Shape::from_dims(vec![Dim::Unknown; dims.len()]),
            None => Shape::unknown(),
        },
    };

    let mut inputs = vec![Operand::from(data), starts, ends];
    if let Some(axes) = axes {
        inputs.push(axes);
    }
    if let Some(steps) = steps {
        if inputs.len() == 3 {
            inputs.push(Operand::named(""));
        }
        inputs.push(steps);
    }

    let output = Value::new(output_name, elem_type, out_shape);
    add_plain_node(graph, "Slice", &inputs, &output, Vec::new());
    Ok(output)
}

/// Adds a `Slice` node and creates `INT64` initializers for static slice parameters.
pub fn slice_i64(
    graph: &mut OnnxGraph,
    data: Value,
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
    output_name: &str,
) -> Result<Value> {
    let starts_name = graph.unique_name("slice_starts");
    let ends_name = graph.unique_name("slice_ends");
    graph.add_initializer(TensorData::vec_i64(starts_name.clone(), starts)?);
    graph.add_initializer(TensorData::vec_i64(ends_name.clone(), ends)?);

    let axes_name = axes
        .map(|values| {
            let name = graph.unique_name("slice_axes");
            graph.add_initializer(TensorData::vec_i64(name.clone(), values)?);
            Ok::<_, Error>(name)
        })
        .transpose()?;
    let steps_name = steps
        .map(|values| {
            let name = graph.unique_name("slice_steps");
            graph.add_initializer(TensorData::vec_i64(name.clone(), values)?);
            Ok::<_, Error>(name)
        })
        .transpose()?;

    slice(
        graph,
        data,
        starts_name,
        ends_name,
        axes_name,
        steps_name,
        output_name,
    )
}

/// Adds a `Concat` node.
pub fn concat(
    graph: &mut OnnxGraph,
    inputs: &[Value],
    axis: i64,
    output_name: &str,
) -> Result<Value> {
    let first = inputs
        .first()
        .ok_or_else(|| Error::InvalidGraph("Concat requires at least one input".to_string()))?;
    let shapes = inputs.iter().map(|value| &value.shape).collect::<Vec<_>>();
    let output = Value::new(
        output_name,
        first.elem_type,
        shape_infer::concat(&shapes, axis),
    );
    let node_name = graph.unique_name("concat");
    let node_inputs = inputs
        .iter()
        .map(|value| value.name.clone())
        .collect::<Vec<_>>();
    let node = Node::new(node_name, "Concat", node_inputs, vec![output.name.clone()])
        .with_attr(Attribute::int("axis", axis));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Transpose` node.
pub fn transpose(
    graph: &mut OnnxGraph,
    input: Value,
    perm: &[i64],
    output_name: &str,
) -> Result<Value> {
    let output = Value::new(
        output_name,
        input.elem_type,
        shape_infer::transpose(&input.shape, perm),
    );
    let node_name = graph.unique_name("transpose");
    let node = Node::new(
        node_name,
        "Transpose",
        vec![input.name],
        vec![output.name.clone()],
    )
    .with_attr(Attribute::ints("perm", perm.to_vec()));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Squeeze` node using opset-13+ axes input.
pub fn squeeze<A>(graph: &mut OnnxGraph, input: Value, axes: A, output_name: &str) -> Result<Value>
where
    A: Into<Operand>,
{
    let axes = axes.into();
    let out_shape = match initializer_i64(graph, &axes.name) {
        Some(axes) => shape_infer::squeeze(&input.shape, Some(&axes)),
        None => Shape::unknown(),
    };
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        "Squeeze",
        &[Operand::from(input), axes],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds a `Squeeze` node and creates an `INT64` initializer for static axes.
pub fn squeeze_axes(
    graph: &mut OnnxGraph,
    input: Value,
    axes: &[i64],
    output_name: &str,
) -> Result<Value> {
    let axes_name = graph.unique_name("squeeze_axes");
    graph.add_initializer(TensorData::vec_i64(axes_name.clone(), axes)?);
    squeeze(graph, input, axes_name, output_name)
}

/// Adds an `Unsqueeze` node using opset-13+ axes input.
pub fn unsqueeze<A>(
    graph: &mut OnnxGraph,
    input: Value,
    axes: A,
    output_name: &str,
) -> Result<Value>
where
    A: Into<Operand>,
{
    let axes = axes.into();
    let out_shape = match initializer_i64(graph, &axes.name) {
        Some(axes) => shape_infer::unsqueeze(&input.shape, &axes),
        None => Shape::unknown(),
    };
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        "Unsqueeze",
        &[Operand::from(input), axes],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Adds an `Unsqueeze` node and creates an `INT64` initializer for static axes.
pub fn unsqueeze_axes(
    graph: &mut OnnxGraph,
    input: Value,
    axes: &[i64],
    output_name: &str,
) -> Result<Value> {
    let axes_name = graph.unique_name("unsqueeze_axes");
    graph.add_initializer(TensorData::vec_i64(axes_name.clone(), axes)?);
    unsqueeze(graph, input, axes_name, output_name)
}

/// Adds a `Gather` node.
pub fn gather<D, I>(
    graph: &mut OnnxGraph,
    data: D,
    indices: I,
    axis: i64,
    output_name: &str,
) -> Result<Value>
where
    D: Into<Operand>,
    I: Into<Operand>,
{
    let data = data.into();
    let indices = indices.into();
    let elem_type = data
        .elem_type
        .or_else(|| initializer_elem_type(graph, &data.name))
        .unwrap_or(TensorElementType::Float32);
    let out_shape = shape_infer::gather(
        operand_shape(graph, &data).as_deref(),
        operand_shape(graph, &indices).as_deref(),
        axis,
    );
    let output = Value::new(output_name, elem_type, out_shape);
    let node_name = graph.unique_name("gather");
    let node = Node::new(
        node_name,
        "Gather",
        vec![data.name, indices.name],
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("axis", axis));
    graph.add_node(node);
    Ok(output)
}

/// Adds a `ReduceSum` node using an optional axes operand.
pub fn reduce_sum(
    graph: &mut OnnxGraph,
    input: Value,
    axes: Option<Operand>,
    keepdims: bool,
    output_name: &str,
) -> Result<Value> {
    reduce_like(graph, "ReduceSum", input, axes, keepdims, output_name)
}

/// Adds a `ReduceSum` node and creates an `INT64` initializer for static axes.
pub fn reduce_sum_axes(
    graph: &mut OnnxGraph,
    input: Value,
    axes: &[i64],
    keepdims: bool,
    output_name: &str,
) -> Result<Value> {
    let axes_name = graph.unique_name("reduce_sum_axes");
    graph.add_initializer(TensorData::vec_i64(axes_name.clone(), axes)?);
    reduce_sum(
        graph,
        input,
        Some(Operand::named(axes_name)),
        keepdims,
        output_name,
    )
}

/// Adds a `ReduceMean` node using an optional axes operand.
pub fn reduce_mean(
    graph: &mut OnnxGraph,
    input: Value,
    axes: Option<Operand>,
    keepdims: bool,
    output_name: &str,
) -> Result<Value> {
    reduce_like(graph, "ReduceMean", input, axes, keepdims, output_name)
}

/// Adds a `ReduceMean` node and creates an `INT64` initializer for static axes.
pub fn reduce_mean_axes(
    graph: &mut OnnxGraph,
    input: Value,
    axes: &[i64],
    keepdims: bool,
    output_name: &str,
) -> Result<Value> {
    let axes_name = graph.unique_name("reduce_mean_axes");
    graph.add_initializer(TensorData::vec_i64(axes_name.clone(), axes)?);
    reduce_mean(
        graph,
        input,
        Some(Operand::named(axes_name)),
        keepdims,
        output_name,
    )
}

/// Adds a `LayerNormalization` node.
pub fn layer_normalization<S, B>(
    graph: &mut OnnxGraph,
    input: Value,
    scale: S,
    bias: Option<B>,
    axis: i64,
    epsilon: f32,
    output_name: &str,
) -> Result<Value>
where
    S: Into<Operand>,
    B: Into<Operand>,
{
    let output = Value::new(output_name, input.elem_type, input.shape.clone());
    let mut inputs = vec![Operand::from(input), scale.into()];
    if let Some(bias) = bias {
        inputs.push(bias.into());
    }
    add_plain_node(
        graph,
        "LayerNormalization",
        &inputs,
        &output,
        vec![
            Attribute::int("axis", axis),
            Attribute::float("epsilon", epsilon),
        ],
    );
    Ok(output)
}

/// Attributes for [`conv1d_with_options`], mirroring Candle's `Conv1dConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1dOptions {
    /// Padding at the beginning and end of the spatial axis (ONNX `pads`).
    pub pads: [i64; 2],
    /// Stride (ONNX `strides`).
    pub stride: i64,
    /// Dilation (ONNX `dilations`).
    pub dilation: i64,
    /// Number of groups (ONNX `group`).
    pub groups: i64,
}

impl Default for Conv1dOptions {
    fn default() -> Self {
        Self {
            pads: [0, 0],
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

impl Conv1dOptions {
    /// Options equivalent to Candle's `Conv1dConfig { padding, stride, dilation, groups }`,
    /// which pads both sides symmetrically.
    pub fn from_candle(padding: usize, stride: usize, dilation: usize, groups: usize) -> Self {
        Self {
            pads: [padding as i64, padding as i64],
            stride: stride as i64,
            dilation: dilation as i64,
            groups: groups as i64,
        }
    }
}

/// Adds a `Conv` node for 1D convolutions (input `[batch, channels, length]`, weight
/// `[out_channels, in_channels / groups, kernel]`, Candle's `Conv1d` layout).
pub fn conv1d(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    pads: [i64; 2],
    strides: [i64; 1],
    output_name: &str,
) -> Result<Value> {
    let options = Conv1dOptions {
        pads,
        stride: strides[0],
        ..Conv1dOptions::default()
    };
    conv1d_with_options(graph, input, weight, bias, options, output_name)
}

/// Adds a `Conv` node for 1D convolutions with dilation and groups support.
pub fn conv1d_with_options(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    options: Conv1dOptions,
    output_name: &str,
) -> Result<Value> {
    if !graph.has_initializer(weight) {
        return Err(Error::MissingTensor(weight.to_string()));
    }
    if let Some(bias) = bias {
        if !graph.has_initializer(bias) {
            return Err(Error::MissingTensor(bias.to_string()));
        }
    }
    let out_shape = shape_infer::conv1d(
        &input.shape,
        &initializer_dims(graph, weight).unwrap_or_default(),
        options.pads,
        options.stride,
        options.dilation,
    );
    let mut inputs = vec![input.name.clone(), weight.to_string()];
    if let Some(bias) = bias {
        inputs.push(bias.to_string());
    }
    let output = Value::new(output_name, input.elem_type, out_shape);
    let node_name = graph.unique_name("conv");
    let mut node = Node::new(node_name, "Conv", inputs, vec![output.name.clone()])
        .with_attr(Attribute::ints("pads", options.pads.to_vec()))
        .with_attr(Attribute::ints("strides", vec![options.stride]));
    if options.dilation != 1 {
        node = node.with_attr(Attribute::ints("dilations", vec![options.dilation]));
    }
    if options.groups != 1 {
        node = node.with_attr(Attribute::int("group", options.groups));
    }
    graph.add_node(node);
    Ok(output)
}

/// Attributes for [`conv2d`], mirroring Candle's `Conv2dConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dOptions {
    /// ONNX `pads`: `[top, left, bottom, right]`.
    pub pads: [i64; 4],
    /// `[stride_h, stride_w]`.
    pub strides: [i64; 2],
    /// `[dilation_h, dilation_w]`.
    pub dilations: [i64; 2],
    /// Number of groups (ONNX `group`).
    pub groups: i64,
}

impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
            groups: 1,
        }
    }
}

impl Conv2dOptions {
    /// Options equivalent to Candle's `Conv2dConfig { padding, stride, dilation, groups }`,
    /// which uses the same value for both spatial axes and pads all sides symmetrically.
    pub fn from_candle(padding: usize, stride: usize, dilation: usize, groups: usize) -> Self {
        let (p, s, d) = (padding as i64, stride as i64, dilation as i64);
        Self {
            pads: [p; 4],
            strides: [s; 2],
            dilations: [d; 2],
            groups: groups as i64,
        }
    }
}

/// Adds a `Conv` node for 2D convolutions, matching `candle_nn::Conv2d`.
///
/// `input` is `[batch, channels, height, width]`; `weight` is an initializer of shape
/// `[out_channels, in_channels / groups, kernel_h, kernel_w]`.
pub fn conv2d(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    options: Conv2dOptions,
    output_name: &str,
) -> Result<Value> {
    if !graph.has_initializer(weight) {
        return Err(Error::MissingTensor(weight.to_string()));
    }
    if let Some(bias) = bias {
        if !graph.has_initializer(bias) {
            return Err(Error::MissingTensor(bias.to_string()));
        }
    }
    let weight_dims = initializer_dims(graph, weight).unwrap_or_default();
    let [out_channels, _, kh, kw] = weight_dims[..] else {
        return Err(Error::InvalidGraph(format!(
            "conv2d weight {weight} must be 4D, got {weight_dims:?}"
        )));
    };
    let out_shape = shape_infer::sliding_window(
        &input.shape,
        Some(Dim::Fixed(out_channels)),
        &[kh, kw],
        &options.pads,
        &options.strides,
        &options.dilations,
    );
    let mut inputs = vec![Operand::from(&input), Operand::named(weight)];
    if let Some(bias) = bias {
        inputs.push(Operand::named(bias));
    }
    let mut attrs = vec![
        Attribute::ints("pads", options.pads.to_vec()),
        Attribute::ints("strides", options.strides.to_vec()),
        Attribute::ints("dilations", options.dilations.to_vec()),
    ];
    if options.groups != 1 {
        attrs.push(Attribute::int("group", options.groups));
    }
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(graph, "Conv", &inputs, &output, attrs);
    Ok(output)
}

/// Adds a `MaxPool` node over `[batch, channels, height, width]` without padding, matching
/// `Tensor::max_pool2d_with_stride(kernel, stride)`.
pub fn max_pool2d(
    graph: &mut OnnxGraph,
    input: Value,
    kernel: [i64; 2],
    strides: [i64; 2],
    output_name: &str,
) -> Result<Value> {
    pool2d(graph, "MaxPool", input, kernel, strides, output_name)
}

/// Adds an `AveragePool` node over `[batch, channels, height, width]` without padding, matching
/// `Tensor::avg_pool2d_with_stride(kernel, stride)`.
pub fn avg_pool2d(
    graph: &mut OnnxGraph,
    input: Value,
    kernel: [i64; 2],
    strides: [i64; 2],
    output_name: &str,
) -> Result<Value> {
    pool2d(graph, "AveragePool", input, kernel, strides, output_name)
}

fn pool2d(
    graph: &mut OnnxGraph,
    op_type: &str,
    input: Value,
    kernel: [i64; 2],
    strides: [i64; 2],
    output_name: &str,
) -> Result<Value> {
    if kernel.iter().chain(&strides).any(|&v| v <= 0) {
        return Err(Error::InvalidGraph(format!(
            "{op_type} kernel {kernel:?} and strides {strides:?} must be positive"
        )));
    }
    let out_shape =
        shape_infer::sliding_window(&input.shape, None, &kernel, &[0; 4], &strides, &[1, 1]);
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        op_type,
        &[Operand::from(input)],
        &output,
        vec![
            Attribute::ints("kernel_shape", kernel.to_vec()),
            Attribute::ints("strides", strides.to_vec()),
        ],
    );
    Ok(output)
}

/// Adds a `GlobalAveragePool` node: the mean over every spatial axis, keeping them as size 1
/// (e.g. `x.mean_keepdim(D::Minus1)?.mean_keepdim(D::Minus2)` for `[n, c, h, w]`).
pub fn global_avg_pool(graph: &mut OnnxGraph, input: Value, output_name: &str) -> Result<Value> {
    let out_shape = match shape_infer::known(&input.shape) {
        Some([n, c, rest @ ..]) => Shape::from_dims(
            [n.clone(), c.clone()]
                .into_iter()
                .chain(rest.iter().map(|_| Dim::Fixed(1)))
                .collect::<Vec<_>>(),
        ),
        _ => Shape::unknown(),
    };
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(
        graph,
        "GlobalAveragePool",
        &[Operand::from(input)],
        &output,
        Vec::new(),
    );
    Ok(output)
}

/// Attributes for [`conv_transpose1d`] / [`conv_transpose2d`], mirroring Candle's
/// `ConvTranspose{1,2}dConfig`. Each field holds one value per spatial axis (`N = 1` or `2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvTransposeOptions<const N: usize> {
    /// Padding removed from both ends of each spatial axis (Candle `padding`).
    pub padding: [i64; N],
    /// Extra size added to one side of each output axis (Candle `output_padding`).
    pub output_padding: [i64; N],
    /// Strides.
    pub strides: [i64; N],
    /// Dilations.
    pub dilations: [i64; N],
    /// Number of groups (ONNX `group`).
    pub groups: i64,
}

impl<const N: usize> Default for ConvTransposeOptions<N> {
    fn default() -> Self {
        Self {
            padding: [0; N],
            output_padding: [0; N],
            strides: [1; N],
            dilations: [1; N],
            groups: 1,
        }
    }
}

impl<const N: usize> ConvTransposeOptions<N> {
    /// Options equivalent to Candle's `ConvTranspose{1,2}dConfig`, which uses one value for
    /// every spatial axis. Candle's `ConvTranspose2d` has no groups; pass `1`.
    pub fn from_candle(
        padding: usize,
        output_padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Self {
        Self {
            padding: [padding as i64; N],
            output_padding: [output_padding as i64; N],
            strides: [stride as i64; N],
            dilations: [dilation as i64; N],
            groups: groups as i64,
        }
    }
}

/// Adds a 1D `ConvTranspose` node, matching `candle_nn::ConvTranspose1d`.
///
/// `weight` is an initializer `[in_channels, out_channels / groups, kernel]` (Candle's layout,
/// which is also ONNX's).
pub fn conv_transpose1d(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    options: ConvTransposeOptions<1>,
    output_name: &str,
) -> Result<Value> {
    conv_transpose_nd(graph, input, weight, bias, &options, output_name)
}

/// Adds a 2D `ConvTranspose` node, matching `candle_nn::ConvTranspose2d`.
///
/// `weight` is an initializer `[in_channels, out_channels / groups, kernel_h, kernel_w]`.
pub fn conv_transpose2d(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    options: ConvTransposeOptions<2>,
    output_name: &str,
) -> Result<Value> {
    conv_transpose_nd(graph, input, weight, bias, &options, output_name)
}

fn conv_transpose_nd<const N: usize>(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    bias: Option<&str>,
    options: &ConvTransposeOptions<N>,
    output_name: &str,
) -> Result<Value> {
    for name in std::iter::once(weight).chain(bias) {
        if !graph.has_initializer(name) {
            return Err(Error::MissingTensor(name.to_string()));
        }
    }
    let weight_dims = initializer_dims(graph, weight).unwrap_or_default();
    if weight_dims.len() != N + 2 {
        return Err(Error::InvalidGraph(format!(
            "conv_transpose{N}d weight {weight} must be {}D, got {weight_dims:?}",
            N + 2
        )));
    }
    let pads = [options.padding, options.padding].concat();
    let out_shape = shape_infer::conv_transpose(
        &input.shape,
        Dim::Fixed(weight_dims[1] * options.groups),
        &weight_dims[2..],
        &pads,
        &options.strides,
        &options.dilations,
        &options.output_padding,
    );
    let mut inputs = vec![Operand::from(&input), Operand::named(weight)];
    if let Some(bias) = bias {
        inputs.push(Operand::named(bias));
    }
    let mut attrs = vec![
        Attribute::ints("pads", pads),
        Attribute::ints("strides", options.strides.to_vec()),
        Attribute::ints("dilations", options.dilations.to_vec()),
    ];
    if options.output_padding.iter().any(|&p| p != 0) {
        attrs.push(Attribute::ints(
            "output_padding",
            options.output_padding.to_vec(),
        ));
    }
    if options.groups != 1 {
        attrs.push(Attribute::int("group", options.groups));
    }
    let output = Value::new(output_name, input.elem_type, out_shape);
    add_plain_node(graph, "ConvTranspose", &inputs, &output, attrs);
    Ok(output)
}

/// Adds group normalization, matching `candle_nn::GroupNorm`: the channels of
/// `[batch, channels, *spatial]` are split into `num_groups` groups, each normalized to zero
/// mean and unit variance, then scaled and shifted per channel by `scale`/`bias`
/// (`[channels]` initializers).
///
/// This is decomposed into opset-18 primitives (`Reshape`, `ReduceMean`, ...) because opset-18
/// `GroupNormalization` takes per-group rather than per-channel scale and bias (fixed in
/// opset 21). `input` must have a known rank and a static channel count.
pub fn group_normalization(
    graph: &mut OnnxGraph,
    input: Value,
    num_groups: i64,
    scale: &str,
    bias: &str,
    epsilon: f32,
    output_name: &str,
) -> Result<Value> {
    let dims = shape_infer::known(&input.shape)
        .filter(|dims| dims.len() >= 2)
        .map(<[Dim]>::to_vec)
        .ok_or_else(|| {
            Error::InvalidGraph(format!(
                "group_normalization requires a known rank >= 2 on {}",
                input.name
            ))
        })?;
    let channels = match dims[1] {
        Dim::Fixed(c) if num_groups > 0 && c % num_groups == 0 => c,
        _ => {
            return Err(Error::InvalidGraph(format!(
                "group_normalization needs a static channel count divisible by {num_groups}"
            )))
        }
    };
    for name in [scale, bias] {
        if initializer_dims(graph, name).as_deref() != Some(&[channels][..]) {
            return Err(Error::InvalidGraph(format!(
                "group_normalization {name} must be a [{channels}] initializer"
            )));
        }
    }
    let static_dims = dims
        .iter()
        .map(|dim| match dim {
            Dim::Fixed(d) => Some(*d),
            _ => None,
        })
        .collect::<Option<Vec<_>>>();

    // [b, c, *spatial] -> [b, groups, c / groups * prod(spatial)].
    let batch = static_dims.as_ref().map_or(0, |d| d[0]);
    let grouped_name = graph.unique_name("group_norm_grouped");
    let grouped = reshape_to(
        graph,
        input.clone(),
        &[batch, num_groups, -1],
        &grouped_name,
    )?;
    let mean_name = graph.unique_name("group_norm_mean");
    let mean = reduce_mean_axes(graph, grouped.clone(), &[-1], true, &mean_name)?;
    let centered_name = graph.unique_name("group_norm_centered");
    let centered = sub(graph, grouped, mean, &centered_name)?;
    let sq_name = graph.unique_name("group_norm_sq");
    let sq = mul(graph, centered.clone(), centered.clone(), &sq_name)?;
    let var_name = graph.unique_name("group_norm_var");
    let var = reduce_mean_axes(graph, sq, &[-1], true, &var_name)?;
    let eps = scalar_f32_initializer(graph, "group_norm_eps", epsilon)?;
    let var_eps_name = graph.unique_name("group_norm_var_eps");
    let var_eps = add(graph, var, eps, &var_eps_name)?;
    let std_name = graph.unique_name("group_norm_std");
    let std = sqrt(graph, var_eps, &std_name)?;
    let normed_name = graph.unique_name("group_norm_normed");
    let normed = div(graph, centered, std, &normed_name)?;

    // Back to the input shape: static dims when known, otherwise the runtime `Shape`.
    let restored_name = graph.unique_name("group_norm_restored");
    let mut restored = match &static_dims {
        Some(target) => reshape_to(graph, normed, target, &restored_name)?,
        None => {
            let shape_name = graph.unique_name("group_norm_shape");
            let input_shape = shape(graph, input.clone(), &shape_name)?;
            reshape(graph, normed, input_shape, &restored_name)?
        }
    };
    restored.shape = input.shape.clone();

    // Per-channel affine: scale/bias reshaped to [c, 1, ..., 1] to broadcast over spatial axes.
    let mut affine_dims = vec![channels];
    affine_dims.extend(std::iter::repeat_n(1, dims.len() - 2));
    let mut affine = Vec::with_capacity(2);
    for (name, prefix) in [(scale, "group_norm_scale"), (bias, "group_norm_bias")] {
        let value = Value::new(
            name,
            input.elem_type,
            Shape::from_dims([Dim::Fixed(channels)]),
        );
        let out_name = graph.unique_name(prefix);
        affine.push(reshape_to(graph, value, &affine_dims, &out_name)?);
    }
    let [scale, bias]: [Value; 2] = affine.try_into().expect("scale and bias");
    let scaled_name = graph.unique_name("group_norm_scaled");
    let scaled = mul(graph, restored, scale, &scaled_name)?;
    let mut output = add(graph, scaled, bias, output_name)?;
    output.shape = input.shape;
    Ok(output)
}

/// Per-channel `[channels]` operands for [`batch_normalization`], usually initializers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchNormParams {
    /// `gamma` / candle `weight`.
    pub scale: Operand,
    /// `beta` / candle `bias`.
    pub bias: Operand,
    /// Running mean.
    pub mean: Operand,
    /// Running variance.
    pub var: Operand,
}

impl BatchNormParams {
    /// Groups the four per-channel operands.
    pub fn new(
        scale: impl Into<Operand>,
        bias: impl Into<Operand>,
        mean: impl Into<Operand>,
        var: impl Into<Operand>,
    ) -> Self {
        Self {
            scale: scale.into(),
            bias: bias.into(),
            mean: mean.into(),
            var: var.into(),
        }
    }
}

/// Adds an inference-mode `BatchNormalization` node, matching `candle_nn::BatchNorm` with
/// `forward_t(x, false)`: `(x - mean) / sqrt(var + epsilon) * scale + bias` over axis 1.
pub fn batch_normalization(
    graph: &mut OnnxGraph,
    input: Value,
    params: BatchNormParams,
    epsilon: f32,
    output_name: &str,
) -> Result<Value> {
    let output = Value::new(output_name, input.elem_type, input.shape.clone());
    add_plain_node(
        graph,
        "BatchNormalization",
        &[
            Operand::from(input),
            params.scale,
            params.bias,
            params.mean,
            params.var,
        ],
        &output,
        vec![Attribute::float("epsilon", epsilon)],
    );
    Ok(output)
}

/// ONNX recurrent (`LSTM` / `GRU`) parameters converted from Candle/PyTorch layout.
///
/// See [`lstm_params_from_ifgo`], [`lstm_params_bidirectional_from_ifgo`],
/// [`gru_params_from_rzn`] and [`gru_params_bidirectional_from_rzn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RnnParams {
    /// `W`: `[num_directions, gates * hidden, input]`, in ONNX gate order.
    pub w: TensorData,
    /// `R`: `[num_directions, gates * hidden, hidden]`, in ONNX gate order.
    pub r: TensorData,
    /// `B`: `[num_directions, 2 * gates * hidden]` (`Wb` then `Rb`), present if any bias was
    /// given.
    pub b: Option<TensorData>,
}

/// LSTM parameters; see [`RnnParams`].
pub type LstmParams = RnnParams;

/// GRU parameters; see [`RnnParams`].
pub type GruParams = RnnParams;

/// One direction of Candle/PyTorch recurrent weights, as flat row-major `f32` slices.
///
/// For an LSTM these are `weight_ih [4H, I]`, `weight_hh [4H, H]`, `bias_ih [4H]` and
/// `bias_hh [4H]`; for a GRU the leading dim is `3H`.
#[derive(Debug, Clone, Copy)]
pub struct RnnWeights<'a> {
    /// Input-to-hidden weights.
    pub weight_ih: &'a [f32],
    /// Hidden-to-hidden weights.
    pub weight_hh: &'a [f32],
    /// Input-to-hidden bias.
    pub bias_ih: Option<&'a [f32]>,
    /// Hidden-to-hidden bias.
    pub bias_hh: Option<&'a [f32]>,
}

/// Converts single-direction Candle/PyTorch LSTM weights to ONNX `LSTM` inputs.
///
/// Candle's `candle_nn::LSTM` (like PyTorch) stores `weight_ih [4H, I]`, `weight_hh [4H, H]`,
/// `bias_ih [4H]`, `bias_hh [4H]` with gates ordered `i, f, g, o`. ONNX `LSTM` expects an
/// extra leading `num_directions` axis and gates ordered `i, o, f, c`. Tensors are named
/// `{prefix}.W`, `{prefix}.R` and `{prefix}.B`; add them with [`OnnxGraph::add_initializer`] and
/// pass the names to [`lstm`]. A missing bias half is filled with zeros.
pub fn lstm_params_from_ifgo(
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    weight_ih: &[f32],
    weight_hh: &[f32],
    bias_ih: Option<&[f32]>,
    bias_hh: Option<&[f32]>,
) -> Result<LstmParams> {
    let weights = RnnWeights {
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
    };
    rnn_params(
        "LSTM",
        prefix,
        input_size,
        hidden_size,
        &LSTM_GATES,
        &[weights],
    )
}

/// Converts a bidirectional Candle/PyTorch LSTM (two single-direction LSTMs, the second run
/// over the reversed sequence, like PyTorch's `*_reverse` weights) to ONNX `LSTM` inputs with
/// `num_directions = 2`. Use with `direction = Some("bidirectional")` in [`lstm`].
pub fn lstm_params_bidirectional_from_ifgo(
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    forward: RnnWeights<'_>,
    backward: RnnWeights<'_>,
) -> Result<LstmParams> {
    rnn_params(
        "LSTM",
        prefix,
        input_size,
        hidden_size,
        &LSTM_GATES,
        &[forward, backward],
    )
}

/// Converts single-direction Candle/PyTorch GRU weights to ONNX `GRU` inputs.
///
/// Candle's `candle_nn::GRU` (like PyTorch) orders gates `r, z, n`; ONNX `GRU` orders them
/// `z, r, h`. Tensors are named `{prefix}.W`, `{prefix}.R` and `{prefix}.B`. Use with [`gru`],
/// which sets `linear_before_reset = 1` to match Candle's formulation.
pub fn gru_params_from_rzn(
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    weights: RnnWeights<'_>,
) -> Result<GruParams> {
    rnn_params(
        "GRU",
        prefix,
        input_size,
        hidden_size,
        &GRU_GATES,
        &[weights],
    )
}

/// Bidirectional variant of [`gru_params_from_rzn`] (`num_directions = 2`).
pub fn gru_params_bidirectional_from_rzn(
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    forward: RnnWeights<'_>,
    backward: RnnWeights<'_>,
) -> Result<GruParams> {
    rnn_params(
        "GRU",
        prefix,
        input_size,
        hidden_size,
        &GRU_GATES,
        &[forward, backward],
    )
}

/// ONNX `i, o, f, c` taken from PyTorch `i, f, g, o`.
const LSTM_GATES: [usize; 4] = [0, 3, 1, 2];
/// ONNX `z, r, h` taken from PyTorch `r, z, n`.
const GRU_GATES: [usize; 3] = [1, 0, 2];

fn rnn_params(
    kind: &str,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    gate_order: &[usize],
    directions: &[RnnWeights<'_>],
) -> Result<RnnParams> {
    let (i, h, g, d) = (input_size, hidden_size, gate_order.len(), directions.len());
    let check = |name: &str, got: usize, want: usize| {
        if got == want {
            Ok(())
        } else {
            Err(Error::InvalidGraph(format!(
                "{kind} {name} has {got} elements, expected {want}"
            )))
        }
    };
    let reorder = |values: &[f32], block: usize| -> Vec<f32> {
        gate_order
            .iter()
            .flat_map(|&gate| values[gate * block..(gate + 1) * block].iter().copied())
            .collect()
    };

    let has_bias = directions
        .iter()
        .any(|dir| dir.bias_ih.is_some() || dir.bias_hh.is_some());
    let zeros = vec![0f32; g * h];
    let (mut w, mut r, mut b) = (Vec::new(), Vec::new(), Vec::new());
    for dir in directions {
        check("weight_ih", dir.weight_ih.len(), g * h * i)?;
        check("weight_hh", dir.weight_hh.len(), g * h * h)?;
        for bias in [dir.bias_ih, dir.bias_hh].into_iter().flatten() {
            check("bias", bias.len(), g * h)?;
        }
        w.extend(reorder(dir.weight_ih, h * i));
        r.extend(reorder(dir.weight_hh, h * h));
        if has_bias {
            b.extend(reorder(dir.bias_ih.unwrap_or(&zeros), h));
            b.extend(reorder(dir.bias_hh.unwrap_or(&zeros), h));
        }
    }

    let (d, gh) = (d as i64, (g * h) as i64);
    Ok(RnnParams {
        w: TensorData::from_f32(format!("{prefix}.W"), &[d, gh, i as i64], &w)?,
        r: TensorData::from_f32(format!("{prefix}.R"), &[d, gh, h as i64], &r)?,
        b: has_bias
            .then(|| TensorData::from_f32(format!("{prefix}.B"), &[d, 2 * gh], &b))
            .transpose()?,
    })
}

/// Adds an `LSTM` node.
///
/// This low-level helper expects ONNX-layout LSTM weights (gate order `i, o, f, c`). Use
/// [`lstm_params_from_ifgo`] to convert Candle/PyTorch `LSTM` weights. The returned value is the
/// ONNX `Y` output with shape `[seq, num_directions, batch, hidden]` (layout 0).
#[allow(clippy::too_many_arguments)]
pub fn lstm(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    recurrence_weight: &str,
    bias: Option<&str>,
    sequence_lens: Option<&str>,
    initial_h: Option<&str>,
    initial_c: Option<&str>,
    hidden_size: i64,
    direction: Option<&str>,
    output_name: &str,
) -> Result<Value> {
    for name in [
        Some(weight),
        Some(recurrence_weight),
        bias,
        sequence_lens,
        initial_h,
        initial_c,
    ]
    .into_iter()
    .flatten()
    {
        if !graph.has_initializer(name) {
            return Err(Error::MissingTensor(name.to_string()));
        }
    }

    let num_directions = if direction == Some("bidirectional") {
        2
    } else {
        1
    };
    let out_shape = shape_infer::lstm_y(&input.shape, num_directions, hidden_size);
    let elem_type = input.elem_type;
    let mut inputs = vec![
        input.name,
        weight.to_string(),
        recurrence_weight.to_string(),
        bias.unwrap_or("").to_string(),
        sequence_lens.unwrap_or("").to_string(),
        initial_h.unwrap_or("").to_string(),
        initial_c.unwrap_or("").to_string(),
    ];
    while inputs.last().is_some_and(|value| value.is_empty()) {
        inputs.pop();
    }

    let output = Value::new(output_name, elem_type, out_shape);
    let mut node = Node::new(
        graph.unique_name("lstm"),
        "LSTM",
        inputs,
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("hidden_size", hidden_size));
    if let Some(direction) = direction {
        node = node.with_attr(Attribute::string("direction", direction));
    }
    graph.add_node(node);
    Ok(output)
}

/// Adds a `GRU` node with `linear_before_reset = 1`, matching `candle_nn::GRU` (and PyTorch).
///
/// Expects ONNX-layout weights (gate order `z, r, h`); use [`gru_params_from_rzn`] to convert
/// Candle weights. Returns `Y` with shape `[seq, num_directions, batch, hidden]` (layout 0).
#[allow(clippy::too_many_arguments)]
pub fn gru(
    graph: &mut OnnxGraph,
    input: Value,
    weight: &str,
    recurrence_weight: &str,
    bias: Option<&str>,
    sequence_lens: Option<&str>,
    initial_h: Option<&str>,
    hidden_size: i64,
    direction: Option<&str>,
    output_name: &str,
) -> Result<Value> {
    for name in [
        Some(weight),
        Some(recurrence_weight),
        bias,
        sequence_lens,
        initial_h,
    ]
    .into_iter()
    .flatten()
    {
        if !graph.has_initializer(name) {
            return Err(Error::MissingTensor(name.to_string()));
        }
    }
    let num_directions = if direction == Some("bidirectional") {
        2
    } else {
        1
    };
    let out_shape = shape_infer::lstm_y(&input.shape, num_directions, hidden_size);
    let output = Value::new(output_name, input.elem_type, out_shape);
    let mut inputs = vec![
        input.name,
        weight.to_string(),
        recurrence_weight.to_string(),
        bias.unwrap_or("").to_string(),
        sequence_lens.unwrap_or("").to_string(),
        initial_h.unwrap_or("").to_string(),
    ];
    while inputs.last().is_some_and(|value| value.is_empty()) {
        inputs.pop();
    }
    let mut node = Node::new(
        graph.unique_name("gru"),
        "GRU",
        inputs,
        vec![output.name.clone()],
    )
    .with_attr(Attribute::int("hidden_size", hidden_size))
    .with_attr(Attribute::int("linear_before_reset", 1));
    if let Some(direction) = direction {
        node = node.with_attr(Attribute::string("direction", direction));
    }
    graph.add_node(node);
    Ok(output)
}

/// Adds a `Dropout` eval identity.
///
/// Exporters should call this for inference graphs. Training-mode dropout should not be exported
/// unless the deployment runtime explicitly needs stochastic training behavior.
pub fn dropout_eval_identity(_graph: &mut OnnxGraph, input: Value) -> Result<Value> {
    Ok(input)
}

fn unary_like(
    graph: &mut OnnxGraph,
    op_type: &str,
    input: Value,
    output_name: &str,
) -> Result<Value> {
    let output = Value::new(output_name, input.elem_type, input.shape.clone());
    add_plain_node(graph, op_type, &[Operand::from(input)], &output, Vec::new());
    Ok(output)
}

fn binary_like<L, R>(
    graph: &mut OnnxGraph,
    op_type: &str,
    lhs: L,
    rhs: R,
    output_name: &str,
) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    let lhs = lhs.into();
    let rhs = rhs.into();
    let elem_type = lhs
        .elem_type
        .or(rhs.elem_type)
        .unwrap_or(TensorElementType::Float32);
    let shape = match (operand_shape(graph, &lhs), operand_shape(graph, &rhs)) {
        (Some(l), Some(r)) => shape_infer::broadcast(&l, &r),
        _ => Shape::unknown(),
    };
    let output = Value::new(output_name, elem_type, shape);
    add_plain_node(graph, op_type, &[lhs, rhs], &output, Vec::new());
    Ok(output)
}

fn compare_like<L, R>(
    graph: &mut OnnxGraph,
    op_type: &str,
    lhs: L,
    rhs: R,
    output_name: &str,
) -> Result<Value>
where
    L: Into<Operand>,
    R: Into<Operand>,
{
    let mut output = binary_like(graph, op_type, lhs, rhs, output_name)?;
    output.elem_type = TensorElementType::Bool;
    Ok(output)
}

fn reduce_like(
    graph: &mut OnnxGraph,
    op_type: &str,
    input: Value,
    axes: Option<Operand>,
    keepdims: bool,
    output_name: &str,
) -> Result<Value> {
    let elem_type = input.elem_type;
    let out_shape = match &axes {
        None => shape_infer::reduce(&input.shape, None, keepdims),
        Some(axes) => match initializer_i64(graph, &axes.name) {
            Some(axes) => shape_infer::reduce(&input.shape, Some(&axes), keepdims),
            None => Shape::unknown(),
        },
    };
    let mut inputs = vec![Operand::from(input)];
    if let Some(axes) = axes {
        inputs.push(axes);
    }
    let output = Value::new(output_name, elem_type, out_shape);
    add_plain_node(
        graph,
        op_type,
        &inputs,
        &output,
        vec![Attribute::int("keepdims", if keepdims { 1 } else { 0 })],
    );
    Ok(output)
}

fn add_plain_node(
    graph: &mut OnnxGraph,
    op_type: &str,
    inputs: &[Operand],
    output: &Value,
    attributes: Vec<Attribute>,
) {
    let node_name = graph.unique_name(&op_type.to_ascii_lowercase());
    let node = Node::new(
        node_name,
        op_type,
        inputs
            .iter()
            .map(|operand| operand.name.clone())
            .collect::<Vec<_>>(),
        vec![output.name.clone()],
    );
    let node = attributes
        .into_iter()
        .fold(node, |node, attr| node.with_attr(attr));
    graph.add_node(node);
}

fn value_like(output_name: &str, operands: &[&Operand]) -> Value {
    let elem_type = operands
        .iter()
        .find_map(|operand| operand.elem_type)
        .unwrap_or(TensorElementType::Float32);
    let shape = operands
        .iter()
        .find_map(|operand| operand.shape.clone())
        .unwrap_or_else(Shape::unknown);
    Value::new(output_name, elem_type, shape)
}

/// Best-known dims of an operand: initializer dims (exact, may be rank 0) take priority, then
/// value metadata. `None` means the rank is unknown.
fn operand_shape(graph: &OnnxGraph, operand: &Operand) -> Option<Vec<Dim>> {
    if let Some(dims) = initializer_dims(graph, &operand.name) {
        return Some(dims.into_iter().map(Dim::Fixed).collect());
    }
    operand
        .shape
        .as_ref()
        .and_then(Shape::dims)
        .map(<[Dim]>::to_vec)
}

fn initializer_elem_type(graph: &OnnxGraph, name: &str) -> Option<TensorElementType> {
    graph
        .initializers()
        .iter()
        .find(|initializer| initializer.tensor.name == name)
        .map(|initializer| initializer.tensor.elem_type)
}

/// Values of an `INT64` initializer (for static axes/shape/slice operands).
fn initializer_i64(graph: &OnnxGraph, name: &str) -> Option<Vec<i64>> {
    graph
        .initializers()
        .iter()
        .find(|initializer| initializer.tensor.name == name)
        .filter(|initializer| initializer.tensor.elem_type == TensorElementType::Int64)
        .map(|initializer| {
            initializer
                .tensor
                .raw_data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| i64::from_le_bytes(*bytes))
                .collect()
        })
}

fn scalar_f32_initializer(graph: &mut OnnxGraph, prefix: &str, value: f32) -> Result<String> {
    let name = graph.unique_name(prefix);
    graph.add_initializer(TensorData::scalar_f32(name.clone(), value)?);
    Ok(name)
}
