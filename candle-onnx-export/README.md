# candle-onnx-export

`candle-onnx-export` provides explicit ONNX export building blocks for
[Hugging Face Candle](https://github.com/huggingface/candle) models.

The API is intentionally explicit. It does not trace arbitrary Rust `forward`
methods. Instead, model and layer authors describe the equivalent ONNX graph
with the graph builder or by implementing the `ToOnnx` trait.

This design matches how Candle models are normally written: the model remains
plain Rust, while export support is added where the model author has access to
the relevant weights, shapes, and control-flow decisions.

## What It Supports

- ONNX `ModelProto` writing using a small built-in `prost` schema subset (see
  [Protobuf schema](#protobuf-schema)).
- Embedded weights: one `model.onnx` file.
- External weights: `model.onnx` plus a sidecar such as `model.onnx.data`.
- Extra ONNX opset imports for non-default operator domains. The default opset
  is 18; helpers that need newer operators (e.g. `attention`, opset 24) raise
  it automatically.
- A typed graph builder with model inputs, outputs, value metadata,
  initializers, tensor-valued attributes, and raw node insertion. `Shape`
  distinguishes scalars (`Shape::scalar()`, rank 0) from unknown rank
  (`Shape::unknown()`, written without a shape annotation).
- Op helpers that also track output shape metadata (rank plus static or
  symbolic dims), so exported graph outputs are annotated the way
  `onnx.checker` requires. See [Op coverage](#op-coverage).
- Candle tensor-to-initializer conversion (f32, f64, f16, bf16, i64, u32, u8)
  behind the default `candle` feature (see [Candle versions](#candle-versions)).
- A `ToOnnx` trait for adding export implementations beside model/layer code.

## Op coverage

Every helper below except `dropout_eval_identity` (which emits no node) is
exercised by the numerical parity suite (`tests/parity`), directly or through
its `*_axes`/`*_to`/`*_i64` convenience wrapper. The candle reference and the
exported graph run in ONNX Runtime must agree, and every exported model must
pass `onnx.checker` (`full_check=True`).

| Helper(s) | ONNX op(s) | Candle equivalent |
|---|---|---|
| `linear` | `Gemm(transB=1)` for rank-2 input; `MatMul` + `Add` for rank >= 3 | `candle_nn::Linear` |
| `linear_matmul` | `Transpose(W)` + `MatMul` (+ `Add`) | `candle_nn::Linear` |
| `matmul` | `MatMul` | `Tensor::matmul` (batched, broadcasting) |
| `add`, `sub`, `mul`, `div`, `pow` | `Add`, `Sub`, `Mul`, `Div`, `Pow` | `broadcast_*` ops |
| `relu`, `sigmoid`, `tanh`, `sqrt`, `exp`, `log`, `neg`, `erf` | same | same |
| `gelu` / `gelu_erf` | decomposed `0.5·x·(1 + erf(x/√2))` | `Tensor::gelu_erf` |
| `gelu_tanh` | decomposed tanh approximation | `Tensor::gelu` |
| `silu` | `x · Sigmoid(x)` | `Tensor::silu` |
| `prelu` | `PRelu` | `candle_nn::PReLU` |
| `softmax` | `Softmax` (opset >= 13 per-axis semantics) | `candle_nn::ops::softmax*` |
| `layer_normalization` | `LayerNormalization` | `candle_nn::LayerNorm` |
| `rms_normalization` | decomposed (opset 18 primitives) | `candle_nn::RmsNorm` |
| `attention` + `AttentionOptions` | `Attention` (opset 24): MHA, GQA, causal, additive mask | scaled dot-product attention |
| `conv1d`, `conv1d_with_options` | `Conv` (1D: padding, stride, dilation, groups) | `candle_nn::Conv1d` |
| `conv2d` + `Conv2dOptions` | `Conv` (2D: padding, stride, dilation, groups) | `candle_nn::Conv2d` |
| `conv_transpose1d`, `conv_transpose2d` + `ConvTransposeOptions` | `ConvTranspose` (padding, output padding, stride, dilation, groups) | `candle_nn::ConvTranspose1d` / `ConvTranspose2d` |
| `group_normalization` | decomposed (opset 18 primitives) | `candle_nn::GroupNorm` |
| `max_pool2d`, `avg_pool2d` | `MaxPool`, `AveragePool` (no padding) | `max_pool2d_with_stride`, `avg_pool2d_with_stride` |
| `global_avg_pool` | `GlobalAveragePool` | `mean_keepdim` over spatial axes |
| `batch_normalization` + `BatchNormParams` | `BatchNormalization` (inference) | `candle_nn::BatchNorm::forward_t(x, false)` |
| `lstm` + `lstm_params_from_ifgo` / `lstm_params_bidirectional_from_ifgo` | `LSTM` (forward or bidirectional) | `candle_nn::LSTM` (bidirectional = forward + `_reverse` LSTM on the flipped sequence) |
| `gru` + `gru_params_from_rzn` / `gru_params_bidirectional_from_rzn` | `GRU` (`linear_before_reset=1`) | `candle_nn::GRU` |
| `reduce_sum[_axes]`, `reduce_mean[_axes]` | `ReduceSum`, `ReduceMean` (axes as input, opset 18) | `sum[_keepdim]`, `mean[_keepdim]` |
| `reshape[_to]`, `flatten`, `transpose` | `Reshape`, `Flatten`, `Transpose` | `reshape`, `permute` |
| `slice[_i64]` | `Slice` (negative indices, steps) | `narrow`, strided `index_select` |
| `concat`, `squeeze[_axes]`, `unsqueeze[_axes]` | `Concat`, `Squeeze`, `Unsqueeze` | `cat`, `squeeze`, `unsqueeze` |
| `gather` | `Gather` | `candle_nn::Embedding`, `index_select` |
| `cast`, `shape`, `constant` | `Cast`, `Shape`, `Constant` | `to_dtype`, `dims` |
| `equal`, `less[_or_equal]`, `greater[_or_equal]`, `not` | `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual`, `Not` (`BOOL` output) | `broadcast_eq`/`lt`/`le`/`gt`/`ge`/`ne` |
| `where_cond` | `Where` | `Tensor::where_cond` (masked fill) |
| `expand` / `expand_to` | `Expand` | `broadcast_as` |
| `trilu` | `Trilu` | `Tensor::tril2` / `triu2` masks |
| `range` / `range_i64` | `Range` | `Tensor::arange_step` |
| `rope` / `rope_interleaved` | decomposed (`Slice`, `Mul`, `Concat`) | `candle_nn::rotary_emb::rope` / `rope_i` |
| `dropout_eval_identity` | (no node) | inference-mode dropout |

Anything else can be emitted with `OnnxGraph::add_node(Node::new(...))`.

### Known gaps

Not covered by helpers yet, roughly in order of how often transformer and CNN
exports need them:

- Transformers: a SwiGLU helper (compose `silu` + `mul` today), the
  `[batch, seq, heads, dim]` RoPE layout (`rope_thd`), `ConstantOfShape`,
  `Max`/`Min`/`Clip`, `ReduceMax`, `Split`, `LogSoftmax`, and KV-cache
  input/output conventions.
- CNNs: padded pooling, `Resize`, `Pad`. (Instance norm is
  `group_normalization` with one group per channel.)
- Recurrent: multi-layer stacks (chain single-layer helpers), initial
  states for `GRU`/`LSTM` from candle state tensors, and `Y_h`/`Y_c` outputs.

### Non-goals

- Tracing or automatically exporting arbitrary Rust `forward` code.
- Control flow (`If`, `Loop`, `Scan`) and subgraphs.
- Quantized export (`QuantizeLinear`/`DequantizeLinear`, QDQ, `QLinear*`).
- Training graphs.

## Scope

This crate covers the reusable export layer:

- ONNX protobuf/model writing
- graph construction
- common ONNX operators
- embedded and external initializer storage
- Candle tensor conversion
- the `ToOnnx` trait and export context

Model-specific exporters still live best beside the model definitions. That is
where code has access to private fields, checkpoint naming conventions, dynamic
shape decisions, and architecture-specific behavior.

## Candle versions

Only `candle_onnx_export::candle::tensor_to_initializer` depends on
`candle-core`. The graph builder, op helpers, `ToOnnx`, and protobuf writer do
not depend on candle at all.

- If your project uses the same candle release as this crate, keep the default
  `candle` feature and convert tensors with `tensor_to_initializer`.
- If your project is pinned to a different candle release, disable default
  features so a second `candle-core` is not compiled into your tree, and build
  initializers from host data instead:

  ```toml
  candle-onnx-export = { version = "0.11", default-features = false }
  ```

  ```rust,ignore
  let values = tensor.flatten_all()?.to_vec1::<f32>()?; // your candle version
  let dims: Vec<i64> = tensor.dims().iter().map(|&d| d as i64).collect();
  graph.add_initializer(TensorData::from_f32("layer.weight", &dims, &values)?);
  ```

## Building

```bash
cargo build
```

## Testing

```bash
cargo test
```

The default run builds and serializes every graph. Structural tests in
`tests/onnx_build.rs` decode the protobuf again and check initializers, opsets
and shape annotations, and doctests run too.

### Numerical parity

`tests/parity` compares a candle CPU forward pass with the exported graph on
opt-in backends:

```bash
# ONNX Runtime via the `ort` crate (downloads prebuilt ORT binaries at build time)
cargo test --features ort-parity --test parity

# candle-onnx: re-decode with the full ONNX schema (byte-identical re-encode required),
# then evaluate with candle_onnx::simple_eval. Needs `protoc`.
cargo test --features candle-onnx-roundtrip --test parity
```

Tolerances are bit-exact for data movement, `atol=1e-5, rtol=1e-4` for most f32
graphs, and `1e-4/1e-3` for LSTM, GRU and the transformer block. Graphs that
candle-onnx cannot evaluate correctly yet, even though ONNX Runtime and
`onnx.checker` accept them, are listed with reasons in
`CANDLE_ONNX_KNOWN_ISSUES` in `tests/parity/harness.rs`.

### onnx.checker

```bash
CANDLE_ONNX_EXPORT_DUMP_DIR=target/onnx-models cargo test --features ort-parity --test parity
uv run --with onnx scripts/check_models.py target/onnx-models   # or: pip install onnx
```

CI (`.github/workflows/candle-onnx-export.yml`) runs all of the above.

## Protobuf schema

The crate writes ONNX with a small hand-written `prost` subset of `onnx.proto`
(`src/proto.rs`) instead of generating code from candle-onnx's
`onnx.proto3`. The reasons:

- No `protoc`/`prost-build` at build time. candle-onnx needs `protoc`, which is
  a common installation problem and unnecessary for a write-only exporter.
- The subset only covers what export needs: model, graph, node, attribute,
  tensor, value info, external data and opset imports. It is small enough to
  review.
- Field numbers and types match upstream ONNX. The `candle-onnx-roundtrip`
  parity backend decodes every exported model with the full generated schema
  and requires a byte-identical re-encode, so nothing is dropped or
  reinterpreted.

If a shared schema crate is ever split out of candle-onnx (for example with
pre-generated code so neither crate needs `protoc`), this module can be
replaced by it without API changes. `proto` is `#[doc(hidden)]` for that
reason.

## Simple Example

Create an embedded-weight ONNX model:

```bash
cargo run --example simple_mlp
```

Create an ONNX model with external weight data:

```bash
cargo run --example simple_mlp -- simple_mlp.onnx --external
```

This produces:

```text
simple_mlp.onnx
simple_mlp.onnx.data
```

Validate the generated ONNX examples with the ONNX checker and a small ONNX
Runtime smoke test:

```bash
python -m pip install onnx onnxruntime

python -c "import onnx; onnx.checker.check_model('simple_mlp.onnx', full_check=True); print('simple_mlp OK')"

python -c "import onnx; onnx.checker.check_model('to_onnx_trait.onnx', full_check=True); print('to_onnx_trait OK')"

python -c "import numpy as np, onnxruntime as ort; s = ort.InferenceSession('simple_mlp.onnx'); x = np.ones((2, 4), dtype=np.float32); print(s.run(None, {s.get_inputs()[0].name: x}))"
```

Minimal graph-builder usage:

```rust
use candle_onnx_export::{
    ops, Dim, ExportOptions, OnnxGraph, Shape, TensorData, TensorElementType, WeightFormat,
};

fn main() -> candle_onnx_export::Result<()> {
    let mut graph = OnnxGraph::new("tiny");
    let input = graph.add_input(
        "features",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(4)]),
    );

    graph.add_initializer(TensorData::from_f32(
        "linear.weight",
        &[1, 4],
        &[0.2, 0.1, -0.3, 0.7],
    )?);
    graph.add_initializer(TensorData::from_f32("linear.bias", &[1], &[0.0])?);

    let output = ops::linear(
        &mut graph,
        input,
        "linear.weight",
        Some("linear.bias"),
        "prediction",
    )?;
    graph.add_output(output);

    graph.save(
        "tiny.onnx",
        ExportOptions {
            weight_format: WeightFormat::Embedded,
            ..ExportOptions::default()
        },
    )?;

    Ok(())
}
```

## `ToOnnx` Example

Run the trait-based example:

```bash
cargo run --example to_onnx_trait
```

The key pattern is to implement `ToOnnx` for layers or models that know how to
map their weights and forward computation onto ONNX nodes:

```rust
use candle_onnx_export::{ops, ExportContext, Result, ToOnnx, Value};

struct LinearRelu {
    weight_name: String,
    bias_name: String,
}

impl ToOnnx for LinearRelu {
    fn to_onnx(&self, ctx: &mut ExportContext<'_>, inputs: &[Value]) -> Result<Vec<Value>> {
        let linear_name = ctx.unique_name("linear");
        let linear = ops::linear(
            ctx.graph,
            inputs[0].clone(),
            &self.weight_name,
            Some(&self.bias_name),
            &linear_name,
        )?;

        let relu_name = ctx.unique_name("relu");
        let output = ops::relu(ctx.graph, linear, &relu_name)?;

        Ok(vec![output])
    }
}
```

In a real Candle model, the implementation usually also converts Candle tensors
into ONNX initializers, then calls child layers' `to_onnx` implementations in
the same order as `forward`.

## BERT Example

`examples/bert` exports `candle_transformers::models::bert::BertModel` with
`ToOnnx`, mirroring `BertModel::forward` op for op: embeddings with dynamic
position ids, the additive attention mask, multi-head self-attention,
feed-forward blocks and LayerNorms. The model has symbolic `batch` and
`sequence` axes, so one export serves any input size.

```bash
# Tiny randomly initialised BERT, no download needed:
cargo run --example bert -- --out bert_tiny.onnx

# A real checkpoint, e.g. sentence-transformers/all-MiniLM-L6-v2:
cargo run --example bert -- --config config.json --weights model.safetensors --out minilm.onnx
```

Inputs are `input_ids`, `token_type_ids` and `attention_mask`
(`INT64 [batch, sequence]`); the output is `last_hidden_state`
(`FLOAT [batch, sequence, hidden]`). The parity suite runs the same exporter
(`tests/parity/bert.rs`) against `BertModel::forward` with padding in the mask
and two input sizes through one model. Set `CANDLE_ONNX_EXPORT_BERT_DIR` to a
directory with `config.json` and `model.safetensors` to also check a real
checkpoint.

## Generic Graph Builder

The graph builder accepts both typed `Value` inputs and raw named operands. This
matters because many ONNX nodes consume a mix of dynamic intermediates and saved
initializers.

```rust
use candle_onnx_export::{ops, Dim, OnnxGraph, Shape, TensorData, TensorElementType};

fn build() -> candle_onnx_export::Result<OnnxGraph> {
    let mut graph = OnnxGraph::new("block");
    let hidden = graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("seq"), Dim::from(64)]),
    );

    graph.add_initializer(TensorData::from_f32("ln.weight", &[64], &[1.0; 64])?);
    graph.add_initializer(TensorData::from_f32("ln.bias", &[64], &[0.0; 64])?);

    let hidden = ops::layer_normalization(
        &mut graph,
        hidden,
        "ln.weight",
        Some("ln.bias"),
        -1,
        1e-5,
        "hidden_norm",
    )?;
    let hidden = ops::gelu(&mut graph, hidden, "hidden_gelu")?;
    let pooled = ops::reduce_sum_axes(&mut graph, hidden, &[1], false, "pooled")?;
    graph.add_output(pooled);

    Ok(graph)
}
```

For static ONNX parameters such as reshape targets and slice axes, use helpers
like `reshape_to`, `slice_i64`, `squeeze_axes`, `unsqueeze_axes`,
`reduce_sum_axes`, and `reduce_mean_axes`. They create the required `INT64`
initializer tensors automatically.
