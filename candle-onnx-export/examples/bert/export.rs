//! Export of `candle_transformers::models::bert::BertModel` to ONNX.
//!
//! The graph mirrors `BertModel::forward` op for op, so its output is the same
//! `[batch, sequence, hidden]` last hidden state. Weights are read by their Hugging Face
//! checkpoint names (`embeddings.word_embeddings.weight`, `encoder.layer.0.attention.self.query.weight`,
//! ...), with or without a `bert.` prefix, and keep those names as ONNX initializers.
//!
//! This file is shared by `examples/bert/main.rs` and the parity test in `tests/parity/bert.rs`.

use std::collections::HashMap;

use candle_core::{DType, Tensor};
use candle_onnx_export::{
    candle::tensor_to_initializer, ops, Error, ExportContext, OnnxGraph, Result, TensorElementType,
    ToOnnx, Value,
};
use candle_transformers::models::bert::{Config, HiddenAct};

/// A BERT encoder described by its config and a name -> tensor map of checkpoint weights.
pub struct BertExport<'a> {
    pub config: &'a Config,
    pub weights: &'a HashMap<String, Tensor>,
}

impl BertExport<'_> {
    /// Builds a graph with `input_ids`, `token_type_ids` and `attention_mask` inputs (all
    /// `INT64 [batch, sequence]`) and a `last_hidden_state` output (`FLOAT [batch, sequence,
    /// hidden]`). `batch` and `sequence` are symbolic, so one model serves every input size.
    pub fn to_graph(&self, name: &str) -> Result<OnnxGraph> {
        let mut graph = OnnxGraph::new(name);
        let mut ctx = ExportContext::new(&mut graph);
        let shape = ExportContext::symbolic_shape(&["batch", "sequence"]);
        let inputs = ["input_ids", "token_type_ids", "attention_mask"]
            .map(|name| ctx.add_input(name, TensorElementType::Int64, shape.clone()));
        let mut outputs = self.to_onnx(&mut ctx, &inputs)?;
        // The final LayerNorm already writes its result under `last_hidden_state`.
        ctx.add_output(outputs.remove(0));
        Ok(graph)
    }

    /// The prefix under which this checkpoint stores BERT weights (`""` or `"bert."`).
    fn prefix(&self) -> &'static str {
        if self
            .weights
            .contains_key("embeddings.word_embeddings.weight")
        {
            ""
        } else {
            "bert."
        }
    }

    /// Adds the named checkpoint tensor as an `f32` initializer (once) and returns its name.
    fn param(&self, ctx: &mut ExportContext<'_>, name: &str) -> Result<String> {
        let name = format!("{}{name}", self.prefix());
        if !ctx.graph.has_initializer(&name) {
            let tensor = self
                .weights
                .get(&name)
                .ok_or_else(|| Error::MissingTensor(name.clone()))?
                .to_dtype(DType::F32)?;
            ctx.add_initializer(tensor_to_initializer(&name, &tensor)?);
        }
        Ok(name)
    }

    /// `candle_nn::Linear`: `x @ weight.T + bias`.
    fn linear(&self, ctx: &mut ExportContext<'_>, x: Value, prefix: &str) -> Result<Value> {
        let weight = self.param(ctx, &format!("{prefix}.weight"))?;
        let bias = self.param(ctx, &format!("{prefix}.bias"))?;
        let out = ctx.unique_name(prefix);
        ops::linear(ctx.graph, x, &weight, Some(&bias), &out)
    }

    /// `candle_nn::LayerNorm` over the hidden axis.
    fn layer_norm(
        &self,
        ctx: &mut ExportContext<'_>,
        x: Value,
        prefix: &str,
        output_name: Option<&str>,
    ) -> Result<Value> {
        let weight = self.param(ctx, &format!("{prefix}.weight"))?;
        let bias = self.param(ctx, &format!("{prefix}.bias"))?;
        let out = match output_name {
            Some(name) => name.to_string(),
            None => ctx.unique_name(prefix),
        };
        let eps = self.config.layer_norm_eps as f32;
        ops::layer_normalization(
            ctx.graph,
            x,
            weight.as_str(),
            Some(bias.as_str()),
            -1,
            eps,
            &out,
        )
    }

    /// `BertEmbeddings::forward`: word + token type + absolute position embeddings, then
    /// LayerNorm. Position ids are `Range(0, seq_len)` computed from the input shape, so the
    /// sequence length stays dynamic.
    fn embeddings(
        &self,
        ctx: &mut ExportContext<'_>,
        input_ids: &Value,
        token_type_ids: &Value,
    ) -> Result<Value> {
        let word = self.param(ctx, "embeddings.word_embeddings.weight")?;
        let token_type = self.param(ctx, "embeddings.token_type_embeddings.weight")?;
        let position = self.param(ctx, "embeddings.position_embeddings.weight")?;

        let n = ctx.unique_name("word_embeddings");
        let words = ops::gather(ctx.graph, word.as_str(), input_ids.clone(), 0, &n)?;
        let n = ctx.unique_name("token_type_embeddings");
        let types = ops::gather(
            ctx.graph,
            token_type.as_str(),
            token_type_ids.clone(),
            0,
            &n,
        )?;
        let n = ctx.unique_name("embeddings_sum");
        let sum = ops::add(ctx.graph, words, types, &n)?;

        let n = ctx.unique_name("input_shape");
        let input_shape = ops::shape(ctx.graph, input_ids.clone(), &n)?;
        let axis = ctx.scalar_i64("sequence_axis", 1)?;
        let n = ctx.unique_name("sequence_length");
        let seq_len = ops::gather(ctx.graph, input_shape, axis, 0, &n)?;
        let (start, step) = (ctx.scalar_i64("zero", 0)?, ctx.scalar_i64("one", 1)?);
        let n = ctx.unique_name("position_ids");
        let position_ids = ops::range(ctx.graph, start, seq_len, step, &n)?;
        let n = ctx.unique_name("position_embeddings");
        let positions = ops::gather(ctx.graph, position.as_str(), position_ids, 0, &n)?;
        let n = ctx.unique_name("embeddings_with_positions");
        let sum = ops::add(ctx.graph, sum, positions, &n)?;

        self.layer_norm(ctx, sum, "embeddings.LayerNorm", None)
    }

    /// `get_extended_attention_mask`: `(1 - mask) * f32::MIN`, shaped `[batch, 1, 1, sequence]`
    /// so it broadcasts over heads and query positions.
    fn attention_bias(&self, ctx: &mut ExportContext<'_>, mask: &Value) -> Result<Value> {
        let n = ctx.unique_name("attention_mask_f32");
        let mask = ops::cast(ctx.graph, mask.clone(), TensorElementType::Float32, &n)?;
        let one = ctx.scalar_f32("mask_one", 1.0)?;
        let n = ctx.unique_name("attention_mask_inverted");
        let inverted = ops::sub(ctx.graph, one, mask, &n)?;
        let min = ctx.scalar_f32("mask_min", f32::MIN)?;
        let n = ctx.unique_name("attention_bias_2d");
        let bias = ops::mul(ctx.graph, inverted, min, &n)?;
        let n = ctx.unique_name("attention_bias");
        ops::unsqueeze_axes(ctx.graph, bias, &[1, 2], &n)
    }

    /// `[batch, seq, hidden]` -> `[batch, heads, seq, head_dim]` (or `[batch, heads, head_dim,
    /// seq]` with `transposed`, for the keys).
    fn split_heads(
        &self,
        ctx: &mut ExportContext<'_>,
        x: Value,
        transposed: bool,
    ) -> Result<Value> {
        let heads = self.config.num_attention_heads as i64;
        let head_dim = (self.config.hidden_size / self.config.num_attention_heads) as i64;
        let n = ctx.unique_name("split_heads");
        let x = ops::reshape_to(ctx.graph, x, &[0, 0, heads, head_dim], &n)?;
        let perm: &[i64] = if transposed {
            &[0, 2, 3, 1]
        } else {
            &[0, 2, 1, 3]
        };
        let n = ctx.unique_name("heads");
        ops::transpose(ctx.graph, x, perm, &n)
    }

    /// `BertSelfAttention` + `BertSelfOutput`.
    fn attention(
        &self,
        ctx: &mut ExportContext<'_>,
        hidden: Value,
        bias: &Value,
        prefix: &str,
    ) -> Result<Value> {
        let head_dim = self.config.hidden_size / self.config.num_attention_heads;
        let q = self.linear(ctx, hidden.clone(), &format!("{prefix}.self.query"))?;
        let k = self.linear(ctx, hidden.clone(), &format!("{prefix}.self.key"))?;
        let v = self.linear(ctx, hidden.clone(), &format!("{prefix}.self.value"))?;
        let q = self.split_heads(ctx, q, false)?;
        let k_t = self.split_heads(ctx, k, true)?;
        let v = self.split_heads(ctx, v, false)?;

        let n = ctx.unique_name("attention_scores");
        let scores = ops::matmul(ctx.graph, q, k_t, &n)?;
        let scale = ctx.scalar_f32("attention_scale", (head_dim as f64).sqrt() as f32)?;
        let n = ctx.unique_name("attention_scores_scaled");
        let scores = ops::div(ctx.graph, scores, scale, &n)?;
        let n = ctx.unique_name("attention_scores_masked");
        let scores = ops::add(ctx.graph, scores, bias.clone(), &n)?;
        let n = ctx.unique_name("attention_probs");
        let probs = ops::softmax(ctx.graph, scores, -1, &n)?;
        let n = ctx.unique_name("context");
        let context = ops::matmul(ctx.graph, probs, v, &n)?;
        let n = ctx.unique_name("context_transposed");
        let context = ops::transpose(ctx.graph, context, &[0, 2, 1, 3], &n)?;
        let n = ctx.unique_name("context_merged");
        let hidden_size = self.config.hidden_size as i64;
        let context = ops::reshape_to(ctx.graph, context, &[0, 0, hidden_size], &n)?;

        let out = self.linear(ctx, context, &format!("{prefix}.output.dense"))?;
        let n = ctx.unique_name("attention_residual");
        let out = ops::add(ctx.graph, out, hidden, &n)?;
        self.layer_norm(ctx, out, &format!("{prefix}.output.LayerNorm"), None)
    }

    /// `BertLayer`: attention, then the feed-forward block with its own residual + LayerNorm.
    fn encoder_layer(
        &self,
        ctx: &mut ExportContext<'_>,
        hidden: Value,
        bias: &Value,
        index: usize,
        output_name: Option<&str>,
    ) -> Result<Value> {
        let prefix = format!("encoder.layer.{index}");
        let attn = self.attention(ctx, hidden, bias, &format!("{prefix}.attention"))?;
        let inter = self.linear(ctx, attn.clone(), &format!("{prefix}.intermediate.dense"))?;
        let n = ctx.unique_name("intermediate_act");
        let inter = match self.config.hidden_act {
            HiddenAct::Gelu => ops::gelu_erf(ctx.graph, inter, &n)?,
            HiddenAct::GeluApproximate => ops::gelu_tanh(ctx.graph, inter, &n)?,
            HiddenAct::Relu => ops::relu(ctx.graph, inter, &n)?,
        };
        let out = self.linear(ctx, inter, &format!("{prefix}.output.dense"))?;
        let n = ctx.unique_name("output_residual");
        let out = ops::add(ctx.graph, out, attn, &n)?;
        self.layer_norm(ctx, out, &format!("{prefix}.output.LayerNorm"), output_name)
    }
}

impl ToOnnx for BertExport<'_> {
    /// Inputs: `input_ids`, `token_type_ids`, `attention_mask` (`INT64 [batch, sequence]`).
    /// Output: the last hidden state, named `last_hidden_state`.
    fn to_onnx(&self, ctx: &mut ExportContext<'_>, inputs: &[Value]) -> Result<Vec<Value>> {
        let [input_ids, token_type_ids, attention_mask] = inputs else {
            return Err(Error::InvalidGraph(format!(
                "BERT export expects 3 inputs, got {}",
                inputs.len()
            )));
        };
        let layers = self.config.num_hidden_layers;
        if layers == 0
            || !self
                .config
                .hidden_size
                .is_multiple_of(self.config.num_attention_heads)
        {
            return Err(Error::InvalidGraph(
                "BERT config needs >= 1 layer and hidden_size divisible by heads".to_string(),
            ));
        }
        let bias = self.attention_bias(ctx, attention_mask)?;
        let mut hidden = self.embeddings(ctx, input_ids, token_type_ids)?;
        for index in 0..layers {
            let output_name = (index + 1 == layers).then_some("last_hidden_state");
            hidden = self.encoder_layer(ctx, hidden, &bias, index, output_name)?;
        }
        Ok(vec![hidden])
    }
}
