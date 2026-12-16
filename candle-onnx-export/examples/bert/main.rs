//! Export a BERT encoder (`candle_transformers::models::bert::BertModel`) to ONNX.
//!
//! ```bash
//! # A tiny randomly initialised BERT, no download needed:
//! cargo run --example bert -- --out bert_tiny.onnx
//!
//! # A real checkpoint, e.g. sentence-transformers/all-MiniLM-L6-v2 from the Hugging Face Hub:
//! cargo run --example bert -- --config config.json --weights model.safetensors --out minilm.onnx
//! ```
//!
//! The exported graph takes `input_ids`, `token_type_ids` and `attention_mask`
//! (`INT64 [batch, sequence]`) and returns `last_hidden_state` (`FLOAT [batch, sequence, hidden]`),
//! the same as `BertModel::forward`. Weights larger than 2 GiB need `WeightFormat::External`.

mod export;

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use candle_onnx_export::{ExportOptions, WeightFormat};
use candle_transformers::models::bert::{BertModel, Config, HiddenAct};

use export::BertExport;

type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn tiny_config() -> Config {
    Config {
        vocab_size: 128,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        intermediate_size: 128,
        hidden_act: HiddenAct::Gelu,
        max_position_embeddings: 64,
        layer_norm_eps: 1e-12,
        model_type: None,
        ..Config::default()
    }
}

/// Randomly initialised weights for `config`, keyed by checkpoint name.
fn random_weights(config: &Config) -> AnyResult<HashMap<String, Tensor>> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    BertModel::load(vb, config)?;
    let weights = varmap
        .data()
        .lock()
        .map_err(|_| "VarMap lock poisoned")?
        .iter()
        .map(|(name, var)| (name.clone(), var.as_tensor().clone()))
        .collect();
    Ok(weights)
}

fn main() -> AnyResult<()> {
    let mut config_path = None;
    let mut weights_path = None;
    let mut out = PathBuf::from("bert.onnx");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--config" => config_path = Some(PathBuf::from(value()?)),
            "--weights" => weights_path = Some(PathBuf::from(value()?)),
            "--out" => out = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let (config, weights) = match (config_path, weights_path) {
        (Some(config), Some(weights)) => {
            let config: Config = serde_json::from_slice(&std::fs::read(config)?)?;
            let weights = candle_core::safetensors::load(weights, &Device::Cpu)?;
            (config, weights)
        }
        (None, None) => {
            let config = tiny_config();
            let weights = random_weights(&config)?;
            (config, weights)
        }
        _ => return Err("pass both --config and --weights, or neither".into()),
    };

    let graph = BertExport {
        config: &config,
        weights: &weights,
    }
    .to_graph("bert")?;

    // Store weights next to the model once they get large; protobuf caps a file at 2 GiB.
    let total_bytes: usize = graph
        .initializers()
        .iter()
        .map(|init| init.tensor.raw_data.len())
        .sum();
    let mut options = ExportOptions::default();
    if total_bytes > 1 << 30 {
        let model_file = out
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or("bert.onnx");
        options.weight_format = WeightFormat::External {
            data_filename: format!("{model_file}.data"),
            size_threshold: 1024,
        };
    }
    graph.save(&out, options)?;

    println!(
        "wrote {} ({} layers, hidden {}, {} nodes, {} initializers, {:.1} MiB of weights)",
        out.display(),
        config.num_hidden_layers,
        config.hidden_size,
        graph.nodes().len(),
        graph.initializers().len(),
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
