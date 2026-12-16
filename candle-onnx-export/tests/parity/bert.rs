//! End-to-end: `candle_transformers::models::bert::BertModel` vs its ONNX export
//! (`examples/bert/export.rs`), with padding in the attention mask and two sequence lengths
//! through one model to exercise the symbolic `batch` / `sequence` axes.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::bert::{BertModel, Config, HiddenAct};

use crate::{
    bert_export::BertExport,
    harness::{check, det_values, TestResult, Tol},
};

fn config(layers: usize, act: HiddenAct) -> Config {
    Config {
        vocab_size: 50,
        hidden_size: 32,
        num_hidden_layers: layers,
        num_attention_heads: 4,
        intermediate_size: 48,
        hidden_act: act,
        max_position_embeddings: 16,
        layer_norm_eps: 1e-12,
        model_type: None,
        ..Config::default()
    }
}

/// Deterministic weights under `prefix` (`""` or `"bert"`), plus the candle model using them.
fn model(config: &Config, prefix: &str) -> TestResult<(BertModel, HashMap<String, Tensor>)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    let vb = if prefix.is_empty() { vb } else { vb.pp(prefix) };
    BertModel::load(vb.clone(), config)?;

    let mut weights = HashMap::new();
    let data = varmap.data().lock().map_err(|_| "VarMap lock poisoned")?;
    let mut names = data.keys().cloned().collect::<Vec<_>>();
    names.sort();
    for (seed, name) in names.iter().enumerate() {
        let var = &data[name];
        let len = var.elem_count();
        let values = det_values(len, 200 + seed as u64, 0.2);
        let mut t = Tensor::from_vec(values, var.dims(), &Device::Cpu)?;
        if name.ends_with("LayerNorm.weight") {
            t = (t + 1.0)?;
        }
        var.set(&t)?;
        weights.insert(name.clone(), t);
    }
    drop(data);
    Ok((BertModel::load(vb, config)?, weights))
}

fn inputs(batch: usize, seq: usize, vocab: usize) -> TestResult<[Tensor; 3]> {
    let ids = (0..batch * seq)
        .map(|i| ((i * 7 + 3) % vocab) as i64)
        .collect::<Vec<_>>();
    // Second row: second segment and trailing padding, so token types and the mask matter.
    let mut types = vec![0i64; batch * seq];
    let mut mask = vec![1i64; batch * seq];
    if batch > 1 {
        for j in seq / 2..seq {
            types[seq + j] = 1;
        }
        for j in seq.saturating_sub(2)..seq {
            mask[seq + j] = 0;
        }
    }
    let t = |v: Vec<i64>| Tensor::from_vec(v, (batch, seq), &Device::Cpu);
    Ok([t(ids)?, t(types)?, t(mask)?])
}

#[test]
fn bert_matches_candle_transformers() -> TestResult {
    for (case, layers, act, prefix) in [
        ("bert_tiny", 2, HiddenAct::Gelu, ""),
        (
            "bert_tiny_gelu_tanh_prefixed",
            1,
            HiddenAct::GeluApproximate,
            "bert",
        ),
    ] {
        let config = config(layers, act);
        let (bert, weights) = model(&config, prefix)?;
        let graph = BertExport {
            config: &config,
            weights: &weights,
        }
        .to_graph(case)?;

        // One exported model, two input sizes.
        for (batch, seq) in [(2, 7), (1, 4)] {
            let [ids, types, mask] = inputs(batch, seq, config.vocab_size)?;
            let expected = bert.forward(&ids, &types, Some(&mask))?;
            check(
                &format!("{case}[{batch}x{seq}]"),
                &graph,
                &[
                    ("input_ids", &ids),
                    ("token_type_ids", &types),
                    ("attention_mask", &mask),
                ],
                &expected,
                Tol::LOOSE,
            )?;
        }
    }
    Ok(())
}

/// Optional check against a real checkpoint. Point `CANDLE_ONNX_EXPORT_BERT_DIR` at a directory
/// with a Hugging Face BERT `config.json` and `model.safetensors` (for example
/// `sentence-transformers/all-MiniLM-L6-v2`); the test is a no-op when the variable is unset.
#[test]
fn bert_real_checkpoint() -> TestResult {
    let Some(dir) = std::env::var_os("CANDLE_ONNX_EXPORT_BERT_DIR") else {
        return Ok(());
    };
    let dir = std::path::PathBuf::from(dir);
    let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let weights = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu)?;
    let weights = weights
        .into_iter()
        .map(|(name, t)| Ok((name, t.to_dtype(DType::F32)?)))
        .collect::<candle_core::Result<HashMap<_, _>>>()?;
    let vb = VarBuilder::from_tensors(weights.clone(), DType::F32, &Device::Cpu);
    let bert = BertModel::load(vb, &config)?;
    let graph = BertExport {
        config: &config,
        weights: &weights,
    }
    .to_graph("bert_real_checkpoint")?;

    let [ids, types, mask] = inputs(2, 12, config.vocab_size)?;
    let expected = bert.forward(&ids, &types, Some(&mask))?;
    check(
        "bert_real_checkpoint",
        &graph,
        &[
            ("input_ids", &ids),
            ("token_type_ids", &types),
            ("attention_mask", &mask),
        ],
        &expected,
        Tol::LOOSE,
    )
}
