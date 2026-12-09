//! Full-model GPU vs CPU FP64 oracle test for `Qwen4MoeForCausalLM` (`sm_120a`).

mod oracle;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen4_forward::Qwen4Model;
use infernix_models::qwen4_ngram::{NgramConfig, NgramHash};
use oracle::qwen4_oracle_step;
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_q4_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TensorBank {
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    data: Vec<(String, Vec<u8>)>,
    w: BTreeMap<String, Vec<f64>>,
}

impl TensorBank {
    fn new() -> Self {
        Self {
            specs: Vec::new(),
            bindings: Map::new(),
            data: Vec::new(),
            w: BTreeMap::new(),
        }
    }
    fn add_bf16(&mut self, name: &str, shape: Vec<u64>, seed: u64, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 2);
        let mut f64s = Vec::with_capacity(len);
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale);
            raw.extend_from_slice(&b.to_bits().to_le_bytes());
            f64s.push(f64::from(b.to_f32()));
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
        self.w.insert(name.into(), f64s);
    }
    fn add_f32(&mut self, name: &str, shape: Vec<u64>, seed: u64, off: f32, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 4);
        let mut f64s = Vec::with_capacity(len);
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v = off + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale;
            raw.extend_from_slice(&v.to_le_bytes());
            f64s.push(f64::from(v));
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Fp32,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
        self.w.insert(name.into(), f64s);
    }
    fn write(&self, path: &std::path::Path, components: Map<String, Value>) {
        let opts = ArtifactWriteOptions {
            components,
            bindings: self.bindings.clone(),
            ..ArtifactWriteOptions::default()
        };
        let mut wr = ArtifactWriter::create(path, &self.specs, opts).unwrap();
        for (id, b) in &self.data {
            wr.write_object(id, b).unwrap();
        }
        wr.finish().unwrap();
    }
}

fn assert_logits_close(gpu: &[f32], oracle: &[f64], label: &str) {
    assert_eq!(gpu.len(), oracle.len());
    for (i, (&g, &o)) in gpu.iter().zip(oracle.iter()).enumerate() {
        assert!(
            (f64::from(g) - o).abs() < 0.08,
            "{label}[{i}]: gpu={g}, oracle={o}"
        );
    }
}

#[test]
fn qwen4_hc_ple_qsa_gdn_moe_matches_f64_oracle() {
    let dir = unique_tmp("q4");
    let path = dir.join("qwen4.infernix");
    let mut tb = TensorBank::new();
    let (h, v, s, rank) = (16u64, 32u64, 2u64, 4u64);
    let sh = s * h;
    tb.add_bf16("text/token_embedding", vec![v, h], 1, 0.3);
    tb.add_bf16("text/output_head", vec![v, h], 2, 0.3);
    tb.add_bf16("text/final_mixer/norm", vec![sh], 3, 0.1);
    tb.add_bf16("text/final_mixer/down", vec![rank, sh], 4, 0.2);
    tb.add_bf16("text/final_mixer/up", vec![sh, rank], 5, 0.2);

    for l in 0..2usize {
        let p = format!("text/layers/{l}/");
        for hc in ["attn_hc/", "mlp_hc/"] {
            tb.add_bf16(&format!("{p}{hc}norm"), vec![sh], 10 + l as u64, 0.1);
            tb.add_bf16(&format!("{p}{hc}down"), vec![rank, sh], 20 + l as u64, 0.2);
            tb.add_bf16(&format!("{p}{hc}up"), vec![sh, rank], 30 + l as u64, 0.2);
            tb.add_bf16(&format!("{p}{hc}inject"), vec![s, sh], 40 + l as u64, 0.2);
        }
        if l == 0 {
            tb.add_bf16("text/layers/0/gdn/query", vec![8, h], 51, 0.25);
            tb.add_bf16("text/layers/0/gdn/key", vec![8, h], 52, 0.25);
            tb.add_bf16("text/layers/0/gdn/value", vec![16, h], 53, 0.25);
            tb.add_bf16("text/layers/0/gdn/z", vec![16, h], 54, 0.25);
            tb.add_bf16("text/layers/0/gdn/a_projection", vec![4, h], 55, 0.25);
            tb.add_bf16("text/layers/0/gdn/b_projection", vec![4, h], 56, 0.25);
            tb.add_f32("text/layers/0/gdn/a_log", vec![4], 57, -1.0, 0.2);
            tb.add_f32("text/layers/0/gdn/dt_bias", vec![4], 58, 0.1, 0.2);
            tb.add_bf16("text/layers/0/gdn/convolution", vec![4, 32], 59, 0.2);
            tb.add_bf16("text/layers/0/gdn/norm", vec![4], 60, 0.2);
            tb.add_bf16("text/layers/0/gdn/output", vec![h, 16], 61, 0.25);
            tb.add_bf16("text/layers/0/ple/ngram_table", vec![28, 4], 62, 0.25);
            tb.add_bf16("text/layers/0/ple/value_projection", vec![h, 8], 63, 0.25);
        } else {
            tb.add_bf16("text/layers/1/attention/query", vec![32, h], 71, 0.25);
            tb.add_bf16("text/layers/1/attention/key", vec![16, h], 72, 0.25);
            tb.add_bf16("text/layers/1/attention/gate", vec![32, h], 73, 0.25);
            tb.add_bf16("text/layers/1/attention/value", vec![16, h], 74, 0.25);
            tb.add_bf16("text/layers/1/attention/query_norm", vec![8], 75, 0.1);
            tb.add_bf16("text/layers/1/attention/key_norm", vec![8], 76, 0.1);
            tb.add_bf16("text/layers/1/attention/output", vec![h, 32], 77, 0.25);
        }
        tb.add_bf16(&format!("{p}moe/router"), vec![4, h], 80 + l as u64, 0.3);
        tb.add_bf16(
            &format!("{p}moe/shared_score"),
            vec![1, h],
            85 + l as u64,
            0.3,
        );
        for e in 0..4u64 {
            tb.add_bf16(
                &format!("{p}moe/experts/{e}/gate"),
                vec![8, h],
                90 + e,
                0.25,
            );
            tb.add_bf16(&format!("{p}moe/experts/{e}/up"), vec![8, h], 95 + e, 0.25);
            tb.add_bf16(
                &format!("{p}moe/experts/{e}/down"),
                vec![h, 8],
                100 + e,
                0.25,
            );
        }
        tb.add_bf16(
            &format!("{p}moe/shared/gate"),
            vec![8, h],
            110 + l as u64,
            0.25,
        );
        tb.add_bf16(
            &format!("{p}moe/shared/up"),
            vec![8, h],
            120 + l as u64,
            0.25,
        );
        tb.add_bf16(
            &format!("{p}moe/shared/down"),
            vec![h, 8],
            130 + l as u64,
            0.25,
        );
    }

    let cfg_val: Value = serde_json::from_str(r#"{"architectures":["Qwen4MoeForCausalLM"],"model_type":"qwen4_moe_text","hidden_size":16,"vocab_size":32,"num_hidden_layers":2,"max_position_embeddings":128,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"layer_types":["linear_attention","full_attention"],"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5,"mrope_section":[2,0,0]},"linear_num_key_heads":2,"linear_key_head_dim":4,"linear_num_value_heads":4,"linear_value_head_dim":4,"linear_conv_kernel_dim":4,"output_gate_type":"sigmoid","num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,"shared_expert_intermediate_size":8,"norm_topk_prob":true,"hc_count":2,"hc_lowrank":4,"indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":8,"indexer_budget":16,"indexer_compress_ratio":4,"ple_layer_ids":[1],"ple_embed_dim":8,"ple_conv_kernel_size":2,"ngram_size":3,"heads_per_ngram":1,"ngram_vocab_size_base":11,"make_ngram_vocab_size_divisible_by":4,"seed":1234,"split_ngram_parts":1,"eos_token_id":2,"ngram_table":null}"#).unwrap();
    let mut comps = Map::new();
    comps.insert("text".into(), json!({ "config": cfg_val }));
    tb.write(&path, comps);

    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let model = Qwen4Model::load(&ctx, &path, &LoadOptions::default()).unwrap();
    let mut st = model.new_state(&ctx, 64).unwrap();
    let logits_pre = model.forward(&ctx, &stream, &mut st, &[1, 5]).unwrap();
    let nh = NgramHash::new(
        NgramConfig {
            vocab_size: 32,
            eos_token_id: 2,
            ngram_size: 3,
            heads_per_ngram: 1,
            ngram_vocab_size_base: 11,
            make_ngram_vocab_size_divisible_by: 4,
            seed: 1234,
        },
        0,
    )
    .unwrap();
    let (mut htok, mut cst, mut gst, mut kh, mut vh) = (
        Vec::new(),
        vec![0.0; 3 * 32],
        vec![0.0; 4 * 4 * 4],
        Vec::new(),
        Vec::new(),
    );
    let ora_pre = qwen4_oracle_step(
        &tb.w,
        &nh,
        &mut htok,
        &mut cst,
        &mut gst,
        &mut kh,
        &mut vh,
        &[1, 5],
        0,
    );
    assert_logits_close(&logits_pre, &ora_pre, "qwen4_prefill");
    let logits_dec = model.forward(&ctx, &stream, &mut st, &[7]).unwrap();
    let ora_dec = qwen4_oracle_step(
        &tb.w,
        &nh,
        &mut htok,
        &mut cst,
        &mut gst,
        &mut kh,
        &mut vh,
        &[7],
        2,
    );
    assert_logits_close(&logits_dec, &ora_dec, "qwen4_decode");
    let _ = fs::remove_dir_all(&dir);
}
