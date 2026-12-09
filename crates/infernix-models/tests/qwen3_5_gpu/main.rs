//! Full-model GPU vs CPU FP64 oracle tests for `Qwen3_5ForCausalLM` (hybrid GDN + FullAttn +
//! PEFT LoRA + Ablate cut) and `Qwen3_5MoeForCausalLM` (`sm_120a`).

mod oracle;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::ablate_sidecar::ABLATE_SIDECAR_FORMAT;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use oracle::{OracleState, oracle_step};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_q35_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gen_bf16(len: usize, seed: u64, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let mut raw = Vec::with_capacity(len * 2);
    let mut f64s = Vec::with_capacity(len);
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((s >> 40) as f32) / 16_777_216.0 - 0.5;
        let b = bf16::from_f32(u * scale);
        raw.extend_from_slice(&b.to_bits().to_le_bytes());
        f64s.push(f64::from(b.to_f32()));
    }
    (raw, f64s)
}

fn gen_f32(len: usize, seed: u64, offset: f32, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let mut raw = Vec::with_capacity(len * 4);
    let mut f64s = Vec::with_capacity(len);
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let u = ((s >> 40) as f32) / 16_777_216.0 - 0.5;
        let v = offset + u * scale;
        raw.extend_from_slice(&v.to_le_bytes());
        f64s.push(f64::from(v));
    }
    (raw, f64s)
}

fn write_safetensors(
    path: &std::path::Path,
    meta: BTreeMap<&str, &str>,
    tensors: &[(&str, &str, Vec<usize>, &[u8])],
) {
    let mut offset = 0usize;
    let mut hdr = serde_json::Map::new();
    if !meta.is_empty() {
        let mut mm = serde_json::Map::new();
        for (k, v) in meta {
            mm.insert(k.to_owned(), Value::String(v.to_owned()));
        }
        hdr.insert("__metadata__".into(), Value::Object(mm));
    }
    for (name, dtype, shape, data) in tensors {
        hdr.insert((*name).to_owned(), json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.len()] }));
        offset += data.len();
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    while !hbytes.len().is_multiple_of(8) {
        hbytes.push(b' ');
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    fs::write(path, out).unwrap();
}

struct TensorBank {
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    data: Vec<(String, Vec<u8>)>,
    weights: BTreeMap<String, Vec<f64>>,
}

impl TensorBank {
    fn new() -> Self {
        Self {
            specs: Vec::new(),
            bindings: Map::new(),
            data: Vec::new(),
            weights: BTreeMap::new(),
        }
    }
    fn add_bf16(&mut self, name: &str, shape: Vec<u64>, seed: u64, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let (raw, f) = gen_bf16(len, seed, scale);
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
        self.weights.insert(name.into(), f);
    }
    fn add_f32(&mut self, name: &str, shape: Vec<u64>, seed: u64, off: f32, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let (raw, f) = gen_f32(len, seed, off, scale);
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Fp32,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
        self.weights.insert(name.into(), f);
    }
    fn write_artifact(&self, path: &std::path::Path, text_cfg: Value) {
        let mut components = Map::new();
        components.insert("text".into(), json!({ "config": text_cfg }));
        let opts = ArtifactWriteOptions {
            components,
            bindings: self.bindings.clone(),
            ..ArtifactWriteOptions::default()
        };
        let mut w = ArtifactWriter::create(path, &self.specs, opts).unwrap();
        for (id, bytes) in &self.data {
            w.write_object(id, bytes).unwrap();
        }
        w.finish().unwrap();
    }
}

fn build_q35_bank(is_moe: bool) -> (TensorBank, Value) {
    let mut tb = TensorBank::new();
    let (h, v) = (16u64, 32u64);
    tb.add_bf16("text/token_embedding", vec![v, h], 1, 0.4);
    tb.add_bf16("text/output_head", vec![v, h], 2, 0.3);
    tb.add_bf16("text/final_norm", vec![h], 3, 0.1);
    for l in 0..2usize {
        tb.add_bf16(
            &format!("text/layers/{l}/input_norm"),
            vec![h],
            10 + l as u64,
            0.1,
        );
        tb.add_bf16(
            &format!("text/layers/{l}/post_attention_norm"),
            vec![h],
            20 + l as u64,
            0.1,
        );
        if l == 0 {
            tb.add_bf16("text/layers/0/gdn/query", vec![8, h], 31, 0.3);
            tb.add_bf16("text/layers/0/gdn/key", vec![8, h], 32, 0.3);
            tb.add_bf16("text/layers/0/gdn/value", vec![16, h], 33, 0.3);
            tb.add_bf16("text/layers/0/gdn/z", vec![16, h], 34, 0.3);
            tb.add_bf16("text/layers/0/gdn/a_projection", vec![4, h], 35, 0.3);
            tb.add_bf16("text/layers/0/gdn/b_projection", vec![4, h], 36, 0.3);
            tb.add_f32("text/layers/0/gdn/a_log", vec![4], 37, -1.0, 0.2);
            tb.add_f32("text/layers/0/gdn/dt_bias", vec![4], 38, 0.1, 0.2);
            tb.add_bf16("text/layers/0/gdn/convolution", vec![4, 32], 39, 0.25);
            tb.add_bf16("text/layers/0/gdn/norm", vec![4], 40, 0.2);
            tb.add_bf16("text/layers/0/gdn/output", vec![h, 16], 41, 0.3);
        } else {
            tb.add_bf16("text/layers/1/attention/query", vec![32, h], 51, 0.3);
            tb.add_bf16("text/layers/1/attention/key", vec![16, h], 52, 0.3);
            tb.add_bf16("text/layers/1/attention/gate", vec![32, h], 53, 0.3);
            tb.add_bf16("text/layers/1/attention/value", vec![16, h], 54, 0.3);
            tb.add_bf16("text/layers/1/attention/query_norm", vec![8], 55, 0.1);
            tb.add_bf16("text/layers/1/attention/key_norm", vec![8], 56, 0.1);
            tb.add_bf16("text/layers/1/attention/output", vec![h, 32], 57, 0.3);
        }
        if !is_moe {
            tb.add_bf16(
                &format!("text/layers/{l}/mlp/gate"),
                vec![16, h],
                70 + l as u64,
                0.3,
            );
            tb.add_bf16(
                &format!("text/layers/{l}/mlp/up"),
                vec![16, h],
                80 + l as u64,
                0.3,
            );
            tb.add_bf16(
                &format!("text/layers/{l}/mlp/down"),
                vec![h, 16],
                90 + l as u64,
                0.3,
            );
        } else {
            tb.add_bf16(
                &format!("text/layers/{l}/moe/router"),
                vec![4, h],
                100 + l as u64,
                0.4,
            );
            tb.add_bf16(
                &format!("text/layers/{l}/moe/shared_score"),
                vec![1, h],
                110 + l as u64,
                0.3,
            );
            for e in 0..4u64 {
                let s = 200 + (l as u64) * 10 + e;
                tb.add_bf16(
                    &format!("text/layers/{l}/moe/experts/{e}/gate"),
                    vec![8, h],
                    s,
                    0.3,
                );
                tb.add_bf16(
                    &format!("text/layers/{l}/moe/experts/{e}/up"),
                    vec![8, h],
                    s + 5,
                    0.3,
                );
                tb.add_bf16(
                    &format!("text/layers/{l}/moe/experts/{e}/down"),
                    vec![h, 8],
                    s + 9,
                    0.3,
                );
            }
            tb.add_bf16(
                &format!("text/layers/{l}/moe/shared/gate"),
                vec![8, h],
                300 + l as u64,
                0.3,
            );
            tb.add_bf16(
                &format!("text/layers/{l}/moe/shared/up"),
                vec![8, h],
                310 + l as u64,
                0.3,
            );
            tb.add_bf16(
                &format!("text/layers/{l}/moe/shared/down"),
                vec![h, 8],
                320 + l as u64,
                0.3,
            );
        }
    }
    let cfg = if is_moe {
        json!({ "architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe_text", "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 2, "max_position_embeddings": 128, "tie_word_embeddings": false, "rms_norm_eps": 1e-6, "layer_types": ["linear_attention", "full_attention"], "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 0, 0] }, "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8 })
    } else {
        json!({ "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 2, "max_position_embeddings": 128, "tie_word_embeddings": false, "rms_norm_eps": 1e-6, "layer_types": ["linear_attention", "full_attention"], "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 0, 0] }, "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4, "intermediate_size": 16 })
    };
    (tb, cfg)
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
fn qwen35_hybrid_dense_lora_ablate_and_moe_gpu_match_f64_oracle() {
    let dir = unique_tmp("fwd");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();

    // 1. Dense + PEFT LoRA + Ablate sidecar
    let (tb, cfg) = build_q35_bank(false);
    let art_path = dir.join("q35_dense.infernix");
    tb.write_artifact(&art_path, cfg);

    let lora_dir = dir.join("lora");
    fs::create_dir_all(&lora_dir).unwrap();
    fs::write(
        lora_dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4.0,"bias":"none"}"#,
    )
    .unwrap();
    let (la_raw, la_f) = gen_bf16(2 * 32, 901, 0.3);
    let (lb_raw, lb_f) = gen_bf16(16 * 2, 902, 0.3);
    write_safetensors(
        &lora_dir.join("adapter_model.safetensors"),
        BTreeMap::new(),
        &[
            (
                "base_model.model.layers.1.self_attn.o_proj.lora_A.weight",
                "BF16",
                vec![2, 32],
                &la_raw,
            ),
            (
                "base_model.model.layers.1.self_attn.o_proj.lora_B.weight",
                "BF16",
                vec![16, 2],
                &lb_raw,
            ),
        ],
    );

    let abl_path = dir.join("ablate.safetensors");
    let mut u_dir = [0.0f32; 16];
    u_dir[0] = 0.6;
    u_dir[1] = 0.8;
    let u_raw: Vec<u8> = u_dir.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u_f64: Vec<f64> = u_dir.iter().map(|&v| f64::from(v)).collect();
    let mut meta = BTreeMap::new();
    meta.insert("format", ABLATE_SIDECAR_FORMAT);
    meta.insert("config", r#"{"alpha_per_layer":[0.0, 1.5]}"#);
    write_safetensors(&abl_path, meta, &[("direction", "F32", vec![16], &u_raw)]);

    let opts = LoadOptions {
        lora: Some(lora_dir),
        ablate: Some(abl_path),
        ..LoadOptions::default()
    };
    let dense_model = Qwen3_5Model::load(&ctx, &art_path, &opts).unwrap();
    let mut st_gpu = dense_model.new_state(&ctx, 64).unwrap();
    let mut st_ora = OracleState::default();

    let pre = dense_model
        .forward(&ctx, &stream, &mut st_gpu, &[1, 5, 12], None, false)
        .unwrap();
    let ora_pre = oracle_step(
        &tb.weights,
        &mut st_ora,
        &[1, 5, 12],
        false,
        Some((&la_f, &lb_f, 2.0, 2)),
        None,
    );
    assert_logits_close(&pre, &ora_pre, "q35_dense_lora_prefill");

    let dec1 = dense_model
        .forward(&ctx, &stream, &mut st_gpu, &[7], None, false)
        .unwrap();
    let ora_d1 = oracle_step(
        &tb.weights,
        &mut st_ora,
        &[7],
        false,
        Some((&la_f, &lb_f, 2.0, 2)),
        None,
    );
    assert_logits_close(&dec1, &ora_d1, "q35_dense_lora_decode1");

    st_gpu.reset().unwrap();
    let mut st_abl = OracleState::default();
    let pre_abl = dense_model
        .forward(&ctx, &stream, &mut st_gpu, &[1, 5, 12], None, true)
        .unwrap();
    let ora_abl = oracle_step(
        &tb.weights,
        &mut st_abl,
        &[1, 5, 12],
        false,
        Some((&la_f, &lb_f, 2.0, 2)),
        Some((&u_f64, 1.5)),
    );
    assert_logits_close(&pre_abl, &ora_abl, "q35_dense_ablate_prefill");
    assert!(pre.iter().zip(&pre_abl).any(|(a, b)| (a - b).abs() > 0.01));

    // 2. MoE model prefill + decode
    let (tb_m, cfg_m) = build_q35_bank(true);
    let moe_path = dir.join("q35_moe.infernix");
    tb_m.write_artifact(&moe_path, cfg_m);
    let moe_model = Qwen3_5Model::load(&ctx, &moe_path, &LoadOptions::default()).unwrap();
    let mut mst_gpu = moe_model.new_state(&ctx, 64).unwrap();
    let mut mst_ora = OracleState::default();
    let mp = moe_model
        .forward(&ctx, &stream, &mut mst_gpu, &[2, 9, 4], None, false)
        .unwrap();
    let mop = oracle_step(&tb_m.weights, &mut mst_ora, &[2, 9, 4], true, None, None);
    assert_logits_close(&mp, &mop, "q35_moe_prefill");
    let md = moe_model
        .forward(&ctx, &stream, &mut mst_gpu, &[15], None, false)
        .unwrap();
    let mod1 = oracle_step(&tb_m.weights, &mut mst_ora, &[15], true, None, None);
    assert_logits_close(&md, &mod1, "q35_moe_decode");

    // Verify bounds check past allocated P=64 capacity returns clean error without GPU corruption.
    let mut small_st = moe_model.new_state(&ctx, 64).unwrap();
    small_st.past_len = 63;
    let err = moe_model
        .forward(&ctx, &stream, &mut small_st, &[1, 2], None, false)
        .unwrap_err();
    assert!(err.to_string().contains("exceeds allocated capacity"));

    let _ = fs::remove_dir_all(&dir);
}
