//! End-to-end integration test for native Hugging Face -> `.infernix` v3 conversion
//! (`Qwen3_5ForConditionalGeneration`, interleaved `q_proj` split, `in_proj_qkv` split,
//! 3D `conv1d` transpose, `A_log`/`dt_bias` FP32 promotion, resource normalization, and `Engine` GPU run).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use half::bf16;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::device_count;
use infernix_core::weight::QType;
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, GenerationRequest, KvCapacityPolicy, ScoreOptions};
use infernix_text::tokenizer::{Tokenizer, TokenizerPipeline};
use infernix_text::tokenizer_bytes::{QWEN_SPLIT_PATTERN, byte_to_unicode_char};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infernix_hf_e2e_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

fn pattern(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.01 * seed)
        .collect()
}

fn add_pat(
    ts: &mut Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    pfx: &str,
    tail: &str,
    shape: &[usize],
    seed: f32,
) {
    let sh: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    let len: usize = shape.iter().product();
    let vals = if seed == 1.0 && shape.len() == 1 {
        vec![1.0; len]
    } else {
        pattern(len, seed)
    };
    ts.push((format!("{pfx}{tail}"), "BF16", sh, bf16_bytes(&vals)));
}

fn add_raw_bf16(
    ts: &mut Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    pfx: &str,
    tail: &str,
    shape: &[usize],
    vals: &[f32],
) {
    let sh: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    ts.push((format!("{pfx}{tail}"), "BF16", sh, bf16_bytes(vals)));
}

fn build_synthetic_hf_dir(dir: &Path) {
    let (h, v, ir) = (128usize, 64usize, 256usize);
    let mut ts = Vec::new();
    let pfx = "model.language_model.";
    add_pat(&mut ts, pfx, "embed_tokens.weight", &[v, h], 0.8);
    add_pat(&mut ts, pfx, "norm.weight", &[h], 1.0);

    let l0 = format!("{pfx}layers.0.");
    for (t, sh, sd) in [
        ("input_layernorm.weight", &[h][..], 1.0),
        ("post_attention_layernorm.weight", &[h], 1.0),
        ("linear_attn.in_proj_z.weight", &[128, h], 0.5),
        ("linear_attn.in_proj_a.weight", &[2, h], 0.5),
        ("linear_attn.in_proj_b.weight", &[2, h], 0.5),
        ("linear_attn.norm.weight", &[64], 1.0),
        ("linear_attn.out_proj.weight", &[h, 128], 0.4),
        ("mlp.gate_proj.weight", &[ir, h], 0.3),
        ("mlp.up_proj.weight", &[ir, h], 0.3),
        ("mlp.down_proj.weight", &[h, ir], 0.3),
    ] {
        add_pat(&mut ts, &l0, t, sh, sd);
    }
    add_raw_bf16(&mut ts, &l0, "linear_attn.A_log", &[2], &[-0.5, -0.25]);
    add_raw_bf16(&mut ts, &l0, "linear_attn.dt_bias", &[2], &[0.125, 0.25]);
    let conv_f32: Vec<f32> = (0..(256 * 4))
        .map(|i| ((i / 4) as f32) * 0.001 + ((i % 4) as f32) * 0.1)
        .collect();
    ts.push((
        format!("{l0}linear_attn.conv1d.weight"),
        "F32",
        vec![256, 1, 4],
        conv_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ));
    let mut qkv_vals = vec![0.0_f32; 256 * h];
    for r in 0..256 {
        let tag = if r < 64 {
            0.05
        } else if r < 128 {
            0.15
        } else {
            0.25
        };
        for c in 0..h {
            qkv_vals[r * h + c] = tag + (r as f32) * 0.0001;
        }
    }
    add_raw_bf16(
        &mut ts,
        &l0,
        "linear_attn.in_proj_qkv.weight",
        &[256, h],
        &qkv_vals,
    );

    let l1 = format!("{pfx}layers.1.");
    for (t, sh, sd) in [
        ("input_layernorm.weight", &[h][..], 1.0),
        ("post_attention_layernorm.weight", &[h], 1.0),
        ("self_attn.k_proj.weight", &[64, h], 0.4),
        ("self_attn.v_proj.weight", &[64, h], 0.4),
        ("self_attn.q_norm.weight", &[64], 1.0),
        ("self_attn.k_norm.weight", &[64], 1.0),
        ("self_attn.o_proj.weight", &[h, 128], 0.3),
        ("mlp.gate_proj.weight", &[ir, h], 0.3),
        ("mlp.up_proj.weight", &[ir, h], 0.3),
        ("mlp.down_proj.weight", &[h, ir], 0.3),
    ] {
        add_pat(&mut ts, &l1, t, sh, sd);
    }
    let mut qp_vals = vec![0.0_f32; 256 * h];
    for head in 0..2usize {
        for r in 0..128usize {
            let val = if r < 64 {
                0.1 + (head as f32) * 0.01
            } else {
                -0.2 - (head as f32) * 0.01
            };
            for c in 0..h {
                qp_vals[(head * 128 + r) * h + c] = val;
            }
        }
    }
    add_raw_bf16(&mut ts, &l1, "self_attn.q_proj.weight", &[256, h], &qp_vals);

    write_safetensors(&dir.join("model.safetensors"), &ts);
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "transformers_version": "4.51.0",
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": true,
        "image_token_id": 62,
        "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": h, "vocab_size": v,
            "num_hidden_layers": 2, "max_position_embeddings": 256, "intermediate_size": ir,
            "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true,
            "full_attention_interval": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 64, "mamba_ssm_dtype": "float32", "linear_num_key_heads": 2,
            "linear_key_head_dim": 32, "linear_num_value_heads": 2, "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "unused_hf_flag": 123,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000000,
                "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [3, 3, 2]
            }
        },
        "vision_config": {
            "depth": 2, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
            "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 16
        }
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let mut vocab = Map::new();
    for b in 0u8..60 {
        vocab.insert(byte_to_unicode_char(b).to_string(), json!(b));
    }
    let drifted_pat = QWEN_SPLIT_PATTERN.replace(r"[\p{L}\p{M}]+", r"\p{L}+");
    let tok = json!({
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
            { "type": "Split", "pattern": { "Regex": drifted_pat }, "behavior": "Isolated", "invert": false },
            { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false }
        ]},
        "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
        "added_tokens": [
            { "id": 60, "content": "<|endoftext|>", "special": true },
            { "id": 61, "content": "<|im_start|>", "special": true },
            { "id": 62, "content": "<|im_end|>", "special": true },
            { "id": 63, "content": "<think>", "special": true }
        ],
        "model": { "type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": false, "ignore_merges": false }
    });
    fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    fs::write(dir.join("tokenizer_config.json"), json!({ "add_bos_token": true, "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}" }).to_string()).unwrap();
    fs::write(
        dir.join("generation_config.json"),
        json!({ "eos_token_id": [62, 60] }).to_string(),
    )
    .unwrap();
}

fn write_safetensors(path: &Path, ts: &[(String, &'static str, Vec<u64>, Vec<u8>)]) {
    let (mut data, mut hdr) = (Vec::new(), Map::new());
    hdr.insert("__metadata__".into(), json!({ "format": "pt" }));
    for (name, dtype, shape, bytes) in ts {
        let off0 = data.len();
        data.extend_from_slice(bytes);
        hdr.insert(
            name.clone(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [off0, data.len()] }),
        );
    }
    let mut hb = Value::Object(hdr).to_string().into_bytes();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut st = Vec::with_capacity(8 + hb.len() + data.len());
    st.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    st.extend_from_slice(&hb);
    st.extend_from_slice(&data);
    fs::write(path, st).unwrap();
}

fn read_bf16_tensor(reader: &ArtifactReader, id: &str) -> Vec<f32> {
    let dir = reader.directory();
    let part = &dir.bindings[id].parts[0];
    let raw = reader.read_object(part.object).unwrap();
    let (b, e) = (part.begin as usize * 2, part.end as usize * 2);
    raw[b..e]
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

#[test]
fn raw_hf_qwen3_5_convert_and_gpu_engine_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("qwen35");
    let hf_dir = tmp.join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    build_synthetic_hf_dir(&hf_dir);

    let out_bf16 = tmp.join("model.infernix");
    let c = Command::new(bin)
        .args([
            "convert-safetensors",
            "--input-dir",
            &hf_dir.to_string_lossy(),
            "--output",
            &out_bf16.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let val = Command::new(bin)
        .args(["validate", &out_bf16.to_string_lossy()])
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "{}",
        String::from_utf8_lossy(&val.stderr)
    );

    let reader = ArtifactReader::open(&out_bf16).unwrap();
    let dir = reader.directory();
    assert!(
        !dir.components.contains_key("vision"),
        "vision must be omitted when weights absent"
    );
    let tc = dir.component("text").unwrap();
    assert_eq!(tc.config["architectures"], json!(["Qwen3_5ForCausalLM"]));
    assert_eq!(tc.config["model_type"], json!("qwen3_5_text"));
    assert_eq!(
        tc.config["layer_types"],
        json!(["linear_attention", "full_attention"])
    );
    assert!(!tc.config.contains_key("unused_hf_flag") && !tc.config.contains_key("hidden_act"));
    assert_eq!(
        dir.objects[dir.bindings["text/output_head"].parts[0].object.0].id(),
        "text/token_embedding"
    );

    assert_eq!(
        reader
            .describe_tensor(reader.find("text/layers/0/gdn/a_log").unwrap())
            .unwrap()
            .format,
        QType::Fp32
    );
    assert_eq!(
        reader
            .describe_tensor(reader.find("text/layers/0/gdn/dt_bias").unwrap())
            .unwrap()
            .format,
        QType::Fp32
    );
    let conv_geom = reader
        .describe_tensor(reader.find("text/layers/0/gdn/convolution").unwrap())
        .unwrap();
    assert_eq!(conv_geom.shape, vec![4, 256]);
    assert_eq!(conv_geom.format, QType::Bf16);
    let conv = read_bf16_tensor(&reader, "text/layers/0/gdn/convolution");
    assert!(
        (conv[3 * 256 + 2] - 0.302).abs() < 5e-3,
        "conv[3,2]={}",
        conv[3 * 256 + 2]
    );
    assert!(
        (read_bf16_tensor(&reader, "text/layers/0/gdn/query")[0] - 0.05).abs() < 2e-3
            && (read_bf16_tensor(&reader, "text/layers/0/gdn/key")[0] - 0.1564).abs() < 2e-3
            && (read_bf16_tensor(&reader, "text/layers/0/gdn/value")[0] - 0.2628).abs() < 2e-3
    );

    let aq = read_bf16_tensor(&reader, "text/layers/1/attention/query");
    let ag = read_bf16_tensor(&reader, "text/layers/1/attention/gate");
    assert!((aq[0] - 0.10).abs() < 2e-3 && (aq[64 * 128] - 0.11).abs() < 2e-3);
    assert!((ag[0] + 0.20).abs() < 2e-3 && (ag[64 * 128] + 0.21).abs() < 2e-3);

    for role in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ] {
        assert!(tc.resources.contains_key(role), "missing resource {role}");
    }
    let tok_s =
        String::from_utf8(reader.read_object(tc.resources["tokenizer.json"]).unwrap()).unwrap();
    Tokenizer::from_json(&tok_s, TokenizerPipeline::Qwen).unwrap();
    let tcfg: Value = serde_json::from_slice(
        &reader
            .read_object(tc.resources["tokenizer_config.json"])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(tcfg["pad_token"], json!("<|endoftext|>"));
    assert_eq!(tcfg["add_bos_token"], json!(false));
    assert!(tcfg["added_tokens_decoder"].is_object() && tcfg.get("chat_template").is_none());

    let out_q8 = tmp.join("model_q8.infernix");
    let cq8 = Command::new(bin)
        .args([
            "convert-safetensors",
            "--input-dir",
            &hf_dir.to_string_lossy(),
            "--output",
            &out_q8.to_string_lossy(),
            "--dtype",
            "q8",
        ])
        .output()
        .unwrap();
    assert!(
        cq8.status.success(),
        "{}",
        String::from_utf8_lossy(&cq8.stderr)
    );
    let rq8 = ArtifactReader::open(&out_q8).unwrap();
    assert_eq!(
        rq8.describe_tensor(rq8.find("text/token_embedding").unwrap())
            .unwrap()
            .format,
        QType::Bf16
    );
    assert_eq!(
        rq8.describe_tensor(rq8.find("text/layers/0/gdn/a_log").unwrap())
            .unwrap()
            .format,
        QType::Fp32
    );
    assert_eq!(
        rq8.describe_tensor(rq8.find("text/layers/0/gdn/convolution").unwrap())
            .unwrap()
            .format,
        QType::Bf16
    );
    assert_eq!(
        rq8.describe_tensor(rq8.find("text/layers/1/attention/query").unwrap())
            .unwrap()
            .format,
        QType::Q8G32Fp16
    );
    assert_eq!(
        rq8.describe_tensor(rq8.find("text/layers/1/attention/gate").unwrap())
            .unwrap()
            .format,
        QType::Q8G32Fp16
    );

    if device_count().is_ok_and(|n| n > 0) {
        for art in [&out_bf16, &out_q8] {
            let eng = Engine::start(EngineOptions {
                artifact_path: art.clone(),
                kv_capacity: KvCapacityPolicy::explicit_capacity(64),
                ..EngineOptions::default()
            })
            .unwrap();
            let res = eng
                .generate(GenerationRequest::greedy(vec![1, 2, 3], 4))
                .unwrap();
            assert_eq!(res.tokens.len(), 4);
            assert!(res.tokens.iter().all(|&t| (0..64).contains(&t)));
            let sc = eng
                .score(vec![1, 2, 3, 4], 1, ScoreOptions::default())
                .unwrap();
            assert!(sc.mean_nll.is_finite() && sc.perplexity.is_finite());
            eng.shutdown();
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}
