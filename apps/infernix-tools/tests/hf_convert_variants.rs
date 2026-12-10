//! Extended integration tests for native HF converter: `fp8`/`q4`/`nvfp4` + F32 embedding
//! fallback, MoE (fused + per-expert), VisionTower (`5D` patch_embed + `preprocessor_config.json`),
//! and negative/corruption rejections.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use half::bf16;
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, device_count};
use infernix_core::weight::QType;
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_config::parse_qwen3_5_config;
use infernix_models::vision::VisionTower;
use infernix_models::weights_loader::ArtifactWeightStore;
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, GenerationRequest, KvCapacityPolicy};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infernix_hf_var_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

fn pat(len: usize, s: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.01 * s)
        .collect()
}

fn write_st(path: &Path, ts: &[(String, &'static str, Vec<u64>, Vec<u8>)]) {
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

fn run_convert(bin: &str, hf: &Path, out: &Path, extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "convert-safetensors",
        "--input-dir",
        hf.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ];
    args.extend_from_slice(extra);
    Command::new(bin).args(&args).output().unwrap()
}

fn push_pat_list(
    ts: &mut Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    pfx: &str,
    items: &[(&str, &[usize], f32)],
) {
    for &(t, sh, sd) in items {
        let vals = if sh.len() == 1 && sd == 1.0 {
            vec![1.0; sh[0]]
        } else {
            pat(sh.iter().product(), sd)
        };
        let s: Vec<u64> = sh.iter().map(|&x| x as u64).collect();
        ts.push((format!("{pfx}{t}"), "BF16", s, bf16_bytes(&vals)));
    }
}

fn build_dense_vlm_hf(dir: &Path, f32_embed: bool, with_vision: bool) {
    let (h, v, ir) = (128usize, 64usize, 256usize);
    let mut ts = Vec::new();
    let pfx = "model.language_model.";
    let emb = pat(v * h, 0.8);
    let (eb, edt) = if f32_embed {
        (emb.iter().flat_map(|x| x.to_le_bytes()).collect(), "F32")
    } else {
        (bf16_bytes(&emb), "BF16")
    };
    ts.push((
        format!("{pfx}embed_tokens.weight"),
        edt,
        vec![v as u64, h as u64],
        eb,
    ));
    ts.push((
        format!("{pfx}norm.weight"),
        "BF16",
        vec![h as u64],
        bf16_bytes(&vec![1.0; h]),
    ));

    push_pat_list(
        &mut ts,
        &format!("{pfx}layers.0."),
        &[
            ("input_layernorm.weight", &[h], 1.0),
            ("post_attention_layernorm.weight", &[h], 1.0),
            ("linear_attn.A_log", &[2], 0.2),
            ("linear_attn.dt_bias", &[2], 0.2),
            ("linear_attn.in_proj_qkv.weight", &[256, h], 0.5),
            ("linear_attn.in_proj_z.weight", &[128, h], 0.5),
            ("linear_attn.in_proj_a.weight", &[2, h], 0.5),
            ("linear_attn.in_proj_b.weight", &[2, h], 0.5),
            ("linear_attn.norm.weight", &[64], 1.0),
            ("linear_attn.out_proj.weight", &[h, 128], 0.4),
            ("mlp.gate_proj.weight", &[ir, h], 0.3),
            ("mlp.up_proj.weight", &[ir, h], 0.3),
            ("mlp.down_proj.weight", &[h, ir], 0.3),
        ],
    );
    ts.push((
        format!("{pfx}layers.0.linear_attn.conv1d.weight"),
        "BF16",
        vec![256, 1, 4],
        bf16_bytes(&pat(256 * 4, 0.2)),
    ));

    push_pat_list(
        &mut ts,
        &format!("{pfx}layers.1."),
        &[
            ("input_layernorm.weight", &[h], 1.0),
            ("post_attention_layernorm.weight", &[h], 1.0),
            ("self_attn.q_proj.weight", &[256, h], 0.4),
            ("self_attn.k_proj.weight", &[128, h], 0.4),
            ("self_attn.v_proj.weight", &[128, h], 0.4),
            ("self_attn.q_norm.weight", &[64], 1.0),
            ("self_attn.k_norm.weight", &[64], 1.0),
            ("self_attn.o_proj.weight", &[h, 128], 0.3),
            ("mlp.gate_proj.weight", &[ir, h], 0.3),
            ("mlp.up_proj.weight", &[ir, h], 0.3),
            ("mlp.down_proj.weight", &[h, ir], 0.3),
        ],
    );

    if with_vision {
        let (vh, vir, ps, pt, sm, npos) = (64usize, 128usize, 4usize, 2usize, 2usize, 16usize);
        let (pw, mw) = (3 * pt * ps * ps, sm * sm * vh);
        ts.push((
            "model.visual.patch_embed.proj.weight".into(),
            "BF16",
            vec![vh as u64, 3, pt as u64, ps as u64, ps as u64],
            bf16_bytes(&pat(vh * pw, 0.2)),
        ));
        push_pat_list(
            &mut ts,
            "model.visual.",
            &[
                ("patch_embed.proj.bias", &[vh], 0.0),
                ("pos_embed.weight", &[npos, vh], 0.1),
                ("merger.norm.weight", &[vh], 1.0),
                ("merger.norm.bias", &[vh], 0.0),
                ("merger.linear_fc1.weight", &[mw, mw], 0.2),
                ("merger.linear_fc1.bias", &[mw], 0.0),
                ("merger.linear_fc2.weight", &[h, mw], 0.2),
                ("merger.linear_fc2.bias", &[h], 0.0),
            ],
        );
        push_pat_list(
            &mut ts,
            "model.visual.blocks.0.",
            &[
                ("norm1.weight", &[vh], 1.0),
                ("norm1.bias", &[vh], 0.0),
                ("norm2.weight", &[vh], 1.0),
                ("norm2.bias", &[vh], 0.0),
                ("attn.qkv.weight", &[3 * vh, vh], 0.2),
                ("attn.qkv.bias", &[3 * vh], 0.0),
                ("attn.proj.weight", &[vh, vh], 0.2),
                ("attn.proj.bias", &[vh], 0.0),
                ("mlp.linear_fc1.weight", &[vir, vh], 0.2),
                ("mlp.linear_fc1.bias", &[vir], 0.0),
                ("mlp.linear_fc2.weight", &[vh, vir], 0.2),
                ("mlp.linear_fc2.bias", &[vh], 0.0),
            ],
        );
        write_preproc(dir, ps, pt, sm);
    }

    write_st(&dir.join("model.safetensors"), &ts);
    fs::write(dir.join("config.json"), json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "tie_word_embeddings": true,
        "text_config": {
            "hidden_size": h, "vocab_size": v, "num_hidden_layers": 2, "max_position_embeddings": 256,
            "intermediate_size": ir, "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true,
            "full_attention_interval": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
            "mamba_ssm_dtype": "float32", "linear_num_key_heads": 2, "linear_key_head_dim": 32,
            "linear_num_value_heads": 2, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2] }
        },
        "vision_config": {
            "depth": 1, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
            "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 16
        }
    }).to_string()).unwrap();
}

fn write_preproc(dir: &Path, ps: usize, pt: usize, sm: usize) {
    let s = json!({ "patch_size": ps, "temporal_patch_size": pt, "merge_size": sm }).to_string();
    fs::write(dir.join("preprocessor_config.json"), s).unwrap();
}

fn qtype_of(r: &ArtifactReader, id: &str) -> QType {
    let part = &r.directory().bindings[id].parts[0];
    r.describe_tensor(part.object).unwrap().format
}

fn gpu_smoke(out: &Path) {
    if !device_count().is_ok_and(|n| n > 0) {
        return;
    }
    let eng = Engine::start(EngineOptions {
        artifact_path: out.to_path_buf(),
        kv_capacity: KvCapacityPolicy::explicit_capacity(64),
        ..EngineOptions::default()
    })
    .unwrap();
    let res = eng
        .generate(GenerationRequest::greedy(vec![1, 2], 2))
        .unwrap();
    assert_eq!(res.tokens.len(), 2);
    eng.shutdown();
}

#[test]
fn hf_quant_codecs_f32_fallback_and_vision_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("codecs_vis");
    let hf = tmp.join("hf");
    fs::create_dir_all(&hf).unwrap();
    build_dense_vlm_hf(&hf, true, true);

    for (dt, exp_q) in [
        ("fp8", QType::Fp8E4M3FnRowBf16),
        ("q4", QType::Q4G64Fp16),
        ("nvfp4", QType::Nvfp4Mul),
    ] {
        let out = tmp.join(format!("m_{dt}.infernix"));
        let c = run_convert(bin, &hf, &out, &["--dtype", dt]);
        assert!(
            c.status.success(),
            "{dt}: {}",
            String::from_utf8_lossy(&c.stderr)
        );
        let r = ArtifactReader::open(&out).unwrap();
        assert_eq!(qtype_of(&r, "text/token_embedding"), QType::Bf16);
        assert_eq!(qtype_of(&r, "text/layers/1/attention/query"), exp_q);
        assert_eq!(qtype_of(&r, "text/layers/0/gdn/z"), exp_q);
        assert_eq!(
            qtype_of(&r, "text/layers/0/gdn/query"),
            if dt == "nvfp4" { QType::Bf16 } else { exp_q }
        );
        assert!(r.directory().components.contains_key("vision"));
        gpu_smoke(&out);
        if dt == "fp8" && device_count().is_ok_and(|n| n > 0) {
            let ctx = CudaContext::new(0).unwrap();
            let opts = LoadOptions {
                vision: true,
                ..LoadOptions::default()
            };
            let cfg = parse_qwen3_5_config(r.directory(), &opts).unwrap();
            let store = ArtifactWeightStore::load_all(&ctx, &r, &[]).unwrap();
            let _vt =
                VisionTower::bind_qwen3_5(&store, r.directory(), cfg.vision.as_ref().unwrap(), 128)
                    .unwrap();
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hf_moe_fused_and_per_expert_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("moe");
    let hf = tmp.join("hf");
    fs::create_dir_all(&hf).unwrap();
    let (h, v, ne, ir, sh) = (128usize, 64usize, 4usize, 128usize, 128usize);
    let mut ts = Vec::new();
    push_pat_list(
        &mut ts,
        "",
        &[
            ("model.embed_tokens.weight", &[v, h], 0.5),
            ("model.norm.weight", &[h], 1.0),
            ("lm_head.weight", &[v, h], 0.5),
        ],
    );
    for l in 0..2usize {
        let lp = format!("model.layers.{l}.");
        push_pat_list(
            &mut ts,
            &lp,
            &[
                ("input_layernorm.weight", &[h], 1.0),
                ("post_attention_layernorm.weight", &[h], 1.0),
                ("self_attn.q_proj.weight", &[256, h], 0.3),
                ("self_attn.k_proj.weight", &[64, h], 0.3),
                ("self_attn.v_proj.weight", &[64, h], 0.3),
                ("self_attn.q_norm.weight", &[64], 1.0),
                ("self_attn.k_norm.weight", &[64], 1.0),
                ("self_attn.o_proj.weight", &[h, 128], 0.3),
                ("mlp.gate.weight", &[ne, h], 0.2),
                ("mlp.shared_expert_gate.weight", &[1, h], 0.2),
                ("mlp.shared_expert.gate_proj.weight", &[sh, h], 0.2),
                ("mlp.shared_expert.up_proj.weight", &[sh, h], 0.2),
                ("mlp.shared_expert.down_proj.weight", &[h, sh], 0.2),
            ],
        );
        if l == 0 {
            ts.push((
                format!("{lp}mlp.experts.gate_up_proj"),
                "BF16",
                vec![ne as u64, (2 * ir) as u64, h as u64],
                bf16_bytes(&pat(ne * 2 * ir * h, 0.2)),
            ));
            ts.push((
                format!("{lp}mlp.experts.down_proj"),
                "BF16",
                vec![ne as u64, h as u64, ir as u64],
                bf16_bytes(&pat(ne * h * ir, 0.2)),
            ));
        } else {
            for e in 0..ne {
                push_pat_list(
                    &mut ts,
                    &format!("{lp}mlp.experts.{e}."),
                    &[
                        ("gate_proj.weight", &[ir, h], 0.2),
                        ("up_proj.weight", &[ir, h], 0.2),
                        ("down_proj.weight", &[h, ir], 0.2),
                    ],
                );
            }
        }
    }
    write_st(&hf.join("model.safetensors"), &ts);
    fs::write(hf.join("config.json"), json!({
        "architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe", "tie_word_embeddings": false,
        "hidden_size": h, "vocab_size": v, "num_hidden_layers": 2, "max_position_embeddings": 256,
        "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true, "norm_topk_prob": true,
        "layer_types": ["full_attention", "full_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
        "num_experts": ne, "num_experts_per_tok": 2, "moe_intermediate_size": ir, "shared_expert_intermediate_size": sh,
        "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2] }
    }).to_string()).unwrap();

    let out = tmp.join("moe_q8.infernix");
    let c = run_convert(bin, &hf, &out, &["--dtype", "q8"]);
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let r = ArtifactReader::open(&out).unwrap();
    let d = r.directory();
    assert_eq!(
        qtype_of(&r, "text/layers/0/moe/experts/3/gate"),
        QType::Q8G32Fp16
    );
    assert_eq!(
        qtype_of(&r, "text/layers/1/moe/experts/2/down"),
        QType::Q8G32Fp16
    );
    assert_eq!(
        d.objects[d.bindings["text/layers/0/moe/experts/0/gate"].parts[0]
            .object
            .0]
            .id(),
        "text/layers/0/moe/experts/0/gate+up"
    );
    assert_eq!(
        d.objects[d.bindings["text/layers/0/moe/shared/gate"].parts[0]
            .object
            .0]
            .id(),
        "text/layers/0/moe/shared/gate+up"
    );
    assert!(
        d.uses.contains_key(&(
            "text/layers/0/moe/router".into(),
            "text/layers/0/ffn_input".into()
        )) && d.uses.contains_key(&(
            "text/layers/0/moe/experts/0/gate".into(),
            "text/layers/0/ffn_input".into()
        ))
    );
    gpu_smoke(&out);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hf_negative_rejections_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("neg");
    let hf = tmp.join("hf");
    fs::create_dir_all(&hf).unwrap();
    build_dense_vlm_hf(&hf, false, true);

    write_preproc(&hf, 99, 2, 2);
    assert!(
        !run_convert(bin, &hf, &tmp.join("bad_vis.infernix"), &[])
            .status
            .success()
    );
    write_preproc(&hf, 4, 2, 2);

    let orig_cfg: Value =
        serde_json::from_str(&fs::read_to_string(hf.join("config.json")).unwrap()).unwrap();
    for (label, key, val) in [
        ("hidden_act", "hidden_act", json!("gelu")),
        ("attention_bias", "attention_bias", json!(true)),
        ("untied", "tie_word_embeddings", json!(false)),
    ] {
        let mut bad = orig_cfg.clone();
        if label == "untied" {
            bad[key] = val;
        } else {
            bad["text_config"][key] = val;
        }
        fs::write(hf.join("config.json"), bad.to_string()).unwrap();
        assert!(
            !run_convert(bin, &hf, &tmp.join(format!("b_{label}.infernix")), &[])
                .status
                .success(),
            "{label}"
        );
    }
    fs::write(hf.join("config.json"), orig_cfg.to_string()).unwrap();

    for target_nan in ["linear_attn.conv1d.weight", "embed_tokens.weight"] {
        let st_raw =
            infernix_artifact::safetensors::SafetensorsFile::open(&hf.join("model.safetensors"))
                .unwrap();
        let mut ts = Vec::new();
        for (name, t) in st_raw.tensors() {
            let mut bytes = st_raw.read_raw(name).unwrap();
            if name.ends_with(target_nan) {
                bytes[0..2].copy_from_slice(&bf16::NAN.to_bits().to_le_bytes());
            }
            ts.push((name.clone(), "BF16", t.shape.clone(), bytes));
        }
        let sub = tmp.join(format!("nan_{}", target_nan.replace('.', "_")));
        fs::create_dir_all(&sub).unwrap();
        fs::copy(hf.join("config.json"), sub.join("config.json")).unwrap();
        fs::copy(
            hf.join("preprocessor_config.json"),
            sub.join("preprocessor_config.json"),
        )
        .unwrap();
        write_st(&sub.join("model.safetensors"), &ts);
        assert!(
            !run_convert(bin, &sub, &tmp.join(format!("{target_nan}.infernix")), &[])
                .status
                .success()
        );
    }
    let _ = fs::remove_dir_all(&tmp);
}
