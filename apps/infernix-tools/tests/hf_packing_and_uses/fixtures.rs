//! Synthetic Dense/VLM Hugging Face builder and assertion helpers for `hf_packing_and_uses`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use half::bf16;
use infernix_artifact::schema::{ActivationPolicy, Directory};
use serde_json::{Map, Value, json};

pub fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infernix_hf_pack_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

pub fn pat(len: usize, s: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.01 * s)
        .collect()
}

fn push_bf16(
    ts: &mut Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    pfx: &str,
    items: &[(&str, &[usize], f32)],
) {
    for &(name, sh, sd) in items {
        let vals = if sh.len() == 1 && sd == 1.0 {
            vec![1.0; sh[0]]
        } else {
            pat(sh.iter().product(), sd)
        };
        let shape: Vec<u64> = sh.iter().map(|&x| x as u64).collect();
        ts.push((format!("{pfx}{name}"), "BF16", shape, bf16_bytes(&vals)));
    }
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

pub fn build_dense_vlm(dir: &Path) {
    let (h, v, ir) = (128usize, 64usize, 256usize);
    let (vh, vir, ps, pt, sm, np) = (64usize, 128usize, 4usize, 2usize, 2usize, 16usize);
    let mut ts = Vec::new();
    let pfx = "model.language_model.";
    push_bf16(
        &mut ts,
        pfx,
        &[
            ("embed_tokens.weight", &[v, h], 0.8),
            ("norm.weight", &[h], 1.0),
        ],
    );
    push_bf16(
        &mut ts,
        &format!("{pfx}layers.0."),
        &[
            ("input_layernorm.weight", &[h], 1.0),
            ("post_attention_layernorm.weight", &[h], 1.0),
            ("linear_attn.A_log", &[2], 0.2),
            ("linear_attn.dt_bias", &[2], 0.2),
            ("linear_attn.conv1d.weight", &[256, 1, 4], 0.2),
            ("linear_attn.in_proj_qkv.weight", &[256, h], 0.4),
            ("linear_attn.in_proj_z.weight", &[128, h], 0.4),
            ("linear_attn.in_proj_a.weight", &[2, h], 0.4),
            ("linear_attn.in_proj_b.weight", &[2, h], 0.4),
            ("linear_attn.norm.weight", &[64], 1.0),
            ("linear_attn.out_proj.weight", &[h, 128], 0.3),
            ("mlp.gate_proj.weight", &[ir, h], 0.3),
            ("mlp.up_proj.weight", &[ir, h], 0.3),
            ("mlp.down_proj.weight", &[h, ir], 0.3),
        ],
    );
    push_bf16(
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
    let (pw, mw) = (3 * pt * ps * ps, sm * sm * vh);
    ts.push((
        "model.visual.patch_embed.proj.weight".into(),
        "BF16",
        vec![vh as u64, 3, pt as u64, ps as u64, ps as u64],
        bf16_bytes(&pat(vh * pw, 0.2)),
    ));
    push_bf16(
        &mut ts,
        "model.visual.",
        &[
            ("patch_embed.proj.bias", &[vh], 0.0),
            ("pos_embed.weight", &[np, vh], 0.1),
            ("merger.norm.weight", &[vh], 1.0),
            ("merger.norm.bias", &[vh], 0.0),
            ("merger.linear_fc1.weight", &[mw, mw], 0.2),
            ("merger.linear_fc1.bias", &[mw], 0.0),
            ("merger.linear_fc2.weight", &[h, mw], 0.2),
            ("merger.linear_fc2.bias", &[h], 0.0),
        ],
    );
    push_bf16(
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
    write_st(&dir.join("model.safetensors"), &ts);
    fs::write(
        dir.join("preprocessor_config.json"),
        json!({ "patch_size": ps, "temporal_patch_size": pt, "merge_size": sm }).to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("config.json"),
        json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "hidden_size": h, "vocab_size": v, "num_hidden_layers": 2, "max_position_embeddings": 256,
                "intermediate_size": ir, "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true,
                "full_attention_interval": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
                "mamba_ssm_dtype": "float32", "linear_num_key_heads": 2, "linear_key_head_dim": 32,
                "linear_num_value_heads": 2, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
                "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2] }
            },
            "vision_config": {
                "depth": 1, "hidden_size": vh, "intermediate_size": vir, "num_heads": 4,
                "patch_size": ps, "temporal_patch_size": pt, "spatial_merge_size": sm, "num_position_embeddings": np
            }
        })
        .to_string(),
    )
    .unwrap();
}

pub fn assert_part(dir: &Directory, param: &str, expected_obj: &str, begin: u64, end: u64) {
    let b = &dir.bindings[param];
    assert_eq!(b.parts.len(), 1, "{param}");
    assert_eq!(
        dir.objects[b.parts[0].object.0].id(),
        expected_obj,
        "{param}"
    );
    assert_eq!((b.parts[0].begin, b.parts[0].end), (begin, end), "{param}");
}

pub fn assert_use(dir: &Directory, param: &str, input: &str) {
    let u = dir
        .uses
        .get(&(param.to_owned(), input.to_owned()))
        .unwrap_or_else(|| panic!("missing Use {param}@{input}"));
    assert_eq!(u.activation_policy, Some(ActivationPolicy::A16Only));
}
