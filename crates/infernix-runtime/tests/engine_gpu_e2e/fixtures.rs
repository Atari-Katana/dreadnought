use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::weight::{QType, QuantLayout};
use serde_json::{Map, Value, json};

pub fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_rt_gpu_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TensorBank {
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    data: Vec<(String, Vec<u8>)>,
}

impl TensorBank {
    fn new() -> Self {
        Self {
            specs: Vec::new(),
            bindings: Map::new(),
            data: Vec::new(),
        }
    }
    fn add_bf16(&mut self, name: &str, shape: Vec<u64>, seed: u64, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 2);
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale);
            raw.extend_from_slice(&b.to_bits().to_le_bytes());
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
    }
    fn add_f32(&mut self, name: &str, shape: Vec<u64>, seed: u64, off: f32, scale: f32) {
        let len: usize = shape.iter().product::<u64>() as usize;
        let mut raw = Vec::with_capacity(len * 4);
        let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        for _ in 0..len {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v = off + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: QType::Fp32,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
    }
    fn write(&self, path: &Path, text_cfg: Value) {
        let mut comps = Map::new();
        comps.insert("text".into(), json!({ "config": text_cfg }));
        let opts = ArtifactWriteOptions {
            components: comps,
            bindings: self.bindings.clone(),
            ..ArtifactWriteOptions::default()
        };
        let mut wr = ArtifactWriter::create(path, &self.specs, opts).unwrap();
        for (id, bytes) in &self.data {
            wr.write_object(id, bytes).unwrap();
        }
        wr.finish().unwrap();
    }
}

pub fn write_q35_artifact(path: &Path) {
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
    }
    let cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "max_position_embeddings": 256,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 0, 0] },
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "intermediate_size": 16
    });
    tb.write(path, cfg);
}

pub fn write_inkling2_artifact(path: &Path) {
    let mut tb = TensorBank::new();
    let (h, v, nh, nkv, hd, ne, ir, mr) = (32u64, 32u64, 4u64, 2u64, 8u64, 4u64, 32u64, 4u64);
    tb.add_bf16("text/token_embedding", vec![v, h], 1, 0.25);
    tb.add_bf16("text/final_norm", vec![h], 2, 0.2);
    tb.add_bf16("text/output_head", vec![v, h], 3, 0.25);
    for l in 0..4u64 {
        let p = format!("text/layers/{l}/");
        tb.add_bf16(&format!("{p}attention_norm"), vec![h], 10 + l, 0.2);
        tb.add_bf16(&format!("{p}mlp_norm"), vec![h], 20 + l, 0.2);
        if l > 0 {
            tb.add_f32(
                &format!("{p}attention_mix_query"),
                vec![h],
                30 + l,
                0.0,
                0.2,
            );
        }
        tb.add_f32(&format!("{p}mlp_mix_query"), vec![h], 40 + l, 0.0, 0.2);
        tb.add_bf16(
            &format!("{p}attention/query"),
            vec![nh * hd, h],
            50 + l,
            0.25,
        );
        tb.add_bf16(
            &format!("{p}attention/gate"),
            vec![nh * hd, h],
            60 + l,
            0.25,
        );
        tb.add_bf16(
            &format!("{p}attention/key"),
            vec![nkv * hd, h],
            70 + l,
            0.25,
        );
        tb.add_bf16(
            &format!("{p}attention/value"),
            vec![nkv * hd, h],
            80 + l,
            0.25,
        );
        tb.add_f32(&format!("{p}attention/sink"), vec![nh], 90 + l, 0.0, 0.5);
        tb.add_bf16(
            &format!("{p}attention/output"),
            vec![h, nh * hd],
            100 + l,
            0.25,
        );
        if l == 1 || l == 2 {
            tb.add_bf16(
                &format!("{p}messages/mlp/down"),
                vec![mr, 2 * h],
                110 + l,
                0.2,
            );
            tb.add_bf16(
                &format!("{p}messages/mlp/forget"),
                vec![h, mr],
                120 + l,
                0.2,
            );
            tb.add_bf16(&format!("{p}messages/mlp/gain"), vec![h, mr], 130 + l, 0.2);
        }
        tb.add_bf16(&format!("{p}moe/router"), vec![ne, h], 140 + l, 0.25);
        tb.add_f32(&format!("{p}moe/router_bias"), vec![ne], 150 + l, 0.0, 0.1);
        for e in 0..ne {
            tb.add_bf16(
                &format!("{p}moe/experts/{e}/gate"),
                vec![ir, h],
                200 + l * 10 + e,
                0.2,
            );
            tb.add_bf16(
                &format!("{p}moe/experts/{e}/up"),
                vec![ir, h],
                250 + l * 10 + e,
                0.2,
            );
            tb.add_bf16(
                &format!("{p}moe/experts/{e}/down"),
                vec![h, ir],
                300 + l * 10 + e,
                0.2,
            );
        }
    }
    let cfg: Value = serde_json::from_str(r#"{"architectures":["Inkling2LoopForCausalLM"],"model_type":"inkling2_loop_text","hidden_size":32,"num_hidden_layers":4,"vocab_size":32,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"layer_types":["sliding_attention","sliding_attention","full_attention","full_attention"],"sliding_window":4,"relative_dim":4,"relative_extent":8,"qk_clip_threshold":50.0,"relative_clip_threshold":50.0,"log_scaling_alpha":1.0,"log_scaling_floor":16,"conv_kernel_size":4,"attention_residual_block":2,"loop":{"core_start":1,"core_end":3,"passes":2,"message_rank":4},"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"route_scale":1.25,"gate_softcap":10.0,"up_softcap":10.0,"expert_formats":["nvfp4_four_over_six","nvfp4_four_over_six","mxfp8","mxfp8"],"final_logit_softcapping":30.0,"rms_norm_eps":1e-6,"max_position_embeddings":256,"eos_token_id":2}"#).unwrap();
    tb.write(path, cfg);
}
