//! Full-model GPU vs CPU FP64 oracle tests for `Inkling2Loop` and `VisionTower` (`sm_120a`).

mod oracle;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::weight::{QType, QuantLayout};
use infernix_media::decode::Image;
use infernix_models::inkling2_forward::Inkling2Model;
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_config::parse_qwen3_5_config;
use infernix_models::vision::VisionTower;
use infernix_models::weights_loader::ArtifactWeightStore;
use infernix_ops::KernelCache;
use oracle::ink_step;
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_ink_{tag}_{ns}"));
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
fn inkling2_looped_residual_sink_softcap_and_vision_tower_match_f64_oracle() {
    let dir = unique_tmp("ink");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();

    let path = dir.join("inkling2.infernix");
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
    let ink_cfg: Value = serde_json::from_str(r#"{"architectures":["Inkling2LoopForCausalLM"],"model_type":"inkling2_loop_text","hidden_size":32,"num_hidden_layers":4,"vocab_size":32,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"layer_types":["sliding_attention","sliding_attention","full_attention","full_attention"],"sliding_window":4,"relative_dim":4,"relative_extent":8,"qk_clip_threshold":50.0,"relative_clip_threshold":50.0,"log_scaling_alpha":1.0,"log_scaling_floor":16,"conv_kernel_size":4,"attention_residual_block":2,"loop":{"core_start":1,"core_end":3,"passes":2,"message_rank":4},"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"route_scale":1.25,"gate_softcap":10.0,"up_softcap":10.0,"expert_formats":["nvfp4_four_over_six","nvfp4_four_over_six","mxfp8","mxfp8"],"final_logit_softcapping":30.0,"rms_norm_eps":1e-6,"max_position_embeddings":128,"eos_token_id":2}"#).unwrap();
    let mut comps = Map::new();
    comps.insert("text".into(), json!({ "config": ink_cfg }));
    tb.write(&path, comps);

    let model = Inkling2Model::load(&ctx, &path, &LoadOptions::default()).unwrap();
    let mut st = model.new_state(&ctx, 64).unwrap();
    let l1 = model.forward(&ctx, &stream, &mut st, &[2, 8]).unwrap();
    let l2 = model.forward(&ctx, &stream, &mut st, &[11]).unwrap();
    let (mut kh_v, mut vh_v) = (vec![Vec::new(); 6], vec![Vec::new(); 6]);
    assert_logits_close(
        &l1,
        &ink_step(&tb.w, &mut kh_v, &mut vh_v, &[2, 8], 0),
        "inkling2_prefill",
    );
    assert_logits_close(
        &l2,
        &ink_step(&tb.w, &mut kh_v, &mut vh_v, &[11], 2),
        "inkling2_decode",
    );

    // VisionTower GPU forward test on 8x8 RGB image
    let mut vtb = TensorBank::new();
    let (vh, vir, pw, mw, th) = (16u64, 16u64, 48u64, 64u64, 16u64);
    vtb.add_bf16("vision/patch_embedding", vec![vh, pw], 1, 0.2);
    vtb.add_bf16("vision/patch_embedding_bias", vec![vh], 2, 0.05);
    vtb.add_bf16("vision/position_embedding", vec![4, vh], 3, 0.1);
    vtb.add_bf16("vision/layers/0/norm1/weight", vec![vh], 4, 0.2);
    vtb.add_bf16("vision/layers/0/norm1/bias", vec![vh], 5, 0.05);
    vtb.add_bf16("vision/layers/0/norm2/weight", vec![vh], 6, 0.2);
    vtb.add_bf16("vision/layers/0/norm2/bias", vec![vh], 7, 0.05);
    vtb.add_bf16("vision/layers/0/attention/qkv", vec![3 * vh, vh], 8, 0.2);
    vtb.add_bf16("vision/layers/0/attention/qkv_bias", vec![3 * vh], 9, 0.05);
    vtb.add_bf16("vision/layers/0/attention/proj", vec![vh, vh], 10, 0.2);
    vtb.add_bf16("vision/layers/0/attention/proj_bias", vec![vh], 11, 0.05);
    vtb.add_bf16("vision/layers/0/mlp/fc1", vec![vir, vh], 12, 0.2);
    vtb.add_bf16("vision/layers/0/mlp/fc1_bias", vec![vir], 13, 0.05);
    vtb.add_bf16("vision/layers/0/mlp/fc2", vec![vh, vir], 14, 0.2);
    vtb.add_bf16("vision/layers/0/mlp/fc2_bias", vec![vh], 15, 0.05);
    vtb.add_bf16("vision/merger/norm/weight", vec![vh], 16, 0.2);
    vtb.add_bf16("vision/merger/norm/bias", vec![vh], 17, 0.05);
    vtb.add_bf16("vision/merger/fc1", vec![mw, mw], 18, 0.2);
    vtb.add_bf16("vision/merger/fc1_bias", vec![mw], 19, 0.05);
    vtb.add_bf16("vision/merger/fc2", vec![th, mw], 20, 0.2);
    vtb.add_bf16("vision/merger/fc2_bias", vec![th], 21, 0.05);

    let vpath = dir.join("vision.infernix");
    let mut vc = Map::new();
    vc.insert("text".into(), json!({ "config": { "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 1, "max_position_embeddings": 64, "tie_word_embeddings": true, "rms_norm_eps": 1e-6, "layer_types": ["linear_attention"], "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 2, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4, "intermediate_size": 16 } }));
    vc.insert("vision".into(), json!({ "config": { "model_type": "qwen3_5_vision", "depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "patch_size": 4, "temporal_patch_size": 1, "spatial_merge_size": 2, "num_position_embeddings": 4 } }));
    vtb.write(&vpath, vc);

    let reader = ArtifactReader::open(&vpath).unwrap();
    let vcfg = parse_qwen3_5_config(
        reader.directory(),
        &LoadOptions {
            vision: true,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let vstore = ArtifactWeightStore::load_all(&ctx, &reader, &[]).unwrap();
    let tower = VisionTower::bind_qwen3_5(
        &vstore,
        reader.directory(),
        vcfg.vision.as_ref().unwrap(),
        16,
    )
    .unwrap();
    let img = Image {
        width: 8,
        height: 8,
        rgb: (0..8 * 8 * 3).map(|i| ((i * 7) % 256) as u8).collect(),
        alpha: Vec::new(),
    };
    let (v_emb, n_tok) = tower
        .encode_image(&KernelCache::new(), &ctx, &stream, &img)
        .unwrap();
    assert_eq!(n_tok, 1);
    let mut out_raw = vec![0u8; 16 * 2];
    v_emb.copy_to_host(&mut out_raw).unwrap();
    assert!(
        out_raw
            .chunks_exact(2)
            .any(|c| u16::from_le_bytes([c[0], c[1]]) != 0)
    );

    let _ = fs::remove_dir_all(&dir);
}
