//! Real RTX 5060 Ti parity test for `Qwen3_5Model` steady-state `T=1` CUDA Graph decode
//! across both `BFloat16` and `Fp8E4M3Row256` KV caches and across the `128`-token Split-K boundary.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use serde_json::{Map, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_dg_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gen_bf16(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 2);
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale);
        raw.extend_from_slice(&b.to_bits().to_le_bytes());
    }
    raw
}

fn gen_f32(len: usize, seed: u64, off: f32, scale: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 4);
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let v = off + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale;
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

fn build_hybrid_q35_artifact(path: &Path) {
    let (h, v, nh, nkv, hd, ir) = (32u64, 64u64, 4u64, 2u64, 256u64, 64u64);
    let (qw, kw) = (nh * hd, nkv * hd);
    let mut specs = Vec::new();
    let mut bindings = Map::new();
    let mut data = BTreeMap::<String, Vec<u8>>::new();

    let mut add = |name: &str, shape: Vec<u64>, fmt: QType, raw: Vec<u8>| {
        specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: fmt,
            layout: QuantLayout::Contiguous,
        });
        bindings.insert(name.into(), json!({ "object": name }));
        data.insert(name.into(), raw);
    };

    add(
        "text/token_embedding",
        vec![v, h],
        QType::Bf16,
        gen_bf16((v * h) as usize, 1, 0.3),
    );
    add(
        "text/output_head",
        vec![v, h],
        QType::Bf16,
        gen_bf16((v * h) as usize, 2, 0.25),
    );
    add(
        "text/final_norm",
        vec![h],
        QType::Bf16,
        gen_bf16(h as usize, 3, 0.1),
    );

    for l in 0..2usize {
        add(
            &format!("text/layers/{l}/input_norm"),
            vec![h],
            QType::Bf16,
            gen_bf16(h as usize, 10 + l as u64, 0.1),
        );
        add(
            &format!("text/layers/{l}/post_attention_norm"),
            vec![h],
            QType::Bf16,
            gen_bf16(h as usize, 20 + l as u64, 0.1),
        );
        if l == 0 {
            for (k, sh, sd, sc) in [
                ("query", vec![16, h], 31, 0.2),
                ("key", vec![16, h], 32, 0.2),
                ("value", vec![32, h], 33, 0.2),
                ("z", vec![32, h], 34, 0.2),
                ("a_projection", vec![4, h], 35, 0.2),
                ("b_projection", vec![4, h], 36, 0.2),
                ("convolution", vec![4, 64], 39, 0.15),
                ("norm", vec![8], 40, 0.2),
                ("output", vec![h, 32], 41, 0.2),
            ] {
                let n = sh.iter().product::<u64>() as usize;
                add(
                    &format!("text/layers/0/gdn/{k}"),
                    sh,
                    QType::Bf16,
                    gen_bf16(n, sd, sc),
                );
            }
            add(
                "text/layers/0/gdn/a_log",
                vec![4],
                QType::Fp32,
                gen_f32(4, 37, -1.0, 0.2),
            );
            add(
                "text/layers/0/gdn/dt_bias",
                vec![4],
                QType::Fp32,
                gen_f32(4, 38, 0.1, 0.2),
            );
        } else {
            for (k, sh, sd, sc) in [
                ("query", vec![qw, h], 51, 0.2),
                ("key", vec![kw, h], 52, 0.2),
                ("gate", vec![qw, h], 53, 0.2),
                ("value", vec![kw, h], 54, 0.2),
                ("query_norm", vec![hd], 55, 0.1),
                ("key_norm", vec![hd], 56, 0.1),
                ("output", vec![h, qw], 57, 0.2),
            ] {
                let n = sh.iter().product::<u64>() as usize;
                add(
                    &format!("text/layers/1/attention/{k}"),
                    sh,
                    QType::Bf16,
                    gen_bf16(n, sd, sc),
                );
            }
        }
        add(
            &format!("text/layers/{l}/mlp/gate"),
            vec![ir, h],
            QType::Bf16,
            gen_bf16((ir * h) as usize, 70 + l as u64, 0.2),
        );
        add(
            &format!("text/layers/{l}/mlp/up"),
            vec![ir, h],
            QType::Bf16,
            gen_bf16((ir * h) as usize, 80 + l as u64, 0.2),
        );
        add(
            &format!("text/layers/{l}/mlp/down"),
            vec![h, ir],
            QType::Bf16,
            gen_bf16((h * ir) as usize, 90 + l as u64, 0.2),
        );
    }

    let text_cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
        "hidden_size": h, "vocab_size": v, "num_hidden_layers": 2, "max_position_embeddings": 256,
        "tie_word_embeddings": false, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [64, 0, 0] },
        "linear_num_key_heads": 2, "linear_key_head_dim": 8,
        "linear_num_value_heads": 4, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
        "intermediate_size": ir
    });
    let mut components = Map::new();
    components.insert("text".into(), json!({ "config": text_cfg }));
    let opts = ArtifactWriteOptions {
        components,
        bindings,
        ..ArtifactWriteOptions::default()
    };
    let mut w = ArtifactWriter::create(path, &specs, opts).unwrap();
    for (id, bytes) in &data {
        w.write_object(id, bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn qwen3_5_decode_graph_matches_plain_across_splitk_and_kv_codecs() {
    let dir = unique_tmp("q35_graph");
    let path = dir.join("q35_graph.infernix");
    build_hybrid_q35_artifact(&path);

    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let model = Qwen3_5Model::load(&ctx, &path, &LoadOptions::default()).unwrap();
    let prompt: Vec<i32> = (0..125).map(|i| (i * 7 + 3) % 64).collect();

    for storage in [KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256] {
        let mut s_graph = model.new_state_with_kv(&ctx, 256, storage).unwrap();
        let mut s_plain = model.new_state_with_kv(&ctx, 256, storage).unwrap();
        s_plain.decode_graph.disabled = true;

        let lg_p = model
            .forward_last(&ctx, &stream, &mut s_graph, &prompt, None, false)
            .unwrap();
        let lp_p = model
            .forward_last(&ctx, &stream, &mut s_plain, &prompt, None, false)
            .unwrap();
        assert_eq!(lg_p, lp_p);

        // Decode 8 T=1 steps crossing past_len 125 -> 133 (num_splits transitions 1 -> 4).
        let mut cur_tok = 5i32;
        for step in 0..8usize {
            let lg = model
                .forward_last(&ctx, &stream, &mut s_graph, &[cur_tok], None, false)
                .unwrap();
            let lp = model
                .forward_last(&ctx, &stream, &mut s_plain, &[cur_tok], None, false)
                .unwrap();
            let max_err = lg
                .iter()
                .zip(lp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= 1e-4,
                "decode graph mismatch storage={storage:?} step={step}: max_err={max_err}"
            );
            cur_tok = ((cur_tok * 13 + step as i32) % 64).abs();
        }
        assert!(
            s_graph.decode_graph.cached.is_some(),
            "expected CUDA graph to be captured and cached for {storage:?}"
        );

        // Verify forward_sample_next reuses captured graph accurately.
        let (gt, glp) = model
            .forward_sample_next(
                &ctx,
                &stream,
                &mut s_graph,
                &[cur_tok],
                false,
                0.0,
                0,
                1.0,
                0.0,
                1,
            )
            .unwrap();
        let (pt, plp) = model
            .forward_sample_next(
                &ctx,
                &stream,
                &mut s_plain,
                &[cur_tok],
                false,
                0.0,
                0,
                1.0,
                0.0,
                1,
            )
            .unwrap();
        assert_eq!(gt, pt);
        assert!((glp - plp).abs() <= 1e-4);
    }

    let _ = fs::remove_dir_all(&dir);
}
