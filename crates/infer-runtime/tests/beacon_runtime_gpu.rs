//! End-to-end `infer-runtime` GPU tests for Activation Beacon compression and Sink/Register KV eviction.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infer_artifact::beacon_sidecar::{BEACON_SIDECAR_FORMAT, BeaconSidecarConfig};
use infer_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infer_core::kv_format::KvCacheStorage;
use infer_core::weight::{QType, QuantLayout};
use infer_runtime::engine::Engine;
use infer_runtime::types::{BeaconPolicy, EngineOptions, GenerationRequest, KvCapacityPolicy};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = env::temp_dir().join(format!("infer_beacon_rt_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gen_bf16(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 2);
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((s >> 40) as f32) / 16_777_216.0 - 0.5;
        raw.extend_from_slice(&bf16::from_f32(u * scale).to_bits().to_le_bytes());
    }
    raw
}

fn gen_f32(len: usize, seed: u64, off: f32, scale: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 4);
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let u = ((s >> 40) as f32) / 16_777_216.0 - 0.5;
        raw.extend_from_slice(&(off + u * scale).to_le_bytes());
    }
    raw
}

fn write_mini_q35(path: &Path) {
    let (h, v) = (16u64, 32u64);
    let (mut specs, mut bindings, mut data) = (Vec::new(), Map::new(), Vec::new());
    let mut add = |id: &str, shape: Vec<u64>, format: QType, bytes: Vec<u8>| {
        specs.push(ObjectWriteSpec::Tensor {
            id: id.into(),
            shape,
            format,
            layout: QuantLayout::Contiguous,
        });
        bindings.insert(id.into(), json!({ "object": id }));
        data.push((id.to_owned(), bytes));
    };
    let mut bf = |id: &str, shape: Vec<u64>, seed: u64, scale: f32| {
        let len: usize = shape.iter().product::<u64>() as usize;
        add(id, shape, QType::Bf16, gen_bf16(len, seed, scale));
    };
    bf("text/token_embedding", vec![v, h], 1, 0.35);
    bf("text/output_head", vec![v, h], 2, 0.25);
    bf("text/final_norm", vec![h], 3, 0.1);
    for l in 0..2u64 {
        bf(&format!("text/layers/{l}/input_norm"), vec![h], 10 + l, 0.1);
        bf(&format!("text/layers/{l}/post_attention_norm"), vec![h], 20 + l, 0.1);
        bf(&format!("text/layers/{l}/mlp/gate"), vec![16, h], 70 + l, 0.2);
        bf(&format!("text/layers/{l}/mlp/up"), vec![16, h], 80 + l, 0.2);
        bf(&format!("text/layers/{l}/mlp/down"), vec![h, 16], 90 + l, 0.2);
    }
    bf("text/layers/0/gdn/query", vec![8, h], 31, 0.2);
    bf("text/layers/0/gdn/key", vec![8, h], 32, 0.2);
    bf("text/layers/0/gdn/value", vec![16, h], 33, 0.2);
    bf("text/layers/0/gdn/z", vec![16, h], 34, 0.2);
    bf("text/layers/0/gdn/a_projection", vec![4, h], 35, 0.2);
    bf("text/layers/0/gdn/b_projection", vec![4, h], 36, 0.2);
    drop(bf);
    add("text/layers/0/gdn/a_log", vec![4], QType::Fp32, gen_f32(4, 37, -1.0, 0.2));
    add("text/layers/0/gdn/dt_bias", vec![4], QType::Fp32, gen_f32(4, 38, 0.1, 0.2));
    let mut bf = |id: &str, shape: Vec<u64>, seed: u64, scale: f32| {
        let len: usize = shape.iter().product::<u64>() as usize;
        add(id, shape, QType::Bf16, gen_bf16(len, seed, scale));
    };
    bf("text/layers/0/gdn/convolution", vec![4, 32], 39, 0.2);
    bf("text/layers/0/gdn/norm", vec![4], 40, 0.15);
    bf("text/layers/0/gdn/output", vec![h, 16], 41, 0.2);
    bf("text/layers/1/attention/query", vec![32, h], 51, 0.2);
    bf("text/layers/1/attention/key", vec![16, h], 52, 0.2);
    bf("text/layers/1/attention/gate", vec![32, h], 53, 0.2);
    bf("text/layers/1/attention/value", vec![16, h], 54, 0.2);
    bf("text/layers/1/attention/query_norm", vec![8], 55, 0.1);
    bf("text/layers/1/attention/key_norm", vec![8], 56, 0.1);
    bf("text/layers/1/attention/output", vec![h, 32], 57, 0.2);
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
    let mut comps = Map::new();
    comps.insert("text".into(), json!({ "config": cfg }));
    let mut wr = ArtifactWriter::create(
        path,
        &specs,
        ArtifactWriteOptions {
            components: comps,
            bindings,
            ..ArtifactWriteOptions::default()
        },
    )
    .unwrap();
    for (id, bytes) in data {
        wr.write_object(&id, &bytes).unwrap();
    }
    wr.finish().unwrap();
}

fn write_sidecar(path: &Path) {
    let cfg = BeaconSidecarConfig {
        architecture: "qwen3_5".into(),
        hidden_size: 16,
        num_attention_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        default_interval: 12,
        supported_ratios: vec![2, 4],
        rope_free_beacon_keys: true,
        gated_attention: true,
        beacon_token_id: Some(31),
    };
    let tensors = [
        ("beacon_embedding", vec![1, 16], gen_bf16(16, 400, 0.25)),
        ("layers.0.q_proj.weight", vec![32, 16], gen_bf16(512, 401, 0.2)),
        ("layers.0.k_proj.weight", vec![16, 16], gen_bf16(256, 402, 0.2)),
        ("layers.0.v_proj.weight", vec![16, 16], gen_bf16(256, 403, 0.2)),
        ("layers.0.o_proj.weight", vec![16, 32], gen_bf16(512, 404, 0.2)),
        ("layers.0.gate_proj.weight", vec![32, 16], gen_bf16(512, 405, 0.2)),
        ("layers.0.q_norm.weight", vec![8], gen_bf16(8, 406, 0.1)),
        ("layers.0.k_norm.weight", vec![8], gen_bf16(8, 407, 0.1)),
    ];
    let mut off = 0usize;
    let mut hdr = Map::new();
    let mut meta = Map::new();
    meta.insert("format".into(), Value::String(BEACON_SIDECAR_FORMAT.into()));
    meta.insert("config".into(), Value::String(serde_json::to_string(&cfg).unwrap()));
    hdr.insert("__metadata__".into(), Value::Object(meta));
    for (n, s, d) in &tensors {
        hdr.insert((*n).to_owned(), json!({ "dtype": "BF16", "shape": s, "data_offsets": [off, off + d.len()] }));
        off += d.len();
    }
    let mut hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut out = Vec::from((hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    for (_, _, d) in tensors {
        out.extend_from_slice(&d);
    }
    fs::write(path, out).unwrap();
}

#[test]
fn engine_beacon_compression_sink_eviction_and_validation_gpu() {
    let dir = unique_tmp("rt");
    let model_path = dir.join("q35.infer");
    let sidecar_path = dir.join("beacon.safetensors");
    write_mini_q35(&model_path);
    write_sidecar(&sidecar_path);
    let long_prompt: Vec<i32> = (0..44).map(|i| (i % 30) + 1).collect();

    // 1. Unmodified model must error if beacon_ratio >= 2 is requested without adapter,
    //    and must succeed with zero-training Sink + Window eviction past max_seq (32).
    let base_eng = Engine::start(EngineOptions {
        artifact_path: model_path.clone(),
        concurrency: 1,
        kv_capacity: KvCapacityPolicy::explicit_capacity(32),
        kv_format: KvCacheStorage::BFloat16,
        ..EngineOptions::default()
    })
    .unwrap();
    let mut bad_req = GenerationRequest::greedy(long_prompt.clone(), 4);
    bad_req.beacon_ratio = Some(4);
    let err = base_eng.generate(bad_req).unwrap_err();
    assert!(err.to_string().contains("beacon-adapter"), "unexpected: {err}");

    let mut sink_req = GenerationRequest::greedy(long_prompt.clone(), 8);
    sink_req.kv_sink_tokens = Some(4);
    sink_req.kv_window_tokens = Some(16);
    let sink_res = base_eng.generate(sink_req).unwrap();
    assert_eq!(sink_res.tokens.len(), 8);
    assert!(sink_res.tokens.iter().all(|&t| (0..32).contains(&t)));
    assert!(base_eng.stats().kv_evictions > 0);
    base_eng.shutdown();

    // 2. Loaded --beacon-adapter compresses 44-token prompt (>32 max_seq) across intervals.
    let beacon_eng = Engine::start(EngineOptions {
        artifact_path: model_path,
        concurrency: 1,
        kv_capacity: KvCapacityPolicy::explicit_capacity(32),
        kv_format: KvCacheStorage::BFloat16,
        beacon: BeaconPolicy {
            adapter_path: Some(sidecar_path),
            interval: 12,
            ratio: 4,
            ..BeaconPolicy::default()
        },
        ..EngineOptions::default()
    })
    .unwrap();
    let b_res = beacon_eng.generate(GenerationRequest::greedy(long_prompt, 4)).unwrap();
    assert_eq!(b_res.tokens.len(), 4);
    assert!(b_res.tokens.iter().all(|&t| (0..32).contains(&t)));
    assert!(beacon_eng.stats().beacon_compressed_tokens > 0);
    beacon_eng.shutdown();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_qwen35_9b_sink_window_eviction_gpu() {
    let live_path = [
        "/home/davidjackson/models/Qwen3.5-9B-nvfp4.infer",
        "/home/davidjackson/models/Qwen3.5-9B-nvfp4.infernix",
    ]
    .into_iter()
    .map(Path::new)
    .find(|p| p.exists());
    let Some(live_path) = live_path else {
        return;
    };
    let eng = Engine::start(EngineOptions {
        artifact_path: live_path.to_path_buf(),
        concurrency: 1,
        kv_capacity: KvCapacityPolicy::explicit_capacity(64),
        kv_format: KvCacheStorage::BFloat16,
        beacon: BeaconPolicy {
            kv_sink_tokens: 4,
            kv_window_tokens: 32,
            ..BeaconPolicy::default()
        },
        ..EngineOptions::default()
    })
    .unwrap();
    let prompt: Vec<i32> = (0..68).map(|i| 100 + (i % 500)).collect();
    let res = eng.generate(GenerationRequest::greedy(prompt, 8)).unwrap();
    assert_eq!(res.tokens.len(), 8);
    assert!(res.tokens.iter().all(|&t| t >= 0));
    assert!(eng.stats().kv_evictions > 0);
    eng.shutdown();
}
