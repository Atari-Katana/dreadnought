//! GPU tests for Activation Beacon interval compression and Sink/Register KV eviction in `infernix-models`.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::beacon_sidecar::{BEACON_SIDECAR_FORMAT, BeaconSidecarConfig};
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_beacon_mdl_{tag}_{ns}"));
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

fn build_mini_q35_artifact(path: &std::path::Path) {
    let (h, v) = (16u64, 32u64);
    let mut specs = Vec::new();
    let mut bindings = Map::new();
    let mut data = Vec::new();
    let mut push = |name: &str, shape: Vec<u64>, format: QType, bytes: Vec<u8>| {
        specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format,
            layout: QuantLayout::Contiguous,
        });
        bindings.insert(name.into(), json!({ "object": name }));
        data.push((name.to_owned(), bytes));
    };
    let mut push_bf16 = |name: &str, shape: Vec<u64>, seed: u64, scale: f32| {
        let len: usize = shape.iter().product::<u64>() as usize;
        push(name, shape, QType::Bf16, gen_bf16(len, seed, scale));
    };

    push_bf16("text/token_embedding", vec![v, h], 1, 0.3);
    push_bf16("text/output_head", vec![v, h], 2, 0.25);
    push_bf16("text/final_norm", vec![h], 3, 0.1);
    for l in 0..2 {
        push_bf16(&format!("text/layers/{l}/input_norm"), vec![h], 10 + l, 0.1);
        push_bf16(
            &format!("text/layers/{l}/post_attention_norm"),
            vec![h],
            20 + l,
            0.1,
        );
        push_bf16(
            &format!("text/layers/{l}/mlp/gate"),
            vec![16, h],
            70 + l,
            0.2,
        );
        push_bf16(&format!("text/layers/{l}/mlp/up"), vec![16, h], 80 + l, 0.2);
        push_bf16(
            &format!("text/layers/{l}/mlp/down"),
            vec![h, 16],
            90 + l,
            0.2,
        );
    }
    push_bf16("text/layers/0/gdn/query", vec![8, h], 31, 0.2);
    push_bf16("text/layers/0/gdn/key", vec![8, h], 32, 0.2);
    push_bf16("text/layers/0/gdn/value", vec![16, h], 33, 0.2);
    push_bf16("text/layers/0/gdn/z", vec![16, h], 34, 0.2);
    push_bf16("text/layers/0/gdn/a_projection", vec![4, h], 35, 0.2);
    push_bf16("text/layers/0/gdn/b_projection", vec![4, h], 36, 0.2);
    drop(push_bf16);
    push(
        "text/layers/0/gdn/a_log",
        vec![4],
        QType::Fp32,
        gen_f32(4, 37, -1.0, 0.2),
    );
    push(
        "text/layers/0/gdn/dt_bias",
        vec![4],
        QType::Fp32,
        gen_f32(4, 38, 0.1, 0.2),
    );
    let mut push_bf16 = |name: &str, shape: Vec<u64>, seed: u64, scale: f32| {
        let len: usize = shape.iter().product::<u64>() as usize;
        push(name, shape, QType::Bf16, gen_bf16(len, seed, scale));
    };
    push_bf16("text/layers/0/gdn/convolution", vec![4, 32], 39, 0.2);
    push_bf16("text/layers/0/gdn/norm", vec![4], 40, 0.15);
    push_bf16("text/layers/0/gdn/output", vec![h, 16], 41, 0.2);
    push_bf16("text/layers/1/attention/query", vec![32, h], 51, 0.2);
    push_bf16("text/layers/1/attention/key", vec![16, h], 52, 0.2);
    push_bf16("text/layers/1/attention/gate", vec![32, h], 53, 0.2);
    push_bf16("text/layers/1/attention/value", vec![16, h], 54, 0.2);
    push_bf16("text/layers/1/attention/query_norm", vec![8], 55, 0.1);
    push_bf16("text/layers/1/attention/key_norm", vec![8], 56, 0.1);
    push_bf16("text/layers/1/attention/output", vec![h, 32], 57, 0.2);

    let text_cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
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
    let mut components = Map::new();
    components.insert("text".into(), json!({ "config": text_cfg }));
    let opts = ArtifactWriteOptions {
        components,
        bindings,
        ..ArtifactWriteOptions::default()
    };
    let mut w = ArtifactWriter::create(path, &specs, opts).unwrap();
    for (id, bytes) in data {
        w.write_object(&id, &bytes).unwrap();
    }
    w.finish().unwrap();
}

fn write_beacon_sidecar(path: &std::path::Path) {
    let cfg = BeaconSidecarConfig {
        architecture: "qwen3_5".to_owned(),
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
    let tensors: [(&str, Vec<usize>, Vec<u8>); 8] = [
        ("beacon_embedding", vec![1, 16], gen_bf16(16, 400, 0.25)),
        (
            "layers.0.q_proj.weight",
            vec![32, 16],
            gen_bf16(32 * 16, 401, 0.2),
        ),
        (
            "layers.0.k_proj.weight",
            vec![16, 16],
            gen_bf16(16 * 16, 402, 0.2),
        ),
        (
            "layers.0.v_proj.weight",
            vec![16, 16],
            gen_bf16(16 * 16, 403, 0.2),
        ),
        (
            "layers.0.o_proj.weight",
            vec![16, 32],
            gen_bf16(16 * 32, 404, 0.2),
        ),
        (
            "layers.0.gate_proj.weight",
            vec![32, 16],
            gen_bf16(32 * 16, 405, 0.2),
        ),
        ("layers.0.q_norm.weight", vec![8], gen_bf16(8, 406, 0.1)),
        ("layers.0.k_norm.weight", vec![8], gen_bf16(8, 407, 0.1)),
    ];
    let mut offset = 0usize;
    let mut hdr = Map::new();
    let mut meta = Map::new();
    meta.insert("format".into(), Value::String(BEACON_SIDECAR_FORMAT.into()));
    meta.insert(
        "config".into(),
        Value::String(serde_json::to_string(&cfg).unwrap()),
    );
    hdr.insert("__metadata__".into(), Value::Object(meta));
    for (name, shape, data) in &tensors {
        hdr.insert((*name).to_owned(), json!({ "dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + data.len()] }));
        offset += data.len();
    }
    let mut hbytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    while !hbytes.len().is_multiple_of(8) {
        hbytes.push(b' ');
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    for (_, _, d) in tensors {
        out.extend_from_slice(&d);
    }
    fs::write(path, out).unwrap();
}

#[test]
fn gpu_qwen35_beacon_compression_and_sink_eviction_extend_past_max_seq() {
    let dir = unique_tmp("beacon_mdl");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();

    let model_path = dir.join("q35.infernix");
    build_mini_q35_artifact(&model_path);
    let sidecar_path = dir.join("beacon.safetensors");
    write_beacon_sidecar(&sidecar_path);

    // Without beacon adapter, compression must error explicitly (no fake weights).
    let base_model = Qwen3_5Model::load(&ctx, &model_path, &LoadOptions::default()).unwrap();
    let mut base_st = base_model.new_state(&ctx, 20).unwrap();
    let err = base_model
        .compress_interval_with_beacons(&ctx, &stream, &mut base_st, &[1, 2, 3, 4], 2, false)
        .unwrap_err();
    assert!(err.to_string().contains("beacon-adapter"));

    // Sink/Register KV eviction works on unmodified base model (BF16) and quantized PagedKvLayer!
    let mut st_sink = base_model
        .new_state_with_kv(&ctx, 16, KvCacheStorage::BFloat16)
        .unwrap();
    let _ = base_model
        .forward_last(
            &ctx,
            &stream,
            &mut st_sink,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            None,
            false,
        )
        .unwrap();
    let new_len = base_model
        .evict_kv_with_sink(&ctx, &stream, &mut st_sink, 2, 4)
        .unwrap();
    assert_eq!(new_len, 6);
    assert_eq!(st_sink.past_len, 6);
    assert_eq!(st_sink.logical_pos(), 10);
    let logits = base_model
        .forward_last(&ctx, &stream, &mut st_sink, &[11], None, false)
        .unwrap();
    assert!(logits.iter().all(|x| x.is_finite()));
    assert_eq!(st_sink.past_len, 7);
    assert_eq!(st_sink.logical_pos(), 11);

    let qkv = infernix_models::kv_state::PagedKvLayer::alloc_with_storage(
        &ctx,
        16,
        2,
        256,
        KvCacheStorage::Int8Group64,
    )
    .unwrap();
    assert_eq!(
        qkv.evict_with_sink(&base_model.cache, &ctx, &stream, 12, 2, 4)
            .unwrap(),
        6
    );

    // With beacon adapter, compress 2 intervals of 12 tokens (r=4 -> 3 beacons each = 6 physical KV)
    // and decode within max_seq=20 despite processing 24 + 4 = 28 logical tokens (> max_seq!).
    let opts = LoadOptions {
        beacon_adapter: Some(sidecar_path),
        beacon_interval: 12,
        beacon_ratio: 4,
        ..LoadOptions::default()
    };
    let beacon_model = Qwen3_5Model::load(&ctx, &model_path, &opts).unwrap();
    let mut bst = beacon_model.new_state(&ctx, 20).unwrap();

    let chunk1: Vec<i32> = (0..12).map(|i| (i * 3) % 30).collect();
    let chunk2: Vec<i32> = (0..12).map(|i| (i * 5 + 1) % 30).collect();
    let k1 = beacon_model
        .compress_interval_with_beacons(&ctx, &stream, &mut bst, &chunk1, 4, false)
        .unwrap();
    assert_eq!(k1, 3);
    assert_eq!(bst.past_len, 3);
    assert_eq!(bst.beacon_kv_len, 3);
    assert_eq!(bst.logical_pos(), 12);

    let k2 = beacon_model
        .compress_interval_with_beacons(&ctx, &stream, &mut bst, &chunk2, 4, false)
        .unwrap();
    assert_eq!(k2, 3);
    assert_eq!(bst.past_len, 6);
    assert_eq!(bst.beacon_kv_len, 6);
    assert_eq!(bst.logical_pos(), 24);

    let suffix_logits = beacon_model
        .forward_last(&ctx, &stream, &mut bst, &[4, 5, 6, 7], None, false)
        .unwrap();
    assert!(suffix_logits.iter().all(|x| x.is_finite()));
    assert_eq!(bst.past_len, 10);
    assert_eq!(bst.logical_pos(), 28);
    let _ = fs::remove_dir_all(&dir);
}
