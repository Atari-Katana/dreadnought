//! GPU validation for all 8 `KvCacheStorage` codecs (`head_dim = 256`), active-page KV
//! snapshot/rollback, reusable `ForwardScratch`, and fused `linear_swiglu` + `linear_add`.

#[path = "qwen3_5_gpu/oracle.rs"]
mod oracle;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::kv_state::{capture_kv_layers, restore_kv_layers};
use infernix_models::load_options::LoadOptions;
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use oracle::{OracleState, oracle_step};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_qkv_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn gen_bf16(len: usize, seed: u64, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let (mut raw, mut f64s) = (Vec::with_capacity(len * 2), Vec::with_capacity(len));
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale);
        raw.extend_from_slice(&b.to_bits().to_le_bytes());
        f64s.push(f64::from(b.to_f32()));
    }
    (raw, f64s)
}

fn gen_f32(len: usize, seed: u64, offset: f32, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let (mut raw, mut f64s) = (Vec::with_capacity(len * 4), Vec::with_capacity(len));
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    for _ in 0..len {
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let v = offset + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * scale;
        raw.extend_from_slice(&v.to_le_bytes());
        f64s.push(f64::from(v));
    }
    (raw, f64s)
}

struct Bank {
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    data: Vec<(String, Vec<u8>)>,
    weights: BTreeMap<String, Vec<f64>>,
}

impl Bank {
    fn new() -> Self {
        Self {
            specs: Vec::new(),
            bindings: Map::new(),
            data: Vec::new(),
            weights: BTreeMap::new(),
        }
    }

    fn push(&mut self, name: &str, shape: Vec<u64>, fmt: QType, raw: Vec<u8>, f: Vec<f64>) {
        self.specs.push(ObjectWriteSpec::Tensor {
            id: name.into(),
            shape,
            format: fmt,
            layout: QuantLayout::Contiguous,
        });
        self.bindings.insert(name.into(), json!({ "object": name }));
        self.data.push((name.into(), raw));
        self.weights.insert(name.into(), f);
    }

    fn add_bf16(&mut self, name: &str, shape: Vec<u64>, seed: u64, scale: f32) {
        let (raw, f) = gen_bf16(shape.iter().product::<u64>() as usize, seed, scale);
        self.push(name, shape, QType::Bf16, raw, f);
    }

    fn add_f32(&mut self, name: &str, shape: Vec<u64>, seed: u64, off: f32, scale: f32) {
        let (raw, f) = gen_f32(shape.iter().product::<u64>() as usize, seed, off, scale);
        self.push(name, shape, QType::Fp32, raw, f);
    }

    fn add_fused_gate_up(&mut self, pfx: &str, ir: u64, h: u64, seed: u64, scale: f32) {
        let obj = format!("{pfx}gate_up");
        let half = (ir * h) as usize;
        let (raw, f) = gen_bf16(2 * half, seed, scale);
        let spec = ObjectWriteSpec::Tensor {
            id: obj.clone(),
            shape: vec![2 * ir, h],
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        };
        self.specs.push(spec);
        let g_bind = json!({ "parts": [{ "object": obj, "range": [0, half] }] });
        let u_bind = json!({ "parts": [{ "object": obj, "range": [half, 2 * half] }] });
        self.bindings.insert(format!("{pfx}gate"), g_bind);
        self.bindings.insert(format!("{pfx}up"), u_bind);
        self.data.push((obj, raw));
        self.weights
            .insert(format!("{pfx}gate"), f[..half].to_vec());
        self.weights.insert(format!("{pfx}up"), f[half..].to_vec());
    }

    fn write(&self, path: &Path, text_cfg: Value) {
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

fn build_q35_fused(head_dim: u64, nh: u64, nkv: u64, ir: u64) -> (Bank, Value) {
    let mut tb = Bank::new();
    let (h, v) = (16u64, 32u64);
    let (qw, kw) = (nh * head_dim, nkv * head_dim);
    tb.add_bf16("text/token_embedding", vec![v, h], 1, 0.35);
    tb.add_bf16("text/output_head", vec![v, h], 2, 0.25);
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
            for (k, sh, sd, sc) in [
                ("query", vec![8, h], 31, 0.25),
                ("key", vec![8, h], 32, 0.25),
                ("value", vec![16, h], 33, 0.25),
                ("z", vec![16, h], 34, 0.25),
                ("a_projection", vec![4, h], 35, 0.25),
                ("b_projection", vec![4, h], 36, 0.25),
                ("convolution", vec![4, 32], 39, 0.2),
                ("norm", vec![4], 40, 0.2),
                ("output", vec![h, 16], 41, 0.25),
            ] {
                tb.add_bf16(&format!("text/layers/0/gdn/{k}"), sh, sd, sc);
            }
            tb.add_f32("text/layers/0/gdn/a_log", vec![4], 37, -1.0, 0.2);
            tb.add_f32("text/layers/0/gdn/dt_bias", vec![4], 38, 0.1, 0.2);
        } else {
            for (k, sh, sd, sc) in [
                ("query", vec![qw, h], 51, 0.25),
                ("key", vec![kw, h], 52, 0.25),
                ("gate", vec![qw, h], 53, 0.25),
                ("value", vec![kw, h], 54, 0.25),
                ("query_norm", vec![head_dim], 55, 0.1),
                ("key_norm", vec![head_dim], 56, 0.1),
                ("output", vec![h, qw], 57, 0.25),
            ] {
                tb.add_bf16(&format!("text/layers/1/attention/{k}"), sh, sd, sc);
            }
        }
        tb.add_fused_gate_up(&format!("text/layers/{l}/mlp/"), ir, h, 70 + l as u64, 0.25);
        tb.add_bf16(
            &format!("text/layers/{l}/mlp/down"),
            vec![h, ir],
            90 + l as u64,
            0.25,
        );
    }
    let mrope_0 = (head_dim / 4).max(2);
    let cfg = json!({
        "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
        "hidden_size": h, "vocab_size": v, "num_hidden_layers": 2, "max_position_embeddings": 128,
        "tie_word_embeddings": false, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": head_dim,
        "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [mrope_0, 0, 0] },
        "linear_num_key_heads": 2, "linear_key_head_dim": 4,
        "linear_num_value_heads": 4, "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
        "intermediate_size": ir
    });
    (tb, cfg)
}

#[test]
fn qwen3_5_all_8_kv_codecs_prefill_decode_and_snapshot_rollback() {
    let dir = unique_tmp("all8");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();

    // Unsupported head_dim=8 for quantized KV must fail cleanly.
    let (tb8, cfg8) = build_q35_fused(8, 4, 2, 16);
    let p8 = dir.join("q35_d8.infernix");
    tb8.write(&p8, cfg8);
    let m8 = Qwen3_5Model::load(&ctx, &p8, &LoadOptions::default()).unwrap();
    assert!(
        m8.new_state_with_kv(&ctx, 64, KvCacheStorage::Int8Group64)
            .is_err()
    );

    // Compact head_dim=256 model testing all 8 KvCacheStorage profiles.
    let (tb, cfg) = build_q35_fused(256, 2, 1, 32);
    let path = dir.join("q35_d256.infernix");
    tb.write(&path, cfg);
    let model = Qwen3_5Model::load(&ctx, &path, &LoadOptions::default()).unwrap();

    let profiles = [
        (KvCacheStorage::BFloat16, 0.0f64),
        (KvCacheStorage::Bf16Packed, 0.0f64),
        (KvCacheStorage::Int8Group64, 0.02f64),
        (KvCacheStorage::Fp8E4M3Row256, 0.04f64),
        (KvCacheStorage::Nvfp4Group16, 0.10f64),
        (KvCacheStorage::Fp8KeyNvfp4Value, 0.10f64),
        (KvCacheStorage::Vq2, 0.25f64),
        (KvCacheStorage::Q4KeyVq2Value, 0.25f64),
    ];

    let mut base_pre: Option<Vec<f32>> = None;
    let mut base_d1: Option<Vec<f32>> = None;
    let mut base_d2: Option<Vec<f32>> = None;

    for &(storage, max_tol) in &profiles {
        let mut st = model.new_state_with_kv(&ctx, 128, storage).unwrap();
        let pre = model
            .forward(&ctx, &stream, &mut st, &[1, 5, 12, 9], None, false)
            .unwrap();
        stream.synchronize().unwrap();
        let kv_snap = capture_kv_layers(&st.kv_layers, st.past_len).unwrap();
        let mut gdn_snap = Vec::with_capacity(st.gdn_layers.len());
        for g in &st.gdn_layers {
            let (mut c, mut r) = (
                vec![0u8; g.conv_bf16.bytes()],
                vec![0u8; g.recurrent_f32.bytes()],
            );
            g.conv_bf16.copy_to_host(&mut c).unwrap();
            g.recurrent_f32.copy_to_host(&mut r).unwrap();
            gdn_snap.push((c, r));
        }
        let snap_past = st.past_len;

        let d1 = model
            .forward(&ctx, &stream, &mut st, &[7], None, false)
            .unwrap();
        let ptrs1 = scratch_ptrs(&st);
        let d2 = model
            .forward(&ctx, &stream, &mut st, &[11], None, false)
            .unwrap();
        assert_eq!(
            ptrs1,
            scratch_ptrs(&st),
            "ForwardScratch reallocated on decode"
        );

        if storage == KvCacheStorage::BFloat16 {
            base_pre = Some(pre);
            base_d1 = Some(d1.clone());
            base_d2 = Some(d2.clone());
        } else if storage == KvCacheStorage::Bf16Packed {
            assert_eq!(pre, *base_pre.as_ref().unwrap(), "bf16p prefill mismatch");
            assert_eq!(d1, *base_d1.as_ref().unwrap(), "bf16p decode1 mismatch");
            assert_eq!(d2, *base_d2.as_ref().unwrap(), "bf16p decode2 mismatch");
        } else {
            for (tag, got, base) in [
                ("pre", &pre, base_pre.as_ref().unwrap()),
                ("d1", &d1, base_d1.as_ref().unwrap()),
                ("d2", &d2, base_d2.as_ref().unwrap()),
            ] {
                let err = max_abs(got, base);
                assert!(
                    err <= max_tol,
                    "KV {storage:?} {tag} err={err:.4e} > {max_tol}"
                );
            }
        }

        // Rollback snapshot and verify bit-identical decode replay across data + scale planes.
        stream.synchronize().unwrap();
        restore_kv_layers(&mut st.kv_layers, &kv_snap).unwrap();
        for (g, (c, r)) in st.gdn_layers.iter_mut().zip(&gdn_snap) {
            g.conv_bf16.copy_from_host(c).unwrap();
            g.recurrent_f32.copy_from_host(r).unwrap();
        }
        st.past_len = snap_past;
        let r1 = model
            .forward(&ctx, &stream, &mut st, &[7], None, false)
            .unwrap();
        let r2 = model
            .forward(&ctx, &stream, &mut st, &[11], None, false)
            .unwrap();
        assert_eq!(r1, d1);
        assert_eq!(r2, d2);
    }

    // Mismatched KV storage snapshot rejection + reset() + multi-page (> 64 tokens) Int8Group64.
    let mut mp_st = model
        .new_state_with_kv(&ctx, 192, KvCacheStorage::Int8Group64)
        .unwrap();
    let long_prompt: Vec<i32> = (0..66).map(|i| i % 16).collect();
    let _ = model
        .forward(&ctx, &stream, &mut mp_st, &long_prompt, None, false)
        .unwrap();
    stream.synchronize().unwrap();
    let mp_snap = capture_kv_layers(&mp_st.kv_layers, mp_st.past_len).unwrap();
    let mut mp_gdn_snap = Vec::with_capacity(mp_st.gdn_layers.len());
    for g in &mp_st.gdn_layers {
        let (mut c, mut r) = (
            vec![0u8; g.conv_bf16.bytes()],
            vec![0u8; g.recurrent_f32.bytes()],
        );
        g.conv_bf16.copy_to_host(&mut c).unwrap();
        g.recurrent_f32.copy_to_host(&mut r).unwrap();
        mp_gdn_snap.push((c, r));
    }
    let mut wrong_st = model
        .new_state_with_kv(&ctx, 192, KvCacheStorage::Fp8E4M3Row256)
        .unwrap();
    assert!(restore_kv_layers(&mut wrong_st.kv_layers, &mp_snap).is_err());
    let mp_d1 = model
        .forward(&ctx, &stream, &mut mp_st, &[3], None, false)
        .unwrap();
    stream.synchronize().unwrap();
    restore_kv_layers(&mut mp_st.kv_layers, &mp_snap).unwrap();
    for (g, (c, r)) in mp_st.gdn_layers.iter_mut().zip(&mp_gdn_snap) {
        g.conv_bf16.copy_from_host(c).unwrap();
        g.recurrent_f32.copy_from_host(r).unwrap();
    }
    mp_st.past_len = 66;
    let mp_r1 = model
        .forward(&ctx, &stream, &mut mp_st, &[3], None, false)
        .unwrap();
    assert_eq!(mp_r1, mp_d1);
    mp_st.reset().unwrap();
    assert_eq!(mp_st.past_len, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen3_5_fused_linear_swiglu_linear_add_and_scratch_match_fp64_oracle() {
    let dir = unique_tmp("fused");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let (tb, cfg) = build_q35_fused(8, 4, 2, 16);
    let path = dir.join("q35_fused.infernix");
    tb.write(&path, cfg);

    let model = Qwen3_5Model::load(&ctx, &path, &LoadOptions::default()).unwrap();
    let mut st = model.new_state(&ctx, 128).unwrap();
    let mut ora = OracleState::default();

    // t=9 prefill exercises TC tiled linear_add + linear_swiglu; t=1 decode reuses scratch.
    let pre_toks = [1, 5, 12, 9, 4, 7, 15, 2, 8];
    let gpu_pre = model
        .forward(&ctx, &stream, &mut st, &pre_toks, None, false)
        .unwrap();
    assert_close(
        &gpu_pre,
        &oracle_step(&tb.weights, &mut ora, &pre_toks, false, None, None),
        "pre",
    );

    let ptrs_pre = scratch_ptrs(&st);
    for (idx, &tok) in [6, 13].iter().enumerate() {
        let gpu = model
            .forward(&ctx, &stream, &mut st, &[tok], None, false)
            .unwrap();
        let ref_l = oracle_step(&tb.weights, &mut ora, &[tok], false, None, None);
        assert_close(&gpu, &ref_l, &format!("fused_dec_{idx}"));
        assert_eq!(ptrs_pre, scratch_ptrs(&st));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen3_5_host_embeddings_and_forward_last_match_device_forward() {
    let dir = unique_tmp("host_emb");
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let (tb, cfg) = build_q35_fused(8, 4, 2, 16);
    let path = dir.join("q35_host.infernix");
    tb.write(&path, cfg);

    let rd = infernix_artifact::reader::ArtifactReader::open(&path).unwrap();
    let tight_vram = rd
        .directory()
        .objects
        .iter()
        .filter_map(|o| o.as_tensor())
        .map(|t| t.bytes)
        .sum::<u64>();
    let pl_auto = infernix_models::weight_placement::plan_text_weight_placement(
        rd.directory(),
        tight_vram,
        false,
        false,
    );
    assert!(pl_auto.host_embedding);
    assert_eq!(
        pl_auto.embed_object_id.as_deref(),
        Some("text/token_embedding")
    );
    assert!(pl_auto.host_bytes > 0);

    let dev_m = Qwen3_5Model::load(&ctx, &path, &LoadOptions::default()).unwrap();
    let host_opts = LoadOptions {
        embedding_host: true,
        ..LoadOptions::default()
    };
    let host_m = Qwen3_5Model::load(&ctx, &path, &host_opts).unwrap();
    assert!(matches!(
        host_m.weights.token_embedding.backing,
        infernix_models::weights_loader::DeviceWeightBacking::HostBf16 { .. }
    ));

    let toks = [1, 5, 12, 9, 4];
    let vocab = dev_m.config.text.vocab_size as usize;
    let mut s_dev = dev_m.new_state(&ctx, 64).unwrap();
    let mut s_host = host_m.new_state(&ctx, 64).unwrap();
    let mut s_last = host_m.new_state(&ctx, 64).unwrap();

    let l_dev = dev_m
        .forward(&ctx, &stream, &mut s_dev, &toks, None, false)
        .unwrap();
    let l_host = host_m
        .forward(&ctx, &stream, &mut s_host, &toks, None, false)
        .unwrap();
    let l_last = host_m
        .forward_last(&ctx, &stream, &mut s_last, &toks, None, false)
        .unwrap();

    assert_eq!(l_host, l_dev);
    assert_eq!(l_last.len(), vocab);
    assert_eq!(l_last, l_dev[l_dev.len() - vocab..]);

    let d_dev = dev_m
        .forward(&ctx, &stream, &mut s_dev, &[7], None, false)
        .unwrap();
    let d_last = host_m
        .forward_last(&ctx, &stream, &mut s_last, &[7], None, false)
        .unwrap();
    assert_eq!(d_last, d_dev);

    let _ = fs::remove_dir_all(&dir);
}

fn scratch_ptrs(st: &infernix_models::qwen3_5_forward::Qwen3_5State) -> [u64; 4] {
    [
        st.scratch.hidden_bf16.as_device_ptr(),
        st.scratch.q_bf16.as_device_ptr(),
        st.scratch.mlp_act_bf16.as_device_ptr(),
        st.scratch.logits_f32.as_device_ptr(),
    ]
}

fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0f64, f64::max)
}

fn assert_close(gpu: &[f32], ora: &[f64], tag: &str) {
    assert_eq!(gpu.len(), ora.len());
    for (i, (&g, &o)) in gpu.iter().zip(ora.iter()).enumerate() {
        assert!(
            (f64::from(g) - o).abs() < 0.08,
            "{tag}[{i}]: gpu={g}, oracle={o}"
        );
    }
}
