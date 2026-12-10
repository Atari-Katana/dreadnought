//! Synthetic v3 artifact builders and GPU target/drafter loader helpers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, fs};

use half::bf16;
use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout};
use infernix_models::drafter_block::copy_buf_host;
use infernix_models::drafter_config::DrafterTargetMeta;
use infernix_models::drafter_taps::{TargetTapOutput, qwen3_5_forward_with_taps};
use infernix_models::drafter_weights::{DrafterModel, DrafterState};
use infernix_models::error::ModelError;
use infernix_models::load_options::{LoadOptions, SpeculativeBackend};
use infernix_models::qwen3_5_forward::Qwen3_5Model;
use serde_json::{Map, Value, json};

pub const H: usize = 16;
pub const V: usize = 32;
pub const NH: usize = 2;
pub const NKV: usize = 1;
pub const HD: usize = 8;
pub const IR: usize = 32;
pub const EPS: f64 = 1e-6;

pub fn tmp_art(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = env::temp_dir().join(format!("infernix_draft_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d.join("model.infernix")
}

pub struct Tb {
    pub specs: Vec<ObjectWriteSpec>,
    pub binds: Map<String, Value>,
    pub data: Vec<(String, Vec<u8>)>,
    pub w: BTreeMap<String, Vec<f64>>,
}

impl Tb {
    pub fn new() -> Self {
        Self {
            specs: Vec::new(),
            binds: Map::new(),
            data: Vec::new(),
            w: BTreeMap::new(),
        }
    }
    fn push(&mut self, nm: &str, sh: Vec<u64>, fmt: QType, raw: Vec<u8>, f: Vec<f64>) {
        self.specs.push(ObjectWriteSpec::Tensor {
            id: nm.into(),
            shape: sh,
            format: fmt,
            layout: QuantLayout::Contiguous,
        });
        self.binds.insert(nm.into(), json!({ "object": nm }));
        self.data.push((nm.into(), raw));
        self.w.insert(nm.into(), f);
    }
    pub fn bf(&mut self, nm: &str, sh: Vec<u64>, mut s: u64, sc: f32) {
        let n = sh.iter().product::<u64>() as usize;
        let (mut raw, mut f) = (Vec::with_capacity(n * 2), Vec::with_capacity(n));
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for _ in 0..n {
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let b = bf16::from_f32((((s >> 40) as f32) / 16_777_216.0 - 0.5) * sc);
            raw.extend_from_slice(&b.to_bits().to_le_bytes());
            f.push(f64::from(b.to_f32()));
        }
        self.push(nm, sh, QType::Bf16, raw, f);
    }
    pub fn f32(&mut self, nm: &str, sh: Vec<u64>, mut s: u64, off: f32, sc: f32) {
        let n = sh.iter().product::<u64>() as usize;
        let (mut raw, mut f) = (Vec::with_capacity(n * 4), Vec::with_capacity(n));
        for _ in 0..n {
            s = s.wrapping_add(0xD1B5_4A32_D192_ED03);
            s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v = off + (((s >> 40) as f32) / 16_777_216.0 - 0.5) * sc;
            raw.extend_from_slice(&v.to_le_bytes());
            f.push(f64::from(v));
        }
        self.push(nm, sh, QType::Fp32, raw, f);
    }
    pub fn write(&self, path: &Path, text: Value, ext: (&str, Value)) {
        let mut comp = Map::new();
        comp.insert("text".into(), json!({ "config": text }));
        comp.insert(ext.0.into(), json!({ "config": ext.1 }));
        let opts = ArtifactWriteOptions {
            components: comp,
            bindings: self.binds.clone(),
            ..Default::default()
        };
        let mut wr = ArtifactWriter::create(path, &self.specs, opts).unwrap();
        for (id, bytes) in &self.data {
            wr.write_object(id, bytes).unwrap();
        }
        wr.finish().unwrap();
    }
    pub fn w(&self, k: &str) -> &[f64] {
        &self.w[k]
    }
    pub fn wl(&self, c: &str, k: &str) -> &[f64] {
        &self.w[&format!("{c}/{k}")]
    }
}

pub fn add_q35_target(tb: &mut Tb) -> Value {
    tb.bf("text/token_embedding", vec![V as u64, H as u64], 1, 0.45);
    tb.bf("text/output_head", vec![V as u64, H as u64], 2, 0.35);
    tb.bf("text/final_norm", vec![H as u64], 3, 0.15);
    for l in 0..2 {
        let p = format!("text/layers/{l}");
        tb.bf(&format!("{p}/input_norm"), vec![H as u64], 10 + l, 0.1);
        tb.bf(
            &format!("{p}/post_attention_norm"),
            vec![H as u64],
            20 + l,
            0.1,
        );
        if l == 0 {
            for (k, r, sd) in [
                ("query", 8, 31),
                ("key", 8, 32),
                ("value", 16, 33),
                ("z", 16, 34),
                ("a_projection", 4, 35),
                ("b_projection", 4, 36),
            ] {
                tb.bf(&format!("{p}/gdn/{k}"), vec![r, H as u64], sd, 0.3);
            }
            tb.f32(&format!("{p}/gdn/a_log"), vec![4], 37, -1.0, 0.2);
            tb.f32(&format!("{p}/gdn/dt_bias"), vec![4], 38, 0.1, 0.2);
            tb.bf(&format!("{p}/gdn/convolution"), vec![4, 32], 39, 0.25);
            tb.bf(&format!("{p}/gdn/norm"), vec![4], 40, 0.2);
            tb.bf(&format!("{p}/gdn/output"), vec![H as u64, 16], 41, 0.3);
        } else {
            for (k, r, sd) in [
                ("query", 16, 51),
                ("key", 8, 52),
                ("gate", 16, 53),
                ("value", 8, 54),
                ("output", 16, 55),
            ] {
                tb.bf(&format!("{p}/attention/{k}"), vec![r, H as u64], sd, 0.3);
            }
            tb.bf(
                &format!("{p}/attention/query_norm"),
                vec![HD as u64],
                56,
                0.1,
            );
            tb.bf(&format!("{p}/attention/key_norm"), vec![HD as u64], 57, 0.1);
        }
        for (k, r, c, sd) in [("gate", IR, H, 60), ("up", IR, H, 70), ("down", H, IR, 80)] {
            tb.bf(
                &format!("{p}/mlp/{k}"),
                vec![r as u64, c as u64],
                sd + l,
                0.25,
            );
        }
    }
    json!({
        "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text",
        "hidden_size": H, "vocab_size": V, "num_hidden_layers": 2, "tie_word_embeddings": false,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": IR,
        "rms_norm_eps": EPS, "max_position_embeddings": 128, "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 4, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4, "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 1.0, "mrope_section": [4, 0, 0] }
    })
}

pub fn add_block_weights(tb: &mut Tb, comp: &str, sd: u64, dspark: bool, conv: bool) {
    let p = format!("{comp}/layers/0");
    tb.bf(&format!("{p}/input_norm"), vec![H as u64], sd, 0.1);
    tb.bf(
        &format!("{p}/post_attention_norm"),
        vec![H as u64],
        sd + 1,
        0.1,
    );
    for (k, r, s) in [
        ("query", NH * HD, sd + 2),
        ("key", NKV * HD, sd + 3),
        ("value", NKV * HD, sd + 4),
        ("context_key", NKV * HD, sd + 5),
        ("context_value", NKV * HD, sd + 6),
        ("output", H, sd + 7),
    ] {
        tb.bf(
            &format!("{p}/attention/{k}"),
            vec![r as u64, H as u64],
            s,
            0.3,
        );
    }
    tb.bf(
        &format!("{p}/attention/query_norm"),
        vec![HD as u64],
        sd + 8,
        0.1,
    );
    tb.bf(
        &format!("{p}/attention/key_norm"),
        vec![HD as u64],
        sd + 9,
        0.1,
    );
    for (k, r, c, s) in [
        ("gate", IR, H, sd + 10),
        ("up", IR, H, sd + 11),
        ("down", H, IR, sd + 12),
    ] {
        tb.bf(&format!("{p}/mlp/{k}"), vec![r as u64, c as u64], s, 0.25);
    }
    tb.bf(&format!("{comp}/final_norm"), vec![H as u64], sd + 13, 0.1);
    if !dspark {
        tb.bf(
            &format!("{comp}/feature_projection"),
            vec![H as u64, (2 * H) as u64],
            sd + 14,
            0.3,
        );
        tb.bf(
            &format!("{comp}/context_norm"),
            vec![H as u64],
            sd + 15,
            0.1,
        );
    } else {
        tb.bf(&format!("{p}/context_norm"), vec![H as u64], sd + 16, 0.1);
        tb.bf(
            &format!("{p}/attention/context_key_norm"),
            vec![HD as u64],
            sd + 22,
            0.1,
        );
        tb.bf(
            &format!("{comp}/markov/context_norm"),
            vec![H as u64],
            sd + 17,
            0.1,
        );
    }
    if conv {
        for (nm, s) in [("attention_conv", sd + 18), ("mlp_conv", sd + 20)] {
            tb.bf(
                &format!("{p}/{nm}/base_kernel"),
                vec![2, 2, H as u64],
                s,
                0.25,
            );
            tb.bf(
                &format!("{p}/{nm}/kernel_projection"),
                vec![16, H as u64],
                s + 1,
                0.25,
            );
        }
    }
}

pub fn load_and_tap(
    path: &Path,
    backend: SpeculativeBackend,
    toks: &[i32],
) -> (
    CudaContext,
    CudaStream,
    Qwen3_5Model,
    DrafterModel,
    DrafterState,
    TargetTapOutput,
) {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let opts = LoadOptions {
        speculative: backend,
        ..Default::default()
    };
    let target = Qwen3_5Model::load(&ctx, path, &opts).unwrap();
    let dir = ArtifactReader::open(path).unwrap().directory().clone();
    let meta = DrafterTargetMeta::from_qwen3_5(&target.config);
    let dm = DrafterModel::load(
        &ctx,
        &stream,
        &dir,
        &target.store,
        &target.weights.output_head,
        meta,
        &opts,
    )
    .unwrap()
    .unwrap();
    let mut tst = target.new_state(&ctx, 64).unwrap();
    let mut dst = DrafterState::alloc(&ctx, &dm, 64).unwrap();
    let tap = qwen3_5_forward_with_taps(
        &target,
        &ctx,
        &stream,
        &mut tst,
        toks,
        dm.target_layer_ids(),
        false,
    )
    .unwrap();
    dm.ingest_context(
        &ctx,
        &stream,
        &mut dst,
        toks,
        tap.tapped.as_ref(),
        &tap.last_hidden,
        &target.weights.token_embedding,
    )
    .unwrap();
    (ctx, stream, target, dm, dst, tap)
}

pub fn bf16_rows(buf: &DeviceBuffer, n: usize) -> Vec<Vec<f64>> {
    let raw = copy_buf_host(buf).unwrap();
    let vals: Vec<f64> = raw
        .chunks_exact(2)
        .map(|c| f64::from(bf16::from_le_bytes([c[0], c[1]]).to_f32()))
        .collect();
    vals.chunks_exact(vals.len() / n)
        .map(|s| s.to_vec())
        .collect()
}

pub fn max_diff(a: &[f64], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - f64::from(*y)).abs())
        .fold(0.0, f64::max)
}
pub fn add_in(dst: &mut [f64], add: &[f64]) {
    for (a, b) in dst.iter_mut().zip(add) {
        *a += b;
    }
}
pub fn argmax(v: &[f64]) -> i32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32
}

pub fn build_dspine_art(tag: &str, rank: usize, win: usize) -> (PathBuf, Tb) {
    let mut tb = Tb::new();
    let text = add_q35_target(&mut tb);
    add_block_weights(&mut tb, "dspine", 400, false, false);
    tb.bf("dspine/bridge/layers/0/read", vec![8, H as u64], 430, 0.3);
    tb.bf(
        "dspine/bridge/layers/0/write",
        vec![H as u64, rank as u64],
        431,
        0.15,
    );
    tb.bf(
        "dspine/bridge/projection",
        vec![(3 * rank) as u64, 8],
        432,
        0.3,
    );
    tb.bf("dspine/bridge/gate_bias", vec![rank as u64], 433, 0.1);
    tb.bf(
        "dspine/bridge/sender_table",
        vec![V as u64, (2 * rank) as u64],
        434,
        0.15,
    );
    tb.bf(
        "dspine/bridge/head_write",
        vec![rank as u64, H as u64],
        435,
        0.15,
    );
    let mut dspine_cfg = json!({
        "mask_token_id": 0, "target_layer_ids": [0, 1], "block_size": 3,
        "head_top_k": 6, "code_size": 8, "rank": rank, "bridge_eps": EPS
    });
    let ltype = if win > 0 {
        "sliding_attention"
    } else {
        "full_attention"
    };
    let mut cfg = json!({
        "num_hidden_layers": 1, "hidden_size": H, "num_attention_heads": NH,
        "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": IR,
        "rms_norm_eps": EPS, "rope_theta": 10000.0, "layer_types": [ltype],
        "dspine_config": dspine_cfg
    });
    if win > 0 {
        cfg["sliding_window"] = json!(win);
        dspine_cfg["sliding_window"] = json!(win);
        cfg["dspine_config"] = dspine_cfg;
    }
    let path = tmp_art(tag);
    tb.write(&path, text, ("dspine", cfg));
    (path, tb)
}

pub fn check_rejections_and_capacity(
    path: &Path,
    tgt: &Qwen3_5Model,
    ctx: &CudaContext,
    stream: &CudaStream,
    dm: &DrafterModel,
    tap: &TargetTapOutput,
) {
    let dir = ArtifactReader::open(path).unwrap().directory().clone();
    let dflash_opts = LoadOptions {
        speculative: SpeculativeBackend::DFlash,
        ..Default::default()
    };
    let meta = DrafterTargetMeta::from_qwen3_5(&tgt.config);
    assert!(matches!(
        DrafterModel::load(
            ctx,
            stream,
            &dir,
            &tgt.store,
            &tgt.weights.output_head,
            meta.clone(),
            &dflash_opts,
        ),
        Err(ModelError::UnsupportedArchitecture(_))
    ));
    let mut q4_meta = meta;
    q4_meta.is_qwen4 = true;
    let mtp_opts = LoadOptions {
        speculative: SpeculativeBackend::Mtp,
        ..Default::default()
    };
    assert!(matches!(
        DrafterModel::load(
            ctx,
            stream,
            &dir,
            &tgt.store,
            &tgt.weights.output_head,
            q4_meta,
            &mtp_opts,
        ),
        Err(ModelError::UnsupportedArchitecture(_))
    ));
    let mut tiny = DrafterState::alloc(ctx, dm, 3).unwrap();
    let err = dm.ingest_context(
        ctx,
        stream,
        &mut tiny,
        &[3, 8, 1, 5],
        tap.tapped.as_ref(),
        &tap.last_hidden,
        &tgt.weights.token_embedding,
    );
    assert!(matches!(err, Err(ModelError::InvalidInput(_))));
}
