//! Logical parameter bindings for Qwen4 models (`src/models/qwen4/weights.h`).

use infernix_artifact::schema::Directory;
use infernix_core::cuda::DeviceBuffer;
use infernix_core::weight::QType;
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::broadcast_streams_bf16;

use crate::error::ModelResult;
use crate::gdn_layer::GdnWeights;
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::moe_dispatch::{ExpertWeights, SharedMoeBranch};
use crate::qwen4_config::{MixerKind, Qwen4Config};
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

pub struct HyperConnectionWeights {
    pub norm: DeviceWeight,
    pub down: DeviceWeight,
    pub up: DeviceWeight,
    pub inject: Option<DeviceWeight>,
}

pub struct QsaAttentionWeights {
    pub query: DeviceWeight,
    pub gate: DeviceWeight,
    pub key: DeviceWeight,
    pub value: DeviceWeight,
    pub query_norm: DeviceWeight,
    pub key_norm: DeviceWeight,
    pub output: DeviceWeight,
}

pub enum Qwen4MixerWeights {
    Attention(Box<QsaAttentionWeights>),
    Gdn(Box<GdnWeights>),
}

pub struct PleWeights {
    pub ngram_table: Option<DeviceWeight>,
    pub value_projection: DeviceWeight,
}

pub struct Qwen4MoeWeights {
    pub router: DeviceWeight,
    pub shared_score: DeviceWeight,
    pub experts: Vec<ExpertWeights>,
    pub shared: SharedMoeBranch,
}

pub struct Qwen4BlockWeights {
    pub attn_hc: HyperConnectionWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub mixer: Qwen4MixerWeights,
    pub moe: Qwen4MoeWeights,
    pub ple: Option<PleWeights>,
}

pub struct Qwen4Weights {
    pub token_embedding: DeviceWeight,
    pub final_mixer: HyperConnectionWeights,
    pub output_head: DeviceWeight,
    pub layers: Vec<Qwen4BlockWeights>,
}

fn bind_hc(
    store: &ArtifactWeightStore,
    dir: &Directory,
    prefix: &str,
    h: u64,
    s: u64,
    rank: u64,
    has_inject: bool,
) -> ModelResult<HyperConnectionWeights> {
    let sh = s * h;
    Ok(HyperConnectionWeights {
        norm: store.bind(dir, &format!("{prefix}norm"), &[sh], Some(QType::Bf16))?,
        down: store.bind(dir, &format!("{prefix}down"), &[rank, sh], None)?,
        up: store.bind(dir, &format!("{prefix}up"), &[sh, rank], None)?,
        inject: if has_inject {
            Some(store.bind(dir, &format!("{prefix}inject"), &[s, sh], None)?)
        } else {
            None
        },
    })
}

/// Binds all logical Qwen4 parameters against an uploaded [`ArtifactWeightStore`].
pub fn bind_qwen4_weights(
    store: &ArtifactWeightStore,
    dir: &Directory,
    cfg: &Qwen4Config,
) -> ModelResult<Qwen4Weights> {
    let h = u64::from(cfg.hidden_size);
    let v = u64::from(cfg.vocab_size);
    let s = u64::from(cfg.hc.streams);
    let rank = u64::from(cfg.hc.rank);

    let token_embedding = store.bind(dir, "text/token_embedding", &[v, h], Some(QType::Bf16))?;
    let final_mixer = bind_hc(store, dir, "text/final_mixer/", h, s, rank, false)?;
    let output_head = store.bind(dir, "text/output_head", &[v, h], None)?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
    for (idx, &mk) in cfg.layer_types.iter().enumerate() {
        let p = format!("text/layers/{idx}/");
        let attn_hc = bind_hc(store, dir, &format!("{p}attn_hc/"), h, s, rank, true)?;
        let mlp_hc = bind_hc(store, dir, &format!("{p}mlp_hc/"), h, s, rank, true)?;

        let mixer = match mk {
            MixerKind::Attention => {
                let (qw, kw, hd) = (
                    cfg.attention.query_width(),
                    cfg.attention.key_width(),
                    u64::from(cfg.attention.head_dim),
                );
                Qwen4MixerWeights::Attention(Box::new(QsaAttentionWeights {
                    query: store.bind(dir, &format!("{p}attention/query"), &[qw, h], None)?,
                    gate: store.bind(dir, &format!("{p}attention/gate"), &[qw, h], None)?,
                    key: store.bind(dir, &format!("{p}attention/key"), &[kw, h], None)?,
                    value: store.bind(dir, &format!("{p}attention/value"), &[kw, h], None)?,
                    query_norm: store.bind(
                        dir,
                        &format!("{p}attention/query_norm"),
                        &[hd],
                        Some(QType::Bf16),
                    )?,
                    key_norm: store.bind(
                        dir,
                        &format!("{p}attention/key_norm"),
                        &[hd],
                        Some(QType::Bf16),
                    )?,
                    output: store.bind(dir, &format!("{p}attention/output"), &[h, qw], None)?,
                }))
            }
            MixerKind::Gdn => {
                let (kw, vw) = (cfg.gdn.key_width(), cfg.gdn.value_width());
                let (vh, vd, ck, cc) = (
                    u64::from(cfg.gdn.value_heads),
                    u64::from(cfg.gdn.value_head_dim),
                    u64::from(cfg.gdn.conv_kernel),
                    cfg.gdn.conv_channels(),
                );
                Qwen4MixerWeights::Gdn(Box::new(GdnWeights {
                    query: store.bind(dir, &format!("{p}gdn/query"), &[kw, h], None)?,
                    key: store.bind(dir, &format!("{p}gdn/key"), &[kw, h], None)?,
                    value: store.bind(dir, &format!("{p}gdn/value"), &[vw, h], None)?,
                    z: store.bind(dir, &format!("{p}gdn/z"), &[vw, h], None)?,
                    a_projection: store.bind(
                        dir,
                        &format!("{p}gdn/a_projection"),
                        &[vh, h],
                        None,
                    )?,
                    b_projection: store.bind(
                        dir,
                        &format!("{p}gdn/b_projection"),
                        &[vh, h],
                        None,
                    )?,
                    a_log: store.bind(dir, &format!("{p}gdn/a_log"), &[vh], Some(QType::Fp32))?,
                    dt_bias: store.bind(
                        dir,
                        &format!("{p}gdn/dt_bias"),
                        &[vh],
                        Some(QType::Fp32),
                    )?,
                    convolution: store.bind(
                        dir,
                        &format!("{p}gdn/convolution"),
                        &[ck, cc],
                        Some(QType::Bf16),
                    )?,
                    norm: store.bind(dir, &format!("{p}gdn/norm"), &[vd], Some(QType::Bf16))?,
                    output: store.bind(dir, &format!("{p}gdn/output"), &[h, vw], None)?,
                }))
            }
        };

        let mp = format!("{p}moe/");
        let (ne, ir, sh_ir) = (
            u64::from(cfg.moe.experts),
            u64::from(cfg.moe.intermediate),
            u64::from(cfg.moe.shared_intermediate),
        );
        let mut experts = Vec::with_capacity(cfg.moe.experts as usize);
        for e in 0..cfg.moe.experts {
            let ep = format!("{mp}experts/{e}/");
            experts.push(ExpertWeights {
                gate: store.bind(dir, &format!("{ep}gate"), &[ir, h], None)?,
                up: store.bind(dir, &format!("{ep}up"), &[ir, h], None)?,
                down: store.bind(dir, &format!("{ep}down"), &[h, ir], None)?,
            });
        }
        let moe = Qwen4MoeWeights {
            router: store.bind(dir, &format!("{mp}router"), &[ne, h], None)?,
            shared_score: store.bind(dir, &format!("{mp}shared_score"), &[1, h], None)?,
            experts,
            shared: SharedMoeBranch {
                mlp: ExpertWeights {
                    gate: store.bind(dir, &format!("{mp}shared/gate"), &[sh_ir, h], None)?,
                    up: store.bind(dir, &format!("{mp}shared/up"), &[sh_ir, h], None)?,
                    down: store.bind(dir, &format!("{mp}shared/down"), &[h, sh_ir], None)?,
                },
                score_gate: None,
            },
        };

        let ple = if idx as u32 == cfg.ple.layer {
            let ed = u64::from(cfg.ple.embed_dim);
            let value_projection =
                store.bind(dir, &format!("{p}ple/value_projection"), &[h, ed], None)?;
            let table_rows = cfg.ple.ngram.ngram_vocab_size_base;
            let ngram_table = dir
                .bindings
                .get(&format!("{p}ple/ngram_table"))
                .map(|b| {
                    let rows = b.elements / u64::from(cfg.ple.head_width());
                    let _ = table_rows;
                    store.bind(
                        dir,
                        &format!("{p}ple/ngram_table"),
                        &[rows, u64::from(cfg.ple.head_width())],
                        Some(QType::Bf16),
                    )
                })
                .transpose()?;
            Some(PleWeights {
                ngram_table,
                value_projection,
            })
        } else {
            None
        };

        layers.push(Qwen4BlockWeights {
            attn_hc,
            mlp_hc,
            mixer,
            moe,
            ple,
        });
    }

    Ok(Qwen4Weights {
        token_embedding,
        final_mixer,
        output_head,
        layers,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_qsa_attention(
    ex: GpuExec<'_>,
    cfg: &Qwen4Config,
    w: &QsaAttentionWeights,
    kv: &mut PagedKvLayer,
    x_in: &DeviceBuffer,
    pos1: &DeviceBuffer,
    past_len: usize,
    t: usize,
    out: &DeviceBuffer,
) -> ModelResult<()> {
    let (a, r) = (cfg.attention, &cfg.rope);
    let (nh, nkv, hd) = (a.heads as usize, a.kv_heads as usize, a.head_dim as usize);
    let (qw, kw) = (nh * hd, nkv * hd);
    let (q, k, gate, v, attn) = (
        ex.alloc_bf16(t * qw)?,
        ex.alloc_bf16(t * kw)?,
        ex.alloc_bf16(t * qw)?,
        ex.alloc_bf16(t * kw)?,
        ex.alloc_bf16(t * qw)?,
    );
    for (wt, dst) in [
        (&w.query, &q),
        (&w.key, &k),
        (&w.gate, &gate),
        (&w.value, &v),
    ] {
        ex.project(wt, x_in, t, dst)?;
    }
    for (buf, wt, rows) in [(&q, &w.query_norm, t * nh), (&k, &w.key_norm, t * nkv)] {
        ex.rmsnorm(
            buf,
            wt.direct_ptr()?,
            buf,
            rows,
            hd,
            cfg.rms_norm_eps,
            RmsEpilogue::Offset,
        )?;
    }
    ex.apply_rope(
        pos1,
        None,
        &q,
        &k,
        t,
        nh,
        nkv,
        hd,
        r.rotary_dim as usize,
        r.theta,
        r.mrope_section,
    )?;
    kv.append_and_attend(
        ex.cache,
        ex.ctx,
        ex.stream,
        q.as_device_ptr(),
        k.as_device_ptr(),
        v.as_device_ptr(),
        attn.as_device_ptr(),
        past_len,
        t,
        nh,
        1.0 / (hd as f32).sqrt(),
        0,
        None,
    )?;
    ex.sigmoid_mul(&attn, &gate, &attn, t * qw)?;
    ex.project(&w.output, &attn, t, out)?;
    Ok(())
}

pub(crate) fn gather_emb_q4(
    ex: GpuExec<'_>,
    tbl: &DeviceWeight,
    ids: &DeviceBuffer,
    out: &DeviceBuffer,
    d: [usize; 3],
) -> ModelResult<()> {
    let (p, i, o) = (tbl.direct_ptr()?, ids.as_device_ptr(), out.as_device_ptr());
    Ok(embed_gather_bf16(
        ex.cache, ex.ctx, ex.stream, p, i, o, d[0], d[1], d[2],
    )?)
}

pub(crate) fn bcast_streams_q4(
    ex: GpuExec<'_>,
    y: &DeviceBuffer,
    inj: &DeviceBuffer,
    st: &DeviceBuffer,
    d: [usize; 3],
) -> ModelResult<()> {
    let (yp, ip, sp) = (y.as_device_ptr(), inj.as_device_ptr(), st.as_device_ptr());
    Ok(broadcast_streams_bf16(
        ex.cache, ex.ctx, ex.stream, yp, ip, sp, d[0], d[1], d[2],
    )?)
}
