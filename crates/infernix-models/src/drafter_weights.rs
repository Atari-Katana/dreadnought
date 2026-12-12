//! Neural drafter weight bindings and GPU sequence state for MTP, DFlash2,
//! DSpark, and DSpine speculative decoding.

use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::{Directory, require_members};
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::QType;
use infernix_ops::KernelCache;
use serde_json::Value;

use crate::drafter_config::{
    DraftBackboneConfig, DrafterKind, DrafterTargetMeta, parse_block_config, resolve_drafter_kind,
};
use crate::error::{ModelError, ModelResult};
use crate::kv_state::PagedKvLayer;
use crate::load_options::{LoadOptions, SpeculativeBackend};
use crate::moe_dispatch::{ExpertWeights, SharedMoeBranch};
use crate::qwen3_5_config::FfnConfig;
use crate::qwen3_5_weights::{AttentionWeights, FfnWeights, MoeFfnWeights};
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

pub struct MtpWeights {
    pub input_projection: DeviceWeight,
    pub embedding_norm: DeviceWeight,
    pub hidden_norm: DeviceWeight,
    pub final_norm: DeviceWeight,
    pub block_input_norm: DeviceWeight,
    pub block_post_attention_norm: DeviceWeight,
    pub attention: Box<AttentionWeights>,
    pub ffn: FfnWeights,
}

pub struct DraftAttnWeights {
    pub query: DeviceWeight,
    pub key: DeviceWeight,
    pub value: DeviceWeight,
    pub context_key: DeviceWeight,
    pub context_value: DeviceWeight,
    pub query_norm: DeviceWeight,
    pub key_norm: DeviceWeight,
    pub output: DeviceWeight,
}

pub struct DynamicConvWeights {
    pub base_kernel: DeviceWeight,
    pub kernel_projection: DeviceWeight,
}

pub struct DraftLayerWeights {
    pub input_norm: DeviceWeight,
    pub post_attention_norm: DeviceWeight,
    pub attention: DraftAttnWeights,
    pub mlp: ExpertWeights,
    pub context_norm: Option<DeviceWeight>,
    pub context_key_norm: Option<DeviceWeight>,
    pub attention_conv: Option<DynamicConvWeights>,
    pub mlp_conv: Option<DynamicConvWeights>,
    pub bridge_read: Option<DeviceWeight>,
    pub bridge_write: Option<DeviceWeight>,
}

#[allow(clippy::large_enum_variant)]
pub enum DrafterTailWeights {
    DFlash2 {
        selector_hidden: DeviceWeight,
        pred_codebook: DeviceWeight,
        succ_codebook: DeviceWeight,
    },
    DSpark {
        feature_weights: DeviceWeight,
        mask_embedding: DeviceWeight,
        markov_ctx_norm: DeviceWeight,
        markov_emb: DeviceWeight,
        markov_proj: DeviceWeight,
        markov_proj_bias: DeviceWeight,
        fold: DeviceWeight,
        fold_bias: DeviceWeight,
    },
    DSpine {
        bridge_proj: DeviceWeight,
        gate_bias: DeviceWeight,
        sender_table: DeviceWeight,
        tg_table: DeviceBuffer,
    },
}

pub struct BlockDrafterWeights {
    pub final_norm: DeviceWeight,
    pub feature_projection: Option<DeviceWeight>,
    pub context_norm: Option<DeviceWeight>,
    pub layers: Vec<DraftLayerWeights>,
    pub tail: DrafterTailWeights,
}

pub enum DrafterWeights {
    Mtp(Box<MtpWeights>),
    Block(DraftBackboneConfig, Box<BlockDrafterWeights>),
}

pub struct DrafterModel {
    pub kind: DrafterKind,
    pub target_meta: DrafterTargetMeta,
    pub weights: DrafterWeights,
    pub companion_store: Option<ArtifactWeightStore>,
    pub cache: KernelCache,
}

pub struct DrafterState {
    pub kind: DrafterKind,
    pub kv_layers: Vec<PagedKvLayer>,
    pub ctx_len: usize,
    pub last_target_hidden: Option<DeviceBuffer>,
    pub f_ring: Option<DeviceBuffer>,
    pub max_seq_len: usize,
    pub hidden_size: usize,
}

impl DrafterState {
    pub fn alloc(ctx: &CudaContext, m: &DrafterModel, max_seq_len: usize) -> ModelResult<Self> {
        let h = m.target_meta.hidden_size as usize;
        let (n, attn, ring) = match &m.weights {
            DrafterWeights::Mtp(_) => (
                1,
                m.target_meta
                    .attention
                    .ok_or_else(|| ModelError::InvalidConfig("MTP needs attention".into()))?,
                false,
            ),
            DrafterWeights::Block(c, _) => (
                c.num_hidden_layers,
                c.attention,
                m.kind == DrafterKind::DSpark,
            ),
        };
        let kv_layers = (0..n)
            .map(|_| {
                PagedKvLayer::alloc(
                    ctx,
                    max_seq_len,
                    attn.num_key_value_heads as usize,
                    attn.head_dim as usize,
                )
            })
            .collect::<ModelResult<Vec<_>>>()?;
        let mut f_ring = ring
            .then(|| DeviceBuffer::alloc(ctx, max_seq_len * h * 2))
            .transpose()?;
        if let Some(fr) = &mut f_ring {
            fr.memset_zero()?;
        }
        Ok(Self {
            kind: m.kind,
            kv_layers,
            ctx_len: 0,
            last_target_hidden: None,
            f_ring,
            max_seq_len,
            hidden_size: h,
        })
    }

    pub fn reset(&mut self) -> ModelResult<()> {
        self.ctx_len = 0;
        self.last_target_hidden = None;
        for kv in &mut self.kv_layers {
            kv.reset()?;
        }
        if let Some(fr) = &mut self.f_ring {
            fr.memset_zero()?;
        }
        Ok(())
    }
}

impl DrafterModel {
    pub fn target_layer_ids(&self) -> &[u32] {
        match &self.weights {
            DrafterWeights::Mtp(_) => &[],
            DrafterWeights::Block(c, _) => &c.target_layer_ids,
        }
    }

    pub fn default_draft_steps(&self) -> usize {
        match &self.weights {
            DrafterWeights::Mtp(_) => {
                infernix_core::tuning::active_tuning()
                    .models
                    .drafter_default_mtp_steps as usize
            }
            DrafterWeights::Block(c, _) => c.block_size.saturating_sub(1).max(1) as usize,
        }
    }

    pub fn load(
        ctx: &CudaContext,
        stream: &CudaStream,
        target_dir: &Directory,
        target_store: &ArtifactWeightStore,
        target_head: &DeviceWeight,
        meta: DrafterTargetMeta,
        opts: &LoadOptions,
    ) -> ModelResult<Option<Self>> {
        if opts.speculative == SpeculativeBackend::None && opts.draft_model.is_none() {
            return Ok(None);
        }
        let comp_ar = opts
            .draft_model
            .as_deref()
            .map(ArtifactReader::open)
            .transpose()?;
        let companion_store = comp_ar
            .as_ref()
            .map(|r| ArtifactWeightStore::load_all(ctx, r, &[]))
            .transpose()?;
        let dir = comp_ar.as_ref().map_or(target_dir, |r| r.directory());
        let store = companion_store.as_ref().unwrap_or(target_store);
        let (kind, cache) = (
            resolve_drafter_kind(dir, opts.speculative)?,
            KernelCache::new(),
        );
        if kind == DrafterKind::Mtp && meta.is_qwen4 {
            return Err(ModelError::UnsupportedArchitecture(
                "Qwen4 MTP drafter is not supported".into(),
            ));
        }
        let weights = if kind == DrafterKind::Mtp {
            let val = Value::Object(dir.component("mtp")?.config.clone());
            require_members(&val, &["architectures"], &[], "MTP config")?;
            DrafterWeights::Mtp(Box::new(bind_mtp(store, dir, &meta)?))
        } else {
            let cfg = parse_block_config(kind, dir, &meta)?;
            let blk = bind_block(
                kind,
                ctx,
                stream,
                &cache,
                store,
                dir,
                &cfg,
                &meta,
                target_head,
            )?;
            DrafterWeights::Block(cfg, Box::new(blk))
        };
        Ok(Some(Self {
            kind,
            target_meta: meta,
            weights,
            companion_store,
            cache,
        }))
    }
}

struct Binder<'a>(&'a ArtifactWeightStore, &'a Directory, String);
impl<'a> Binder<'a> {
    fn sub(&self, s: &str) -> Self {
        Self(self.0, self.1, format!("{}{s}", self.2))
    }
    fn bind(&self, k: &str, sh: &[u64], qt: Option<QType>) -> ModelResult<DeviceWeight> {
        self.0.bind(self.1, &format!("{}{k}", self.2), sh, qt)
    }
    fn w(&self, k: &str, r: u32, c: u32) -> ModelResult<DeviceWeight> {
        self.bind(k, &[u64::from(r), u64::from(c)], None)
    }
    fn bf1(&self, k: &str, n: u32) -> ModelResult<DeviceWeight> {
        self.bind(k, &[u64::from(n)], Some(QType::Bf16))
    }
    fn bf2(&self, k: &str, r: u32, c: u32) -> ModelResult<DeviceWeight> {
        self.bind(k, &[u64::from(r), u64::from(c)], Some(QType::Bf16))
    }
    fn mlp(&self, p: &str, h: u32, ir: u32) -> ModelResult<ExpertWeights> {
        let m = self.sub(p);
        Ok(ExpertWeights {
            gate: m.w("gate", ir, h)?,
            up: m.w("up", ir, h)?,
            down: m.w("down", h, ir)?,
        })
    }
}

fn bind_mtp(
    s: &ArtifactWeightStore,
    d: &Directory,
    m: &DrafterTargetMeta,
) -> ModelResult<MtpWeights> {
    let attn = m
        .attention
        .ok_or_else(|| ModelError::InvalidConfig("MTP needs attention".into()))?;
    let ffn_cfg = m
        .ffn
        .ok_or_else(|| ModelError::InvalidConfig("MTP needs ffn".into()))?;
    let (b, l) = (
        Binder(s, d, "mtp/".into()),
        Binder(s, d, "mtp/layers/0/".into()),
    );
    let (h, qw, kw, hd) = (
        m.hidden_size,
        attn.query_width() as u32,
        attn.key_width() as u32,
        attn.head_dim,
    );
    let a = l.sub("attention/");
    let att = AttentionWeights {
        query: a.w("query", qw, h)?,
        key: a.w("key", kw, h)?,
        gate: a.w("gate", qw, h)?,
        value: a.w("value", kw, h)?,
        query_norm: a.bf1("query_norm", hd)?,
        key_norm: a.bf1("key_norm", hd)?,
        output: a.w("output", h, qw)?,
    };
    let attention = Box::new(att);
    let ffn = match ffn_cfg {
        FfnConfig::Dense(dc) => {
            FfnWeights::Dense(Box::new(l.mlp("mlp/", h, dc.intermediate_size)?))
        }
        FfnConfig::Moe(mc) => {
            let mp = l.sub("moe/");
            let experts = (0..mc.num_experts)
                .map(|e| mp.mlp(&format!("experts/{e}/"), h, mc.moe_intermediate_size))
                .collect::<ModelResult<Vec<_>>>()?;
            let shared = SharedMoeBranch {
                mlp: mp.mlp("shared/", h, mc.shared_expert_intermediate_size)?,
                score_gate: None,
            };
            FfnWeights::Moe(Box::new(MoeFfnWeights {
                router: mp.w("router", mc.num_experts, h)?,
                shared_score: mp.w("shared_score", 1, h)?,
                experts,
                shared,
            }))
        }
    };
    Ok(MtpWeights {
        input_projection: b.w("input_projection", h, 2 * h)?,
        embedding_norm: b.bf1("embedding_norm", h)?,
        hidden_norm: b.bf1("hidden_norm", h)?,
        final_norm: b.bf1("final_norm", h)?,
        block_input_norm: l.bf1("input_norm", h)?,
        block_post_attention_norm: l.bf1("post_attention_norm", h)?,
        attention,
        ffn,
    })
}

fn bind_layer(
    b: &Binder<'_>,
    k: DrafterKind,
    c: &DraftBackboneConfig,
    h: u32,
    i: u32,
) -> ModelResult<DraftLayerWeights> {
    let (l, br) = (
        b.sub(&format!("layers/{i}/")),
        b.sub(&format!("bridge/layers/{i}/")),
    );
    let a = l.sub("attention/");
    let (qw, kw, hd) = (
        c.attention.query_width() as u32,
        c.attention.key_width() as u32,
        c.attention.head_dim,
    );
    let (kc, conv_rows) = (
        c.conv_kernel_size,
        2 * c.conv_kernel_size * (h / c.conv_group_size.max(1)),
    );
    let conv = |nm: &str| -> ModelResult<DynamicConvWeights> {
        let cb = l.sub(nm);
        let sh = [2, u64::from(kc), u64::from(h)];
        Ok(DynamicConvWeights {
            base_kernel: cb.bind("base_kernel", &sh, Some(QType::Bf16))?,
            kernel_projection: cb.w("kernel_projection", conv_rows, h)?,
        })
    };
    let (is_sp, is_df, is_sn) = (
        k == DrafterKind::DSpark,
        k == DrafterKind::DFlash2,
        k == DrafterKind::DSpine,
    );
    let attention = DraftAttnWeights {
        query: a.w("query", qw, h)?,
        key: a.w("key", kw, h)?,
        value: a.w("value", kw, h)?,
        context_key: a.w("context_key", kw, h)?,
        context_value: a.w("context_value", kw, h)?,
        query_norm: a.bf1("query_norm", hd)?,
        key_norm: a.bf1("key_norm", hd)?,
        output: a.w("output", h, qw)?,
    };
    Ok(DraftLayerWeights {
        input_norm: l.bf1("input_norm", h)?,
        post_attention_norm: l.bf1("post_attention_norm", h)?,
        attention,
        mlp: l.mlp("mlp/", h, c.intermediate_size)?,
        context_norm: is_sp.then(|| l.bf1("context_norm", h)).transpose()?,
        context_key_norm: is_sp.then(|| a.bf1("context_key_norm", hd)).transpose()?,
        attention_conv: is_df.then(|| conv("attention_conv/")).transpose()?,
        mlp_conv: is_df.then(|| conv("mlp_conv/")).transpose()?,
        bridge_read: is_sn.then(|| br.w("read", c.code_size, h)).transpose()?,
        bridge_write: is_sn.then(|| br.w("write", h, c.bridge_rank)).transpose()?,
    })
}

#[allow(clippy::too_many_arguments)]
fn bind_block(
    k: DrafterKind,
    ctx: &CudaContext,
    stream: &CudaStream,
    cache: &KernelCache,
    s: &ArtifactWeightStore,
    d: &Directory,
    c: &DraftBackboneConfig,
    m: &DrafterTargetMeta,
    head: &DeviceWeight,
) -> ModelResult<BlockDrafterWeights> {
    let comp = ["mtp/", "dflash2/", "dspark/", "dspine/"][k as usize];
    let (b, h, v) = (Binder(s, d, comp.into()), m.hidden_size, m.vocab_size);
    let layers = (0..c.num_hidden_layers)
        .map(|i| bind_layer(&b, k, c, h, i))
        .collect::<ModelResult<Vec<_>>>()?;
    let final_norm = b.bf1("final_norm", h)?;
    let feat_w = (c.target_layer_ids.len() as u32) * h;
    let feature_projection = (k != DrafterKind::DSpark)
        .then(|| b.w("feature_projection", h, feat_w))
        .transpose()?;
    let context_norm = (k != DrafterKind::DSpark)
        .then(|| b.bf1("context_norm", h))
        .transpose()?;
    let tail = match k {
        DrafterKind::DFlash2 => {
            let (cs_b, sr) = (b.sub("candidate_selector/"), c.selector_rank);
            DrafterTailWeights::DFlash2 {
                selector_hidden: cs_b.w("hidden_projection", sr, h)?,
                pred_codebook: cs_b.bf2("predecessor_codebook", v, sr)?,
                succ_codebook: cs_b.bf2("successor_codebook", v, sr)?,
            }
        }
        DrafterKind::DSpark => {
            let (mk, mr) = (b.sub("markov/"), c.markov_rank);
            let nl = c.num_hidden_layers + 1;
            let nt = c.target_layer_ids.len() as u32;
            DrafterTailWeights::DSpark {
                feature_weights: b.bf2("feature_weights", nl, nt)?,
                mask_embedding: b.bf1("mask_embedding", h)?,
                markov_ctx_norm: mk.bf1("context_norm", h)?,
                markov_emb: mk.bf2("embedding", v, mr)?,
                markov_proj: mk.w("projection", 3 * mr, 2 * mr + 2 * h)?,
                markov_proj_bias: mk.bf1("projection_bias", 3 * mr)?,
                fold: mk.w("fold", v, mr)?,
                fold_bias: mk.bf1("fold_bias", v)?,
            }
        }
        DrafterKind::DSpine => {
            let (br_b, br) = (b.sub("bridge/"), c.bridge_rank);
            let hw = br_b.bf2("head_write", br, h)?;
            let tg_table = crate::drafter_kernels::build_dspine_tg_table(
                cache,
                ctx,
                stream,
                &hw,
                &final_norm,
                head,
                br as usize,
                h as usize,
                v as usize,
            )?;
            DrafterTailWeights::DSpine {
                bridge_proj: br_b.w("projection", 3 * br, c.code_size)?,
                gate_bias: br_b.bf1("gate_bias", br)?,
                sender_table: br_b.bf2("sender_table", v, 2 * br)?,
                tg_table,
            }
        }
        DrafterKind::Mtp => unreachable!(),
    };
    Ok(BlockDrafterWeights {
        final_norm,
        feature_projection,
        context_norm,
        layers,
        tail,
    })
}
