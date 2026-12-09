//! Logical weight bindings for Qwen3.5 Dense & MoE (`src/models/qwen3_5/load/text.cpp`).

use infernix_artifact::schema::Directory;
use infernix_core::weight::QType;

use crate::ablate::AblateLayerCut;
use crate::error::ModelResult;
use crate::gdn_layer::GdnWeights;
use crate::moe_dispatch::{ExpertWeights, SharedMoeBranch};
use crate::qwen3_5_config::{FfnConfig, MixerKind, TextConfig};
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

pub struct AttentionWeights {
    pub query: DeviceWeight,
    pub key: DeviceWeight,
    pub gate: DeviceWeight,
    pub value: DeviceWeight,
    pub query_norm: DeviceWeight,
    pub key_norm: DeviceWeight,
    pub output: DeviceWeight,
}

pub enum MixerWeights {
    Attention(Box<AttentionWeights>),
    Gdn(Box<GdnWeights>),
}

pub struct MoeFfnWeights {
    pub router: DeviceWeight,
    pub shared_score: DeviceWeight,
    pub experts: Vec<ExpertWeights>,
    pub shared: SharedMoeBranch,
}

pub enum FfnWeights {
    Dense(Box<ExpertWeights>),
    Moe(Box<MoeFfnWeights>),
}

pub struct BlockWeights {
    pub input_norm: DeviceWeight,
    pub post_attention_norm: DeviceWeight,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
    pub ablate_cut: Option<AblateLayerCut>,
}

pub struct Qwen3_5Weights {
    pub token_embedding: DeviceWeight,
    pub output_head: DeviceWeight,
    pub final_norm: DeviceWeight,
    pub layers: Vec<BlockWeights>,
}

/// Binds all Qwen3.5 text parameters against an uploaded [`ArtifactWeightStore`].
pub fn bind_qwen3_5_weights(
    store: &ArtifactWeightStore,
    dir: &Directory,
    cfg: &TextConfig,
    mut ablate_cuts: Vec<Option<AblateLayerCut>>,
) -> ModelResult<Qwen3_5Weights> {
    let h = u64::from(cfg.hidden_size);
    let v = u64::from(cfg.vocab_size);
    let token_embedding = store.bind(dir, "text/token_embedding", &[v, h], Some(QType::Bf16))?;
    let output_head = if cfg.tie_word_embeddings && !dir.bindings.contains_key("text/output_head") {
        token_embedding.clone()
    } else {
        store.bind(dir, "text/output_head", &[v, h], None)?
    };
    let final_norm = store.bind(dir, "text/final_norm", &[h], Some(QType::Bf16))?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
    for (idx, &mk) in cfg.layer_types.iter().enumerate() {
        let p = format!("text/layers/{idx}/");
        let input_norm = store.bind(dir, &format!("{p}input_norm"), &[h], Some(QType::Bf16))?;
        let post_attention_norm = store.bind(
            dir,
            &format!("{p}post_attention_norm"),
            &[h],
            Some(QType::Bf16),
        )?;

        let mixer = match mk {
            MixerKind::FullAttention => {
                let a = cfg.attention.expect("full attention requires config");
                let (q, k, hd) = (a.query_width(), a.key_width(), u64::from(a.head_dim));
                MixerWeights::Attention(Box::new(AttentionWeights {
                    query: store.bind(dir, &format!("{p}attention/query"), &[q, h], None)?,
                    key: store.bind(dir, &format!("{p}attention/key"), &[k, h], None)?,
                    gate: store.bind(dir, &format!("{p}attention/gate"), &[q, h], None)?,
                    value: store.bind(dir, &format!("{p}attention/value"), &[k, h], None)?,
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
                    output: store.bind(dir, &format!("{p}attention/output"), &[h, q], None)?,
                }))
            }
            MixerKind::LinearAttention => {
                let g = cfg.gdn.expect("GDN layer requires gdn config");
                let (kw, vw) = (g.key_width(), g.value_width());
                let (vh, vd, ck, cc) = (
                    u64::from(g.linear_num_value_heads),
                    u64::from(g.linear_value_head_dim),
                    u64::from(g.linear_conv_kernel_dim),
                    g.conv_channels(),
                );
                MixerWeights::Gdn(Box::new(GdnWeights {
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

        let ffn = match cfg.ffn {
            FfnConfig::Dense(d) => {
                let ir = u64::from(d.intermediate_size);
                FfnWeights::Dense(Box::new(ExpertWeights {
                    gate: store.bind(dir, &format!("{p}mlp/gate"), &[ir, h], None)?,
                    up: store.bind(dir, &format!("{p}mlp/up"), &[ir, h], None)?,
                    down: store.bind(dir, &format!("{p}mlp/down"), &[h, ir], None)?,
                }))
            }
            FfnConfig::Moe(m) => {
                let (ne, ir, sh_ir) = (
                    u64::from(m.num_experts),
                    u64::from(m.moe_intermediate_size),
                    u64::from(m.shared_expert_intermediate_size),
                );
                let mp = format!("{p}moe/");
                let mut experts = Vec::with_capacity(m.num_experts as usize);
                for e in 0..m.num_experts {
                    let ep = format!("{mp}experts/{e}/");
                    experts.push(ExpertWeights {
                        gate: store.bind(dir, &format!("{ep}gate"), &[ir, h], None)?,
                        up: store.bind(dir, &format!("{ep}up"), &[ir, h], None)?,
                        down: store.bind(dir, &format!("{ep}down"), &[h, ir], None)?,
                    });
                }
                FfnWeights::Moe(Box::new(MoeFfnWeights {
                    router: store.bind(dir, &format!("{mp}router"), &[ne, h], None)?,
                    shared_score: store.bind(dir, &format!("{mp}shared_score"), &[1, h], None)?,
                    experts,
                    shared: SharedMoeBranch {
                        mlp: ExpertWeights {
                            gate: store.bind(
                                dir,
                                &format!("{mp}shared/gate"),
                                &[sh_ir, h],
                                None,
                            )?,
                            up: store.bind(dir, &format!("{mp}shared/up"), &[sh_ir, h], None)?,
                            down: store.bind(
                                dir,
                                &format!("{mp}shared/down"),
                                &[h, sh_ir],
                                None,
                            )?,
                        },
                        score_gate: None,
                    },
                }))
            }
        };

        let ablate_cut = if idx < ablate_cuts.len() {
            ablate_cuts[idx].take()
        } else {
            None
        };
        layers.push(BlockWeights {
            input_norm,
            post_attention_norm,
            mixer,
            ffn,
            ablate_cut,
        });
    }

    Ok(Qwen3_5Weights {
        token_embedding,
        output_head,
        final_norm,
        layers,
    })
}
