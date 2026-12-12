//! Logical parameter bindings for Inkling 2 Loop models (`src/models/inkling2/weights.h`).

use half::bf16;
use infernix_artifact::schema::Directory;
use infernix_core::cuda::DeviceBuffer;
use infernix_core::weight::QType;
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::gated_blend_bf16;

use crate::error::ModelResult;
use crate::gpu_exec::GpuExec;
use crate::inkling2_config::{AttentionKind, TextConfig};
use crate::moe_dispatch::ExpertWeights;
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

pub struct InklingAttentionWeights {
    pub query: DeviceWeight,
    pub gate: DeviceWeight,
    pub key: DeviceWeight,
    pub value: DeviceWeight,
    pub sink: Option<DeviceWeight>,
    pub output: DeviceWeight,
}

pub struct MessageGateWeights {
    pub down: DeviceWeight,
    pub forget: DeviceWeight,
    pub gain: DeviceWeight,
}

pub struct InklingLayerWeights {
    pub kind: AttentionKind,
    pub attention_norm: DeviceWeight,
    pub mlp_norm: DeviceWeight,
    pub attention_mix_query: Option<DeviceWeight>,
    pub mlp_mix_query: DeviceWeight,
    pub attention: InklingAttentionWeights,
    pub mlp_gate_msg: Option<MessageGateWeights>,
    pub router: DeviceWeight,
    pub router_bias: Option<DeviceWeight>,
    pub experts: Vec<ExpertWeights>,
}

pub struct Inkling2Weights {
    pub token_embedding: DeviceWeight,
    pub final_norm: DeviceWeight,
    pub output_head: DeviceWeight,
    pub layers: Vec<InklingLayerWeights>,
}

/// Binds all Inkling 2 parameters against an uploaded [`ArtifactWeightStore`].
pub fn bind_inkling2_weights(
    store: &ArtifactWeightStore,
    dir: &Directory,
    cfg: &TextConfig,
) -> ModelResult<Inkling2Weights> {
    let h = u64::from(cfg.hidden_size);
    let v = u64::from(cfg.vocab_size);
    let q = cfg.query_width();
    let k = cfg.key_width();
    let nh = u64::from(cfg.heads);
    let ne = u64::from(cfg.experts);
    let ir = u64::from(cfg.intermediate);
    let r = u64::from(cfg.loop_cfg.message_rank);

    let token_embedding = store.bind(dir, "text/token_embedding", &[v, h], Some(QType::Bf16))?;
    let final_norm = store.bind(dir, "text/final_norm", &[h], Some(QType::Bf16))?;
    let output_head = store.bind(dir, "text/output_head", &[v, h], None)?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
    for l in 0..cfg.num_hidden_layers {
        let p = format!("text/layers/{l}/");
        let kind = cfg.layer_types[l as usize];
        let attention_norm =
            store.bind(dir, &format!("{p}attention_norm"), &[h], Some(QType::Bf16))?;
        let mlp_norm = store.bind(dir, &format!("{p}mlp_norm"), &[h], Some(QType::Bf16))?;
        let attention_mix_query = if l > 0 {
            Some(store.bind(
                dir,
                &format!("{p}attention_mix_query"),
                &[h],
                Some(QType::Fp32),
            )?)
        } else {
            None
        };
        let mlp_mix_query =
            store.bind(dir, &format!("{p}mlp_mix_query"), &[h], Some(QType::Fp32))?;

        let attention = InklingAttentionWeights {
            query: store.bind(dir, &format!("{p}attention/query"), &[q, h], None)?,
            gate: store.bind(dir, &format!("{p}attention/gate"), &[q, h], None)?,
            key: store.bind(dir, &format!("{p}attention/key"), &[k, h], None)?,
            value: store.bind(dir, &format!("{p}attention/value"), &[k, h], None)?,
            sink: store.optional(dir, &format!("{p}attention/sink"), &[nh], Some(QType::Fp32))?,
            output: store.bind(dir, &format!("{p}attention/output"), &[h, q], None)?,
        };

        let mlp_gate_msg =
            if cfg.in_core(l) && dir.bindings.contains_key(&format!("{p}messages/mlp/down")) {
                Some(MessageGateWeights {
                    down: store.bind(dir, &format!("{p}messages/mlp/down"), &[r, 2 * h], None)?,
                    forget: store.bind(dir, &format!("{p}messages/mlp/forget"), &[h, r], None)?,
                    gain: store.bind(dir, &format!("{p}messages/mlp/gain"), &[h, r], None)?,
                })
            } else {
                None
            };

        let mp = format!("{p}moe/");
        let router = store.bind(dir, &format!("{mp}router"), &[ne, h], None)?;
        let router_bias =
            store.optional(dir, &format!("{mp}router_bias"), &[ne], Some(QType::Fp32))?;
        let mut experts = Vec::with_capacity(cfg.experts as usize);
        for e in 0..cfg.experts {
            let ep = format!("{mp}experts/{e}/");
            experts.push(ExpertWeights {
                gate: store.bind(dir, &format!("{ep}gate"), &[ir, h], None)?,
                up: store.bind(dir, &format!("{ep}up"), &[ir, h], None)?,
                down: store.bind(dir, &format!("{ep}down"), &[h, ir], None)?,
            });
        }

        layers.push(InklingLayerWeights {
            kind,
            attention_norm,
            mlp_norm,
            attention_mix_query,
            mlp_mix_query,
            attention,
            mlp_gate_msg,
            router,
            router_bias,
            experts,
        });
    }

    Ok(Inkling2Weights {
        token_embedding,
        final_norm,
        output_head,
        layers,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_message_gate(
    ex: GpuExec<'_>,
    gate: &MessageGateWeights,
    x: &DeviceBuffer,
    msg: &DeviceBuffer,
    out: &DeviceBuffer,
    t: usize,
    h: usize,
    rank: usize,
    eps: f32,
) -> ModelResult<()> {
    let ones = vec![bf16::from_f32(1.0).to_bits(); h];
    let ones_raw: Vec<u8> = ones.iter().flat_map(|b| b.to_le_bytes()).collect();
    let mut ones_dev = DeviceBuffer::alloc(ex.ctx, ones_raw.len())?;
    ones_dev.copy_from_host(&ones_raw)?;

    let (xn, mn, cat) = (
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * 2 * h)?,
    );
    ex.rmsnorm(
        x,
        ones_dev.as_device_ptr(),
        &xn,
        t,
        h,
        eps,
        RmsEpilogue::Plain,
    )?;
    ex.rmsnorm(
        msg,
        ones_dev.as_device_ptr(),
        &mn,
        t,
        h,
        eps,
        RmsEpilogue::Plain,
    )?;
    ex.scatter_2d(&xn, &cat, t, h, 2 * h, 0)?;
    ex.scatter_2d(&mn, &cat, t, h, 2 * h, h)?;

    let (z, f_buf, g_buf) = (
        ex.alloc_bf16(t * rank)?,
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * h)?,
    );
    ex.project(&gate.down, &cat, t, &z)?;
    ex.project(&gate.forget, &z, t, &f_buf)?;
    ex.project(&gate.gain, &z, t, &g_buf)?;
    gated_blend_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        x.as_device_ptr(),
        msg.as_device_ptr(),
        f_buf.as_device_ptr(),
        g_buf.as_device_ptr(),
        out.as_device_ptr(),
        t * h,
    )?;
    ex.stream.synchronize()?;
    Ok(())
}
