//! GPU-resident Activation Beacon weights uploaded from an `activation-beacon-v1` sidecar.

use infernix_artifact::beacon_sidecar::{BeaconSidecar, BeaconSidecarConfig};
use infernix_core::cuda::{CudaContext, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};

use crate::error::{ModelError, ModelResult};
use crate::qwen3_5_config::{MixerKind, TextConfig};

/// Device-resident BF16 projection tensors for one `MHA^b` attention layer.
pub struct BeaconLayerWeights {
    pub q_proj: DeviceBuffer,
    pub q_geom: WeightGeometry,
    pub k_proj: DeviceBuffer,
    pub k_geom: WeightGeometry,
    pub v_proj: DeviceBuffer,
    pub v_geom: WeightGeometry,
    pub o_proj: DeviceBuffer,
    pub o_geom: WeightGeometry,
    pub gate_proj: Option<(DeviceBuffer, WeightGeometry)>,
    pub q_norm: Option<DeviceBuffer>,
    pub k_norm: Option<DeviceBuffer>,
}

/// Complete GPU Activation Beacon adapter uploaded alongside frozen base Qwen3.5 weights.
pub struct BeaconAdapterWeights {
    pub config: BeaconSidecarConfig,
    /// `[1, hidden_size]` BF16 learned beacon token embedding.
    pub beacon_embedding: DeviceBuffer,
    /// One `MHA^b` projection set per full-attention layer in transformer order.
    pub layers: Vec<BeaconLayerWeights>,
}

fn upload_dev(ctx: &CudaContext, bytes: &[u8]) -> ModelResult<DeviceBuffer> {
    let mut buf = DeviceBuffer::alloc(ctx, bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

impl BeaconAdapterWeights {
    /// Validates `sidecar` against base `cfg` and uploads BF16 weights to GPU.
    pub fn from_sidecar(
        ctx: &CudaContext,
        sidecar: &BeaconSidecar,
        cfg: &TextConfig,
    ) -> ModelResult<Self> {
        let sc = &sidecar.config;
        let attn = cfg.attention.ok_or_else(|| {
            ModelError::InvalidInput("Beacon adapter requires model full-attention config".into())
        })?;
        let full_attn_count = cfg
            .layer_types
            .iter()
            .filter(|&&m| m == MixerKind::FullAttention)
            .count();

        if sc.hidden_size != cfg.hidden_size as usize {
            return Err(ModelError::ShapeMismatch {
                name: "beacon_adapter.hidden_size".into(),
                detail: format!("{} != model {}", sc.hidden_size, cfg.hidden_size),
            });
        }
        if sc.num_attention_layers != full_attn_count {
            return Err(ModelError::ShapeMismatch {
                name: "beacon_adapter.num_attention_layers".into(),
                detail: format!(
                    "{} != model full-attention {full_attn_count}",
                    sc.num_attention_layers
                ),
            });
        }
        if sc.num_heads != attn.num_attention_heads as usize
            || sc.num_kv_heads != attn.num_key_value_heads as usize
            || sc.head_dim != attn.head_dim as usize
        {
            return Err(ModelError::ShapeMismatch {
                name: "beacon_adapter.attention_heads".into(),
                detail: format!(
                    "adapter ({}, {}, {}) != model ({}, {}, {})",
                    sc.num_heads,
                    sc.num_kv_heads,
                    sc.head_dim,
                    attn.num_attention_heads,
                    attn.num_key_value_heads,
                    attn.head_dim,
                ),
            });
        }

        let h = sc.hidden_size as u64;
        let qw = (sc.num_heads * sc.head_dim) as u64;
        let kw = (sc.num_kv_heads * sc.head_dim) as u64;
        let q_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[qw, h])?;
        let k_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[kw, h])?;
        let v_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[kw, h])?;
        let o_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[h, qw])?;

        let beacon_embedding = upload_dev(ctx, &sidecar.beacon_embedding_bf16)?;
        let mut layers = Vec::with_capacity(sidecar.layers.len());
        for lt in &sidecar.layers {
            let gate_proj = match &lt.gate_proj_bf16 {
                Some(bytes) => Some((upload_dev(ctx, bytes)?, q_geom.clone())),
                None => None,
            };
            let q_norm = match &lt.q_norm_bf16 {
                Some(bytes) => Some(upload_dev(ctx, bytes)?),
                None => None,
            };
            let k_norm = match &lt.k_norm_bf16 {
                Some(bytes) => Some(upload_dev(ctx, bytes)?),
                None => None,
            };
            layers.push(BeaconLayerWeights {
                q_proj: upload_dev(ctx, &lt.q_proj_bf16)?,
                q_geom: q_geom.clone(),
                k_proj: upload_dev(ctx, &lt.k_proj_bf16)?,
                k_geom: k_geom.clone(),
                v_proj: upload_dev(ctx, &lt.v_proj_bf16)?,
                v_geom: v_geom.clone(),
                o_proj: upload_dev(ctx, &lt.o_proj_bf16)?,
                o_geom: o_geom.clone(),
                gate_proj,
                q_norm,
                k_norm,
            });
        }
        Ok(Self {
            config: sc.clone(),
            beacon_embedding,
            layers,
        })
    }
}
