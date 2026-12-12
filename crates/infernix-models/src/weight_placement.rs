//! VRAM-aware placement planner and host/device BF16 embedding gather helper.

use std::sync::Arc;

use infernix_artifact::formats::{parse_format_name, parse_layout_name};
use infernix_artifact::schema::{ArtifactObject, Directory};
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer, PinnedHostBuffer};
use infernix_core::tuning::active_tuning;
use infernix_core::weight::{QType, QuantLayout};
use infernix_ops::KernelCache;
use infernix_ops::elementwise::embed_gather_bf16;

use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::weights_loader::{DeviceWeight, DeviceWeightBacking};

/// Summary of tensor memory placement across GPU device VRAM and host RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlacementPlan {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub skipped_vision_bytes: u64,
    pub host_embedding: bool,
    pub embed_object_id: Option<String>,
}

/// Plans which tensor objects stay on GPU vs host RAM (and skipped `vision/*` objects).
pub fn plan_text_weight_placement(
    dir: &Directory,
    device_free: u64,
    load_vision: bool,
    force_embedding_host: bool,
) -> WeightPlacementPlan {
    let tied = dir
        .components
        .get("text")
        .and_then(|c| c.config.get("tie_word_embeddings"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let embed_match = dir.bindings.get("text/token_embedding").and_then(|b| {
        if b.parts.len() == 1 && b.parts[0].begin == 0 {
            let idx = b.parts[0].object.0;
            match dir.objects.get(idx) {
                Some(ArtifactObject::Tensor(t))
                    if parse_format_name(&t.format).ok() == Some(QType::Bf16)
                        && parse_layout_name(&t.layout).ok() == Some(QuantLayout::Contiguous)
                        && b.parts[0].end == t.shape.iter().product::<u64>() =>
                {
                    Some((idx, t.id.clone()))
                }
                _ => None,
            }
        } else {
            None
        }
    });
    let embed_obj_idx = embed_match.as_ref().map(|(idx, _)| *idx);
    let embed_object_id = embed_match.map(|(_, id)| id);

    let mut embed_bytes = 0u64;
    let mut skipped_vision_bytes = 0u64;
    let mut other_device_bytes = 0u64;

    for (idx, obj) in dir.objects.iter().enumerate() {
        let Some(t) = obj.as_tensor() else {
            continue;
        };
        if !load_vision && t.id.starts_with("vision/") {
            skipped_vision_bytes = skipped_vision_bytes.saturating_add(t.bytes);
            continue;
        }
        if embed_obj_idx == Some(idx) {
            embed_bytes = embed_bytes.saturating_add(t.bytes);
            continue;
        }
        other_device_bytes = other_device_bytes.saturating_add(t.bytes);
    }

    let models = &active_tuning().models;
    let host_embedding = if tied || embed_bytes == 0 {
        false
    } else if force_embedding_host || models.force_embedding_host {
        true
    } else {
        other_device_bytes
            .saturating_add(embed_bytes)
            .saturating_add(models.vram_embed_headroom_bytes)
            > device_free
            && other_device_bytes < device_free
    };

    let (device_bytes, host_bytes) = if host_embedding {
        (other_device_bytes, embed_bytes)
    } else {
        (other_device_bytes.saturating_add(embed_bytes), 0)
    };

    WeightPlacementPlan {
        device_bytes,
        host_bytes,
        skipped_vision_bytes,
        host_embedding,
        embed_object_id: if host_embedding {
            embed_object_id
        } else {
            None
        },
    }
}

/// Gathers `tokens` into `[tokens.len(), hidden]` BF16 on GPU using reusable pinned host staging.
#[allow(clippy::too_many_arguments)]
pub fn gather_embeddings_bf16_async(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    weight: &DeviceWeight,
    tokens: &[i32],
    tok_i32_buf: &mut DeviceBuffer,
    pinned_tok: &mut PinnedHostBuffer,
    pinned_embed: &mut PinnedHostBuffer,
    dst_bf16: &mut DeviceBuffer,
    hidden: usize,
    vocab: usize,
) -> ModelResult<()> {
    match &weight.backing {
        DeviceWeightBacking::Direct { device_ptr, .. } => {
            ForwardScratch::upload_i32_async(tok_i32_buf, pinned_tok, ctx, stream, tokens)?;
            embed_gather_bf16(
                cache,
                ctx,
                stream,
                *device_ptr,
                tok_i32_buf.as_device_ptr(),
                dst_bf16.as_device_ptr(),
                tokens.len(),
                hidden,
                vocab,
            )?;
            Ok(())
        }
        DeviceWeightBacking::HostBf16 { host_bytes, .. } => gather_host_bf16_async(
            ctx,
            stream,
            host_bytes,
            tokens,
            pinned_embed,
            dst_bf16,
            hidden,
            vocab,
        ),
        DeviceWeightBacking::QuantizedRowSlice { .. } => Err(ModelError::ShapeMismatch {
            name: weight.name.clone(),
            detail: "embedding table cannot be a quantized row slice".into(),
        }),
    }
}

/// Gathers `tokens` into `[tokens.len(), hidden]` BF16 on GPU from either device or host embeddings.
#[allow(clippy::too_many_arguments)]
pub fn gather_embeddings_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    weight: &DeviceWeight,
    tokens: &[i32],
    tok_i32_buf: &mut DeviceBuffer,
    dst_bf16: &mut DeviceBuffer,
    hidden: usize,
    vocab: usize,
) -> ModelResult<()> {
    match &weight.backing {
        DeviceWeightBacking::Direct { device_ptr, .. } => {
            ForwardScratch::upload_i32(tok_i32_buf, ctx, stream, tokens)?;
            embed_gather_bf16(
                cache,
                ctx,
                stream,
                *device_ptr,
                tok_i32_buf.as_device_ptr(),
                dst_bf16.as_device_ptr(),
                tokens.len(),
                hidden,
                vocab,
            )?;
            Ok(())
        }
        DeviceWeightBacking::HostBf16 { host_bytes, .. } => {
            gather_host_bf16_to_device(stream, host_bytes, tokens, dst_bf16, hidden, vocab)
        }
        DeviceWeightBacking::QuantizedRowSlice { .. } => Err(ModelError::ShapeMismatch {
            name: weight.name.clone(),
            detail: "embedding table cannot be a quantized row slice".into(),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_host_bf16_async(
    ctx: &CudaContext,
    stream: &CudaStream,
    host_bytes: &Arc<Vec<u8>>,
    tokens: &[i32],
    pinned_embed: &mut PinnedHostBuffer,
    dst_bf16: &mut DeviceBuffer,
    hidden: usize,
    vocab: usize,
) -> ModelResult<()> {
    let row_bytes = hidden
        .checked_mul(2)
        .ok_or_else(|| ModelError::InvalidInput("embedding row byte size overflow".into()))?;
    let total_bytes = tokens
        .len()
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::InvalidInput("embedding gather buffer overflow".into()))?;
    if total_bytes == 0 {
        return Ok(());
    }
    ForwardScratch::ensure_pinned_on_stream(
        pinned_embed,
        ctx,
        &crate::forward_scratch::CudaContextStreamRef(stream),
        total_bytes,
    )?;
    let gathered = &mut pinned_embed.as_mut_slice()[..total_bytes];
    for (i, &tok) in tokens.iter().enumerate() {
        let dst_off = i * row_bytes;
        if tok >= 0 && (tok as usize) < vocab {
            let src_off = (tok as usize) * row_bytes;
            let src_end = src_off + row_bytes;
            if src_end <= host_bytes.len() {
                gathered[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&host_bytes[src_off..src_end]);
                continue;
            }
        }
        gathered[dst_off..dst_off + row_bytes].fill(0);
    }
    // SAFETY: `pinned_embed` is page-locked and prior stream work completed before step start.
    unsafe { dst_bf16.copy_from_host_async(gathered, stream)? };
    Ok(())
}

fn gather_host_bf16_to_device(
    stream: &CudaStream,
    host_bytes: &Arc<Vec<u8>>,
    tokens: &[i32],
    dst_bf16: &mut DeviceBuffer,
    hidden: usize,
    vocab: usize,
) -> ModelResult<()> {
    let row_bytes = hidden
        .checked_mul(2)
        .ok_or_else(|| ModelError::InvalidInput("embedding row byte size overflow".into()))?;
    let total_bytes = tokens
        .len()
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::InvalidInput("embedding gather buffer overflow".into()))?;
    let mut gathered = vec![0u8; total_bytes];
    for (i, &tok) in tokens.iter().enumerate() {
        if tok >= 0 && (tok as usize) < vocab {
            let src_off = (tok as usize) * row_bytes;
            let src_end = src_off + row_bytes;
            if src_end <= host_bytes.len() {
                let dst_off = i * row_bytes;
                gathered[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&host_bytes[src_off..src_end]);
            }
        }
    }
    if !gathered.is_empty() {
        stream.synchronize()?;
        dst_bf16.copy_from_host(&gathered)?;
    }
    Ok(())
}

pub(crate) fn peft_lora_to_bf16(
    dtype: infernix_artifact::safetensors::SafetensorsDType,
    raw: &[u8],
) -> ModelResult<Vec<u8>> {
    use infernix_artifact::safetensors::SafetensorsDType;
    match dtype {
        SafetensorsDType::BF16 => Ok(raw.to_vec()),
        SafetensorsDType::F32 => Ok(raw
            .chunks_exact(4)
            .flat_map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                half::bf16::from_f32(v).to_bits().to_le_bytes()
            })
            .collect()),
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported LoRA adapter dtype {other:?}"
        ))),
    }
}

pub(crate) fn map_peft_module_to_binding(mod_path: &str) -> String {
    let trimmed = mod_path
        .strip_prefix("model.language_model.")
        .or_else(|| mod_path.strip_prefix("model."))
        .unwrap_or(mod_path);
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() == 4 && parts[0] == "layers" {
        let layer = parts[1];
        let leaf = match (parts[2], parts[3]) {
            ("self_attn", "q_proj") => "attention/query",
            ("self_attn", "k_proj") => "attention/key",
            ("self_attn", "v_proj") => "attention/value",
            ("self_attn", "o_proj") => "attention/output",
            ("mlp", "gate_proj") => "mlp/gate",
            ("mlp", "up_proj") => "mlp/up",
            ("mlp", "down_proj") => "mlp/down",
            ("linear_attn", "in_proj_z") => "gdn/z",
            ("linear_attn", "in_proj_a") => "gdn/a_projection",
            ("linear_attn", "in_proj_b") => "gdn/b_projection",
            ("linear_attn", "out_proj") => "gdn/output",
            _ => return trimmed.replace('.', "/"),
        };
        return format!("text/layers/{layer}/{leaf}");
    }
    trimmed.replace('.', "/")
}
