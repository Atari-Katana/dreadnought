//! VRAM-aware placement planner and host/device BF16 embedding gather helper.

use std::sync::Arc;

use infer_artifact::formats::{parse_format_name, parse_layout_name};
use infer_artifact::schema::{ArtifactObject, Directory};
use infer_core::cuda::{CudaContext, CudaStream, DeviceBuffer, PinnedHostBuffer};
use infer_core::tuning::active_tuning;
use infer_core::weight::{QType, QuantLayout};
use infer_ops::KernelCache;
use infer_ops::elementwise::embed_gather_bf16;

use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::weights_loader::{DeviceWeight, DeviceWeightBacking};

/// Prefixes belonging to non-text / auxiliary components skipped when loading text-only models.
pub const NON_TEXT_SKIP_PREFIXES: &[&str] = &[
    "mtp/",
    "dflash2/",
    "dspark/",
    "dspine/",
    "drafter/",
    "proposal/",
];

/// Returns binding prefixes to skip during weight loading.
pub fn load_skip_prefixes(load_vision: bool, load_drafter: bool) -> Vec<&'static str> {
    let mut out = if load_drafter {
        Vec::new()
    } else {
        NON_TEXT_SKIP_PREFIXES.to_vec()
    };
    if !load_vision {
        out.push("vision/");
    }
    out
}

/// Returns binding prefixes to skip during text-only weight loading.
pub fn text_skip_prefixes(load_vision: bool) -> Vec<&'static str> {
    load_skip_prefixes(load_vision, false)
}

/// Computes per-object skip mask using both direct object ID prefixes and `dir.bindings`.
/// An object is skipped if its own ID starts with a skipped prefix, or if at least one binding
/// references it and every binding referencing it starts with a skipped prefix.
pub fn object_skip_mask(dir: &Directory, skip_prefixes: &[&str]) -> Vec<bool> {
    let n = dir.objects.len();
    if skip_prefixes.is_empty() {
        return vec![false; n];
    }
    let mut bound_total = vec![0u32; n];
    let mut bound_skipped = vec![0u32; n];
    for (name, binding) in &dir.bindings {
        let is_skip = skip_prefixes.iter().any(|p| name.starts_with(p));
        for part in &binding.parts {
            let oi = part.object.0;
            if oi < n {
                bound_total[oi] = bound_total[oi].saturating_add(1);
                if is_skip {
                    bound_skipped[oi] = bound_skipped[oi].saturating_add(1);
                }
            }
        }
    }
    dir.objects
        .iter()
        .enumerate()
        .map(|(idx, obj)| {
            skip_prefixes.iter().any(|p| obj.id().starts_with(p))
                || (bound_total[idx] > 0 && bound_total[idx] == bound_skipped[idx])
        })
        .collect()
}

/// Summary of tensor memory placement across GPU device VRAM and host RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPlacementPlan {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub skipped_vision_bytes: u64,
    pub host_embedding: bool,
    pub embed_object_id: Option<String>,
    pub host_mapped_ids: Vec<String>,
}

/// Plans which tensor objects stay on GPU vs host RAM (and skipped auxiliary/vision objects).
pub fn plan_text_weight_placement(
    dir: &Directory,
    device_free: u64,
    load_vision: bool,
    force_embedding_host: bool,
) -> WeightPlacementPlan {
    plan_weight_placement(dir, device_free, load_vision, false, force_embedding_host)
}

/// Plans which tensor objects stay on GPU vs host RAM while respecting optional vision and drafter loading.
pub fn plan_weight_placement(
    dir: &Directory,
    device_free: u64,
    load_vision: bool,
    load_drafter: bool,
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
    let output_head_idx = dir
        .bindings
        .get("text/output_head")
        .or_else(|| dir.bindings.get("text/lm_head"))
        .and_then(|b| (b.parts.len() == 1).then_some(b.parts[0].object.0));

    let skip_mask = object_skip_mask(dir, &load_skip_prefixes(load_vision, load_drafter));
    let vision_mask = if load_vision {
        vec![false; dir.objects.len()]
    } else {
        object_skip_mask(dir, &["vision/"])
    };

    let mut embed_bytes = 0u64;
    let mut skipped_vision_bytes = 0u64;
    let mut other_device_bytes = 0u64;
    let mut spill_candidates: Vec<(bool, u64, usize, String)> = Vec::new();

    for (idx, obj) in dir.objects.iter().enumerate() {
        let Some(t) = obj.as_tensor() else {
            continue;
        };
        if skip_mask[idx] {
            if !load_vision && vision_mask[idx] {
                skipped_vision_bytes = skipped_vision_bytes.saturating_add(t.bytes);
            }
            continue;
        }
        if embed_obj_idx == Some(idx) {
            embed_bytes = embed_bytes.saturating_add(t.bytes);
            continue;
        }
        other_device_bytes = other_device_bytes.saturating_add(t.bytes);
        if t.shape.len() == 2 {
            let is_head = output_head_idx == Some(idx);
            spill_candidates.push((is_head, t.bytes, idx, t.id.clone()));
        }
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
    };

    let (mut device_bytes, mut host_bytes) = if host_embedding {
        (other_device_bytes, embed_bytes)
    } else {
        (other_device_bytes.saturating_add(embed_bytes), 0)
    };

    let mut host_mapped_ids = Vec::new();
    let vram_target = device_free.saturating_sub(models.vram_embed_headroom_bytes);
    if device_free > models.vram_embed_headroom_bytes && device_bytes > vram_target {
        spill_candidates.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        for (_, bytes, _, id) in spill_candidates {
            if device_bytes <= vram_target {
                break;
            }
            device_bytes = device_bytes.saturating_sub(bytes);
            host_bytes = host_bytes.saturating_add(bytes);
            host_mapped_ids.push(id);
        }
    }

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
        host_mapped_ids,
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
    dtype: infer_artifact::safetensors::SafetensorsDType,
    raw: &[u8],
) -> ModelResult<Vec<u8>> {
    use infer_artifact::safetensors::SafetensorsDType;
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
