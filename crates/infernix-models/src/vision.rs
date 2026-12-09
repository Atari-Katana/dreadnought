//! Shared Vision Transformer (ViT) tower for Qwen3.5 / Qwen4 / Inkling 2 multimodal inputs.

use half::bf16;
use infernix_artifact::schema::Directory;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_media::decode::Image;
use infernix_media::resize::resize_bicubic;
use infernix_media::vision_preprocess::normalize_rgb_chw;
use infernix_ops::KernelCache;
use infernix_ops::attention_kv::bidirectional_softmax_attention_bf16;
use infernix_ops::elementwise::{add_bias_bf16, gelu_bf16, residual_add_bf16};
use infernix_ops::norm_rope::layer_norm_bf16;

use crate::error::{ModelError, ModelResult};
use crate::gpu_exec::GpuExec;
use crate::qwen3_5_config::VisionConfig;
use crate::vision_weights::{VisionTowerWeights, bind_qwen3_5_vision_weights};
use crate::weights_loader::ArtifactWeightStore;

/// Loaded ViT vision encoder executing patch projection, GPU attention blocks, and spatial merger.
pub struct VisionTower {
    pub config: VisionConfig,
    pub weights: VisionTowerWeights,
    pub text_hidden_size: u32,
}

impl VisionTower {
    pub fn bind_qwen3_5(
        store: &ArtifactWeightStore,
        dir: &Directory,
        cfg: &VisionConfig,
        text_hidden_size: u32,
    ) -> ModelResult<Self> {
        let weights = bind_qwen3_5_vision_weights(store, dir, cfg, text_hidden_size)?;
        Ok(Self {
            config: cfg.clone(),
            weights,
            text_hidden_size,
        })
    }

    /// Encodes a still [`Image`] into `[merged_tokens, text_hidden_size]` BF16 GPU embeddings.
    pub fn encode_image(
        &self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        image: &Image,
    ) -> ModelResult<(DeviceBuffer, usize)> {
        let ex = GpuExec { cache, ctx, stream };
        let (ps, sm) = (self.config.patch_size, self.config.spatial_merge_size);
        let cell = ps * sm;
        if image.width < cell || image.height < cell {
            return Err(ModelError::InvalidInput(
                "image smaller than one vision cell".into(),
            ));
        }
        let (target_w, target_h) = ((image.width / cell) * cell, (image.height / cell) * cell);
        let resized = resize_bicubic(image, target_w, target_h)?;
        let chw = normalize_rgb_chw(&resized, [0.5; 3], [0.5; 3]);

        let (gw, gh) = ((target_w / ps) as usize, (target_h / ps) as usize);
        let n_patches = gw * gh;
        let h = self.config.hidden_size as usize;
        let ir = self.config.intermediate_size as usize;
        let patch_dim = (self.config.temporal_patch_size * ps * ps * 3) as usize;
        let patches_bf16 = pack_patches(
            &chw,
            &self.config,
            target_w as usize,
            target_h as usize,
            gw,
            gh,
            patch_dim,
        );
        let mut p_dev = ex.alloc_bf16(n_patches * patch_dim)?;
        p_dev.copy_from_host(&patches_bf16)?;

        let x = ex.alloc_bf16(n_patches * h)?;
        ex.project(&self.weights.patch_proj, &p_dev, n_patches, &x)?;
        add_bias_bf16(
            cache,
            ctx,
            stream,
            x.as_device_ptr(),
            self.weights.patch_bias.direct_ptr()?,
            x.as_device_ptr(),
            n_patches,
            h,
        )?;
        let pos = resize_pos_table(
            &self.weights.pos_embed,
            self.config.position_grid_side as usize,
            gh,
            gw,
            h,
        );
        let mut pos_dev = ex.alloc_bf16(n_patches * h)?;
        pos_dev.copy_from_host(&pos)?;
        residual_add_bf16(
            cache,
            ctx,
            stream,
            x.as_device_ptr(),
            pos_dev.as_device_ptr(),
            x.as_device_ptr(),
            n_patches * h,
        )?;

        let (normed, qkv, q, k, v, attn_out, mlp_mid, mlp_out) = (
            ex.alloc_bf16(n_patches * h)?,
            ex.alloc_bf16(n_patches * 3 * h)?,
            ex.alloc_bf16(n_patches * h)?,
            ex.alloc_bf16(n_patches * h)?,
            ex.alloc_bf16(n_patches * h)?,
            ex.alloc_bf16(n_patches * h)?,
            ex.alloc_bf16(n_patches * ir)?,
            ex.alloc_bf16(n_patches * h)?,
        );
        let nh = self.config.num_heads as usize;
        let hd = h / nh;

        for blk in &self.weights.blocks {
            layer_norm_bf16(
                cache,
                ctx,
                stream,
                x.as_device_ptr(),
                blk.norm1_w.direct_ptr()?,
                Some(blk.norm1_b.direct_ptr()?),
                normed.as_device_ptr(),
                n_patches,
                h,
                1e-6,
            )?;
            ex.project(&blk.qkv, &normed, n_patches, &qkv)?;
            add_bias_bf16(
                cache,
                ctx,
                stream,
                qkv.as_device_ptr(),
                blk.qkv_bias.direct_ptr()?,
                qkv.as_device_ptr(),
                n_patches,
                3 * h,
            )?;
            ex.slice_2d(&qkv, &q, n_patches, 3 * h, h, 0)?;
            ex.slice_2d(&qkv, &k, n_patches, 3 * h, h, h)?;
            ex.slice_2d(&qkv, &v, n_patches, 3 * h, h, 2 * h)?;
            bidirectional_softmax_attention_bf16(
                cache,
                ctx,
                stream,
                q.as_device_ptr(),
                k.as_device_ptr(),
                v.as_device_ptr(),
                attn_out.as_device_ptr(),
                n_patches,
                nh,
                hd,
                1.0 / (hd as f32).sqrt(),
            )?;
            ex.project(&blk.proj, &attn_out, n_patches, &normed)?;
            add_bias_bf16(
                cache,
                ctx,
                stream,
                normed.as_device_ptr(),
                blk.proj_bias.direct_ptr()?,
                normed.as_device_ptr(),
                n_patches,
                h,
            )?;
            ex.residual_add(&x, &normed, &x, n_patches * h)?;

            layer_norm_bf16(
                cache,
                ctx,
                stream,
                x.as_device_ptr(),
                blk.norm2_w.direct_ptr()?,
                Some(blk.norm2_b.direct_ptr()?),
                normed.as_device_ptr(),
                n_patches,
                h,
                1e-6,
            )?;
            ex.project(&blk.fc1, &normed, n_patches, &mlp_mid)?;
            add_bias_bf16(
                cache,
                ctx,
                stream,
                mlp_mid.as_device_ptr(),
                blk.fc1_bias.direct_ptr()?,
                mlp_mid.as_device_ptr(),
                n_patches,
                ir,
            )?;
            gelu_bf16(
                cache,
                ctx,
                stream,
                mlp_mid.as_device_ptr(),
                mlp_mid.as_device_ptr(),
                n_patches * ir,
            )?;
            ex.project(&blk.fc2, &mlp_mid, n_patches, &mlp_out)?;
            add_bias_bf16(
                cache,
                ctx,
                stream,
                mlp_out.as_device_ptr(),
                blk.fc2_bias.direct_ptr()?,
                mlp_out.as_device_ptr(),
                n_patches,
                h,
            )?;
            ex.residual_add(&x, &mlp_out, &x, n_patches * h)?;
        }

        layer_norm_bf16(
            cache,
            ctx,
            stream,
            x.as_device_ptr(),
            self.weights.merger_norm_w.direct_ptr()?,
            Some(self.weights.merger_norm_b.direct_ptr()?),
            normed.as_device_ptr(),
            n_patches,
            h,
            1e-6,
        )?;
        let merged_tokens = n_patches / ((sm * sm) as usize);
        let mw = (sm * sm) as usize * h;
        let merged_in = ex.alloc_bf16(merged_tokens * mw)?;
        reorder_spatial_merge(ex, &normed, &merged_in, gh, gw, sm as usize, h)?;

        let m_hid = ex.alloc_bf16(merged_tokens * mw)?;
        ex.project(&self.weights.merger_fc1, &merged_in, merged_tokens, &m_hid)?;
        add_bias_bf16(
            cache,
            ctx,
            stream,
            m_hid.as_device_ptr(),
            self.weights.merger_fc1_bias.direct_ptr()?,
            m_hid.as_device_ptr(),
            merged_tokens,
            mw,
        )?;
        gelu_bf16(
            cache,
            ctx,
            stream,
            m_hid.as_device_ptr(),
            m_hid.as_device_ptr(),
            merged_tokens * mw,
        )?;
        let out = ex.alloc_bf16(merged_tokens * self.text_hidden_size as usize)?;
        ex.project(&self.weights.merger_fc2, &m_hid, merged_tokens, &out)?;
        add_bias_bf16(
            cache,
            ctx,
            stream,
            out.as_device_ptr(),
            self.weights.merger_fc2_bias.direct_ptr()?,
            out.as_device_ptr(),
            merged_tokens,
            self.text_hidden_size as usize,
        )?;
        stream.synchronize()?;
        Ok((out, merged_tokens))
    }
}

fn pack_patches(
    chw: &[f32],
    cfg: &VisionConfig,
    w: usize,
    h_px: usize,
    gw: usize,
    gh: usize,
    patch_dim: usize,
) -> Vec<u8> {
    let (ps, tp, plane) = (
        cfg.patch_size as usize,
        cfg.temporal_patch_size as usize,
        w * h_px,
    );
    let mut out = Vec::with_capacity(gw * gh * patch_dim * 2);
    for py in 0..gh {
        for px in 0..gw {
            for c in 0..3 {
                for _t in 0..tp {
                    for dy in 0..ps {
                        for dx in 0..ps {
                            let val = chw[c * plane + (py * ps + dy) * w + (px * ps + dx)];
                            out.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    out
}

fn resize_pos_table(src: &[f32], side: usize, gh: usize, gw: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(gh * gw * h * 2);
    for y in 0..gh {
        let fy = if gh > 1 {
            (y as f64) * ((side - 1) as f64) / ((gh - 1) as f64)
        } else {
            0.0
        };
        let (y0, y1) = (
            (fy.floor() as usize).min(side - 1),
            ((fy.floor() as usize) + 1).min(side - 1),
        );
        let wy = fy - (y0 as f64);
        for x in 0..gw {
            let fx = if gw > 1 {
                (x as f64) * ((side - 1) as f64) / ((gw - 1) as f64)
            } else {
                0.0
            };
            let (x0, x1) = (
                (fx.floor() as usize).min(side - 1),
                ((fx.floor() as usize) + 1).min(side - 1),
            );
            let wx = fx - (x0 as f64);
            for d in 0..h {
                let v00 = f64::from(src[(y0 * side + x0) * h + d]);
                let v01 = f64::from(src[(y0 * side + x1) * h + d]);
                let v10 = f64::from(src[(y1 * side + x0) * h + d]);
                let v11 = f64::from(src[(y1 * side + x1) * h + d]);
                let v =
                    (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
                out.extend_from_slice(&bf16::from_f32(v as f32).to_bits().to_le_bytes());
            }
        }
    }
    out
}

fn reorder_spatial_merge(
    ex: GpuExec<'_>,
    src: &DeviceBuffer,
    dst: &DeviceBuffer,
    gh: usize,
    gw: usize,
    sm: usize,
    h: usize,
) -> ModelResult<()> {
    ex.stream.synchronize()?;
    let mut raw = vec![0u8; gh * gw * h * 2];
    src.copy_to_host(&mut raw)?;
    let (mh, mw) = (gh / sm, gw / sm);
    let mut reordered = vec![0u8; mh * mw * sm * sm * h * 2];
    let mut out_off = 0usize;
    for by in 0..mh {
        for bx in 0..mw {
            for sy in 0..sm {
                for sx in 0..sm {
                    let pid = (by * sm + sy) * gw + (bx * sm + sx);
                    reordered[out_off..out_off + h * 2]
                        .copy_from_slice(&raw[pid * h * 2..(pid + 1) * h * 2]);
                    out_off += h * 2;
                }
            }
        }
    }
    let mut tmp = DeviceBuffer::alloc(ex.ctx, reordered.len())?;
    tmp.copy_from_host(&reordered)?;
    ex.slice_2d(&tmp, dst, mh * mw, sm * sm * h, sm * sm * h, 0)?;
    ex.stream.synchronize()?;
    Ok(())
}
