//! Lazily-grown reusable GPU and pinned-host scratch buffers for zero-alloc decode steps.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer, PinnedHostBuffer};

use crate::error::ModelResult;

/// Reusable per-sequence device and pinned-host scratch buffers grown lazily.
pub struct ForwardScratch {
    pub alloc_epoch: u64,
    pub tok_i32: DeviceBuffer,
    pub pos1_i32: DeviceBuffer,
    pub pos3_i32: DeviceBuffer,
    pub pinned_tok: PinnedHostBuffer,
    pub pinned_pos1: PinnedHostBuffer,
    pub pinned_pos3: PinnedHostBuffer,
    pub pinned_embed: PinnedHostBuffer,
    pub hidden_bf16: DeviceBuffer,
    pub normed_bf16: DeviceBuffer,
    pub mix_out_bf16: DeviceBuffer,
    pub ffn_out_bf16: DeviceBuffer,
    pub q_bf16: DeviceBuffer,
    pub k_bf16: DeviceBuffer,
    pub gate_bf16: DeviceBuffer,
    pub v_bf16: DeviceBuffer,
    pub attn_bf16: DeviceBuffer,
    pub mlp_gate_bf16: DeviceBuffer,
    pub mlp_up_bf16: DeviceBuffer,
    pub mlp_act_bf16: DeviceBuffer,
    pub logits_f32: DeviceBuffer,
    pub sample_out_dev: DeviceBuffer,
    pub sample_out_pinned: PinnedHostBuffer,
    // Reusable Gated DeltaNet scratch buffers (shared sequentially across GDN layers).
    pub gdn_q_bf16: DeviceBuffer,
    pub gdn_k_bf16: DeviceBuffer,
    pub gdn_v_bf16: DeviceBuffer,
    pub gdn_z_bf16: DeviceBuffer,
    pub gdn_a_bf16: DeviceBuffer,
    pub gdn_b_bf16: DeviceBuffer,
    pub gdn_qkv_bf16: DeviceBuffer,
    pub gdn_conv_bf16: DeviceBuffer,
    pub gdn_q_exp_bf16: DeviceBuffer,
    pub gdn_k_exp_bf16: DeviceBuffer,
    pub gdn_q_f32: DeviceBuffer,
    pub gdn_k_f32: DeviceBuffer,
    pub gdn_v_f32: DeviceBuffer,
    pub gdn_g_f32: DeviceBuffer,
    pub gdn_beta_f32: DeviceBuffer,
    pub gdn_out_f32: DeviceBuffer,
    pub gdn_y_bf16: DeviceBuffer,
}

impl ForwardScratch {
    /// Creates an empty scratch set (zero-byte buffers; no CUDA allocations yet).
    pub fn new(ctx: &CudaContext) -> ModelResult<Self> {
        Ok(Self {
            alloc_epoch: 0,
            tok_i32: DeviceBuffer::alloc(ctx, 0)?,
            pos1_i32: DeviceBuffer::alloc(ctx, 0)?,
            pos3_i32: DeviceBuffer::alloc(ctx, 0)?,
            pinned_tok: PinnedHostBuffer::alloc(ctx, 0)?,
            pinned_pos1: PinnedHostBuffer::alloc(ctx, 0)?,
            pinned_pos3: PinnedHostBuffer::alloc(ctx, 0)?,
            pinned_embed: PinnedHostBuffer::alloc(ctx, 0)?,
            hidden_bf16: DeviceBuffer::alloc(ctx, 0)?,
            normed_bf16: DeviceBuffer::alloc(ctx, 0)?,
            mix_out_bf16: DeviceBuffer::alloc(ctx, 0)?,
            ffn_out_bf16: DeviceBuffer::alloc(ctx, 0)?,
            q_bf16: DeviceBuffer::alloc(ctx, 0)?,
            k_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gate_bf16: DeviceBuffer::alloc(ctx, 0)?,
            v_bf16: DeviceBuffer::alloc(ctx, 0)?,
            attn_bf16: DeviceBuffer::alloc(ctx, 0)?,
            mlp_gate_bf16: DeviceBuffer::alloc(ctx, 0)?,
            mlp_up_bf16: DeviceBuffer::alloc(ctx, 0)?,
            mlp_act_bf16: DeviceBuffer::alloc(ctx, 0)?,
            logits_f32: DeviceBuffer::alloc(ctx, 0)?,
            sample_out_dev: DeviceBuffer::alloc(ctx, 0)?,
            sample_out_pinned: PinnedHostBuffer::alloc(ctx, 0)?,
            gdn_q_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_k_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_v_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_z_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_a_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_b_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_qkv_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_conv_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_q_exp_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_k_exp_bf16: DeviceBuffer::alloc(ctx, 0)?,
            gdn_q_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_k_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_v_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_g_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_beta_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_out_f32: DeviceBuffer::alloc(ctx, 0)?,
            gdn_y_bf16: DeviceBuffer::alloc(ctx, 0)?,
        })
    }

    /// Reallocates `buf` on `stream` only when its current capacity is strictly smaller than `bytes`.
    pub fn ensure_bytes_on_stream(
        buf: &mut DeviceBuffer,
        ctx: &CudaContext,
        stream: &CudaStream,
        bytes: usize,
    ) -> ModelResult<()> {
        if buf.bytes() < bytes {
            if buf.bytes() > 0 {
                stream.synchronize()?;
            }
            *buf = DeviceBuffer::alloc(ctx, bytes)?;
        }
        Ok(())
    }

    fn grow_bytes(
        buf: &mut DeviceBuffer,
        epoch: &mut u64,
        ctx: &CudaContext,
        stream: &CudaStream,
        bytes: usize,
    ) -> ModelResult<()> {
        if buf.bytes() < bytes {
            Self::ensure_bytes_on_stream(buf, ctx, stream, bytes)?;
            *epoch = epoch.wrapping_add(1);
        }
        Ok(())
    }

    /// Reallocates pinned host staging only when capacity is strictly smaller than `bytes`.
    pub fn ensure_pinned_on_stream(
        pinned: &mut PinnedHostBuffer,
        ctx: &CudaContext,
        stream: &CudaContextStreamRef<'_>,
        bytes: usize,
    ) -> ModelResult<()> {
        if pinned.bytes() < bytes {
            if pinned.bytes() > 0 {
                stream.0.synchronize()?;
            }
            *pinned = PinnedHostBuffer::alloc(ctx, bytes)?;
        }
        Ok(())
    }

    /// Uploads `vals` into a lazily-grown `i32` device buffer (synced against `stream`).
    pub fn upload_i32(
        buf: &mut DeviceBuffer,
        ctx: &CudaContext,
        stream: &CudaStream,
        vals: &[i32],
    ) -> ModelResult<()> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let was_allocated = buf.bytes() >= bytes.len() && buf.bytes() > 0;
        Self::ensure_bytes_on_stream(buf, ctx, stream, bytes.len())?;
        if !bytes.is_empty() {
            if was_allocated {
                stream.synchronize()?;
            }
            buf.copy_from_host(&bytes)?;
        }
        Ok(())
    }

    /// Asynchronously uploads `vals` using a reusable `PinnedHostBuffer` without syncing `stream`.
    /// Caller must ensure `stream` finished using any prior contents of `pinned` (e.g. from the previous step).
    pub fn upload_i32_async(
        buf: &mut DeviceBuffer,
        pinned: &mut PinnedHostBuffer,
        ctx: &CudaContext,
        stream: &CudaStream,
        vals: &[i32],
    ) -> ModelResult<()> {
        let nbytes = std::mem::size_of_val(vals);
        Self::ensure_bytes_on_stream(buf, ctx, stream, nbytes)?;
        if nbytes > 0 {
            Self::ensure_pinned_on_stream(pinned, ctx, &CudaContextStreamRef(stream), nbytes)?;
            let dst = &mut pinned.as_mut_slice()[..nbytes];
            for (slot, &v) in dst.chunks_exact_mut(4).zip(vals.iter()) {
                slot.copy_from_slice(&v.to_le_bytes());
            }
            // SAFETY: `pinned` is page-locked and valid for the duration of the previous-step-synced stream order.
            unsafe { buf.copy_from_host_async(dst, stream)? };
        }
        Ok(())
    }

    /// Ensures core forward-pass buffers (`hidden`, `normed`, `mix_out`, `ffn_out`, `logits`) fit `t`.
    pub fn ensure_forward(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        t: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> ModelResult<()> {
        self.ensure_forward_with_logits(ctx, stream, t, t, hidden_size, vocab_size)
    }

    /// Ensures forward-pass buffers fit `t` tokens while sizing `logits_f32` for `logits_rows`.
    pub fn ensure_forward_with_logits(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        t: usize,
        logits_rows: usize,
        hidden_size: usize,
        vocab_size: usize,
    ) -> ModelResult<()> {
        let h_bytes = t * hidden_size * 2;
        Self::grow_bytes(
            &mut self.hidden_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            h_bytes,
        )?;
        Self::grow_bytes(
            &mut self.normed_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            h_bytes,
        )?;
        Self::grow_bytes(
            &mut self.mix_out_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            h_bytes,
        )?;
        Self::grow_bytes(
            &mut self.ffn_out_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            h_bytes,
        )?;
        if logits_rows > 0 {
            Self::grow_bytes(
                &mut self.logits_f32,
                &mut self.alloc_epoch,
                ctx,
                stream,
                logits_rows * vocab_size * 4,
            )?;
        }
        Ok(())
    }

    /// Ensures the 8-byte `(token_i32, logprob_f32)` device and pinned-host staging buffers exist.
    pub fn ensure_sample_out(&mut self, ctx: &CudaContext, stream: &CudaStream) -> ModelResult<()> {
        Self::grow_bytes(
            &mut self.sample_out_dev,
            &mut self.alloc_epoch,
            ctx,
            stream,
            8,
        )?;
        let cs = CudaContextStreamRef(stream);
        Self::ensure_pinned_on_stream(&mut self.sample_out_pinned, ctx, &cs, 8)?;
        Ok(())
    }

    /// Ensures attention scratch buffers (`q`, `k`, `gate`, `v`, `attn`) fit `(t, qw, kw)`.
    pub fn ensure_attn(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        t: usize,
        qw: usize,
        kw: usize,
    ) -> ModelResult<()> {
        let q_bytes = t * qw * 2;
        let k_bytes = t * kw * 2;
        Self::grow_bytes(
            &mut self.q_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            q_bytes,
        )?;
        Self::grow_bytes(
            &mut self.k_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            k_bytes,
        )?;
        Self::grow_bytes(
            &mut self.gate_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            q_bytes,
        )?;
        Self::grow_bytes(
            &mut self.v_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            k_bytes,
        )?;
        Self::grow_bytes(
            &mut self.attn_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            q_bytes,
        )?;
        Ok(())
    }

    /// Ensures GDN scratch buffers fit `(t, kw, vw, vh, kd)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_gdn(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        t: usize,
        kw: usize,
        vw: usize,
        vh: usize,
        kd: usize,
    ) -> ModelResult<()> {
        let cc = 2 * kw + vw;
        let e = &mut self.alloc_epoch;
        Self::grow_bytes(&mut self.gdn_q_bf16, e, ctx, stream, t * kw * 2)?;
        Self::grow_bytes(&mut self.gdn_k_bf16, e, ctx, stream, t * kw * 2)?;
        Self::grow_bytes(&mut self.gdn_v_bf16, e, ctx, stream, t * vw * 2)?;
        Self::grow_bytes(&mut self.gdn_z_bf16, e, ctx, stream, t * vw * 2)?;
        Self::grow_bytes(&mut self.gdn_a_bf16, e, ctx, stream, t * vh * 2)?;
        Self::grow_bytes(&mut self.gdn_b_bf16, e, ctx, stream, t * vh * 2)?;
        Self::grow_bytes(&mut self.gdn_qkv_bf16, e, ctx, stream, t * cc * 2)?;
        Self::grow_bytes(&mut self.gdn_conv_bf16, e, ctx, stream, t * cc * 2)?;
        Self::grow_bytes(&mut self.gdn_q_exp_bf16, e, ctx, stream, t * vh * kd * 2)?;
        Self::grow_bytes(&mut self.gdn_k_exp_bf16, e, ctx, stream, t * vh * kd * 2)?;
        Self::grow_bytes(&mut self.gdn_q_f32, e, ctx, stream, t * vh * kd * 4)?;
        Self::grow_bytes(&mut self.gdn_k_f32, e, ctx, stream, t * vh * kd * 4)?;
        Self::grow_bytes(&mut self.gdn_v_f32, e, ctx, stream, t * vw * 4)?;
        Self::grow_bytes(&mut self.gdn_g_f32, e, ctx, stream, t * vh * 4)?;
        Self::grow_bytes(&mut self.gdn_beta_f32, e, ctx, stream, t * vh * 4)?;
        Self::grow_bytes(&mut self.gdn_out_f32, e, ctx, stream, t * vw * 4)?;
        Self::grow_bytes(&mut self.gdn_y_bf16, e, ctx, stream, t * vw * 2)?;
        Ok(())
    }

    /// Ensures dense MLP scratch buffers (`mlp_gate`, `mlp_up`, `mlp_act`) fit `(t, intermediate)`.
    pub fn ensure_mlp(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        t: usize,
        intermediate: usize,
        need_gate_up: bool,
    ) -> ModelResult<()> {
        let bytes = t * intermediate * 2;
        if need_gate_up {
            Self::grow_bytes(
                &mut self.mlp_gate_bf16,
                &mut self.alloc_epoch,
                ctx,
                stream,
                bytes,
            )?;
            Self::grow_bytes(
                &mut self.mlp_up_bf16,
                &mut self.alloc_epoch,
                ctx,
                stream,
                bytes,
            )?;
        }
        Self::grow_bytes(
            &mut self.mlp_act_bf16,
            &mut self.alloc_epoch,
            ctx,
            stream,
            bytes,
        )?;
        Ok(())
    }
}

pub struct CudaContextStreamRef<'a>(pub &'a CudaStream);
