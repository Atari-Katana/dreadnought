//! Lazily-grown reusable GPU scratch buffers for zero-alloc decode steps.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};

use crate::error::ModelResult;

/// Reusable per-sequence device scratch buffers grown lazily when a larger batch arrives.
pub struct ForwardScratch {
    pub tok_i32: DeviceBuffer,
    pub pos1_i32: DeviceBuffer,
    pub pos3_i32: DeviceBuffer,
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
}

impl ForwardScratch {
    /// Creates an empty scratch set (zero-byte buffers; no CUDA allocations yet).
    pub fn new(ctx: &CudaContext) -> ModelResult<Self> {
        Ok(Self {
            tok_i32: DeviceBuffer::alloc(ctx, 0)?,
            pos1_i32: DeviceBuffer::alloc(ctx, 0)?,
            pos3_i32: DeviceBuffer::alloc(ctx, 0)?,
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
        Self::ensure_bytes_on_stream(&mut self.hidden_bf16, ctx, stream, h_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.normed_bf16, ctx, stream, h_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.mix_out_bf16, ctx, stream, h_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.ffn_out_bf16, ctx, stream, h_bytes)?;
        Self::ensure_bytes_on_stream(
            &mut self.logits_f32,
            ctx,
            stream,
            logits_rows * vocab_size * 4,
        )?;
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
        Self::ensure_bytes_on_stream(&mut self.q_bf16, ctx, stream, q_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.k_bf16, ctx, stream, k_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.gate_bf16, ctx, stream, q_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.v_bf16, ctx, stream, k_bytes)?;
        Self::ensure_bytes_on_stream(&mut self.attn_bf16, ctx, stream, q_bytes)?;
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
            Self::ensure_bytes_on_stream(&mut self.mlp_gate_bf16, ctx, stream, bytes)?;
            Self::ensure_bytes_on_stream(&mut self.mlp_up_bf16, ctx, stream, bytes)?;
        }
        Self::ensure_bytes_on_stream(&mut self.mlp_act_bf16, ctx, stream, bytes)?;
        Ok(())
    }
}
