//! Concise borrowed GPU launch helper bundling `(KernelCache, CudaContext, CudaStream)`.

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::adapters::{repeat_heads_scale_bf16, scatter_2d_bf16, slice_2d_bf16};
use infernix_ops::elementwise::{
    cast_bf16_to_f32, cast_f32_to_bf16, l2norm_bf16, residual_add_bf16, sigmoid_gate_mul_bf16,
};
use infernix_ops::linear::LinearOutDType;
use infernix_ops::moe_sampling::{argmax_with_logprob_f32, sample_logits_with_logprob_f32};
use infernix_ops::norm_rope::{RmsEpilogue, mrope_3d_bf16, rmsnorm_bf16, rope_1d_bf16};

use crate::error::ModelResult;
use crate::forward_scratch::ForwardScratch;
use crate::weights_loader::DeviceWeight;

/// Bundled GPU execution context keeping forward-pass dispatch concise and readable.
#[derive(Clone, Copy)]
pub struct GpuExec<'a> {
    pub cache: &'a KernelCache,
    pub ctx: &'a CudaContext,
    pub stream: &'a CudaStream,
}

impl<'a> GpuExec<'a> {
    pub fn alloc_bf16(&self, elems: usize) -> ModelResult<DeviceBuffer> {
        Ok(DeviceBuffer::alloc(self.ctx, elems * 2)?)
    }

    pub fn alloc_f32(&self, elems: usize) -> ModelResult<DeviceBuffer> {
        Ok(DeviceBuffer::alloc(self.ctx, elems * 4)?)
    }

    pub fn upload_i32(&self, vals: &[i32]) -> ModelResult<DeviceBuffer> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = DeviceBuffer::alloc(self.ctx, bytes.len())?;
        buf.copy_from_host(&bytes)?;
        Ok(buf)
    }

    pub fn project(
        &self,
        w: &DeviceWeight,
        x: &DeviceBuffer,
        t: usize,
        y: &DeviceBuffer,
    ) -> ModelResult<()> {
        w.project(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            t,
            y.as_device_ptr(),
            LinearOutDType::Bf16,
        )
    }

    pub fn project_f32(
        &self,
        w: &DeviceWeight,
        x: &DeviceBuffer,
        t: usize,
        y: &DeviceBuffer,
    ) -> ModelResult<()> {
        w.project(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            t,
            y.as_device_ptr(),
            LinearOutDType::F32,
        )
    }

    /// Runs GPU argmax or Gumbel-max categorical sampling on `sc.logits_f32` and transfers 8B async.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_device_logits(
        &self,
        sc: &mut ForwardScratch,
        vocab_size: usize,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> ModelResult<(i32, f32)> {
        sc.ensure_sample_out(self.ctx, self.stream)?;
        let logits_ptr = sc.logits_f32.as_device_ptr();
        let tok_ptr = sc.sample_out_dev.as_device_ptr();
        let lp_ptr = tok_ptr + 4;
        if temperature <= 0.0 || top_k == 1 {
            argmax_with_logprob_f32(
                self.cache,
                self.ctx,
                self.stream,
                logits_ptr,
                tok_ptr,
                lp_ptr,
                vocab_size,
            )?;
        } else {
            sample_logits_with_logprob_f32(
                self.cache,
                self.ctx,
                self.stream,
                logits_ptr,
                tok_ptr,
                lp_ptr,
                vocab_size,
                temperature,
                top_k,
                top_p,
                min_p,
                seed,
            )?;
        }
        // SAFETY: `sample_out_pinned` is >= 8B page-locked host memory; synchronized immediately below.
        unsafe {
            sc.sample_out_dev
                .copy_to_host_async(&mut sc.sample_out_pinned.as_mut_slice()[..8], self.stream)?;
        }
        self.stream.synchronize()?;
        let raw = &sc.sample_out_pinned.as_slice()[..8];
        let tok = i32::from_ne_bytes(raw[0..4].try_into().unwrap());
        let lp = f32::from_ne_bytes(raw[4..8].try_into().unwrap());
        Ok((tok, lp))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        x: &DeviceBuffer,
        w: CUdeviceptr,
        out: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        epilogue: RmsEpilogue,
    ) -> ModelResult<()> {
        Ok(rmsnorm_bf16(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            w,
            None,
            out.as_device_ptr(),
            rows,
            dim,
            eps,
            epilogue,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_z(
        &self,
        x: &DeviceBuffer,
        w: CUdeviceptr,
        z: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        epilogue: RmsEpilogue,
    ) -> ModelResult<()> {
        Ok(rmsnorm_bf16(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            w,
            Some(z.as_device_ptr()),
            out.as_device_ptr(),
            rows,
            dim,
            eps,
            epilogue,
        )?)
    }

    pub fn residual_add(
        &self,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        out: &DeviceBuffer,
        n: usize,
    ) -> ModelResult<()> {
        Ok(residual_add_bf16(
            self.cache,
            self.ctx,
            self.stream,
            a.as_device_ptr(),
            b.as_device_ptr(),
            out.as_device_ptr(),
            n,
        )?)
    }

    pub fn sigmoid_mul(
        &self,
        x: &DeviceBuffer,
        g: &DeviceBuffer,
        out: &DeviceBuffer,
        n: usize,
    ) -> ModelResult<()> {
        Ok(sigmoid_gate_mul_bf16(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            g.as_device_ptr(),
            out.as_device_ptr(),
            n,
        )?)
    }

    pub fn scatter_2d(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        rows: usize,
        sc: usize,
        dc: usize,
        off: usize,
    ) -> ModelResult<()> {
        Ok(scatter_2d_bf16(
            self.cache,
            self.ctx,
            self.stream,
            src.as_device_ptr(),
            dst.as_device_ptr(),
            rows,
            sc,
            dc,
            off,
        )?)
    }

    pub fn slice_2d(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        rows: usize,
        sc: usize,
        dc: usize,
        off: usize,
    ) -> ModelResult<()> {
        Ok(slice_2d_bf16(
            self.cache,
            self.ctx,
            self.stream,
            src.as_device_ptr(),
            dst.as_device_ptr(),
            rows,
            sc,
            dc,
            off,
        )?)
    }

    pub fn l2norm(&self, x: &DeviceBuffer, rows: usize, dim: usize, eps: f32) -> ModelResult<()> {
        Ok(l2norm_bf16(
            self.cache,
            self.ctx,
            self.stream,
            x.as_device_ptr(),
            x.as_device_ptr(),
            rows,
            dim,
            eps,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repeat_scale(
        &self,
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
        t: usize,
        sh: usize,
        dh: usize,
        hd: usize,
        sc: f32,
    ) -> ModelResult<()> {
        Ok(repeat_heads_scale_bf16(
            self.cache,
            self.ctx,
            self.stream,
            src.as_device_ptr(),
            dst.as_device_ptr(),
            t,
            sh,
            dh,
            hd,
            sc,
        )?)
    }

    pub fn to_f32(&self, src: &DeviceBuffer, dst: &DeviceBuffer, n: usize) -> ModelResult<()> {
        Ok(cast_bf16_to_f32(
            self.cache,
            self.ctx,
            self.stream,
            src.as_device_ptr(),
            dst.as_device_ptr(),
            n,
        )?)
    }

    pub fn to_bf16(&self, src: &DeviceBuffer, dst: &DeviceBuffer, n: usize) -> ModelResult<()> {
        Ok(cast_f32_to_bf16(
            self.cache,
            self.ctx,
            self.stream,
            src.as_device_ptr(),
            dst.as_device_ptr(),
            n,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope(
        &self,
        pos1: &DeviceBuffer,
        pos3: Option<&DeviceBuffer>,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        t: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        rd: usize,
        theta: f32,
        sections: [u32; 3],
    ) -> ModelResult<()> {
        if let Some(p3) = pos3 {
            mrope_3d_bf16(
                self.cache,
                self.ctx,
                self.stream,
                p3.as_device_ptr(),
                q.as_device_ptr(),
                Some(k.as_device_ptr()),
                t,
                nh,
                nkv,
                hd,
                rd,
                theta,
                true,
                sections,
            )?;
        } else {
            rope_1d_bf16(
                self.cache,
                self.ctx,
                self.stream,
                pos1.as_device_ptr(),
                q.as_device_ptr(),
                Some(k.as_device_ptr()),
                t,
                nh,
                nkv,
                hd,
                rd,
                theta,
            )?;
        }
        Ok(())
    }

    pub fn download_f32(&self, buf: &DeviceBuffer, n: usize) -> ModelResult<Vec<f32>> {
        self.stream.synchronize()?;
        let mut raw = vec![0u8; n * 4];
        buf.copy_to_host(&mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
