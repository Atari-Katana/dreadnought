//! Sparse MoE GPU dispatch helpers across model families (`mlp_dispatch` owns SwiGLU FFN).

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::elementwise::residual_add_bf16;
use infernix_ops::linear::LinearOutDType;
use infernix_ops::moe_sampling::{moe_router_topk_f32, moe_weighted_combine_bf16};
use infernix_ops::stream_mix::sigmoid_scalar_scale_add_bf16;

use crate::error::{ModelError, ModelResult};
pub use crate::mlp_dispatch::{run_swiglu_mlp, run_swiglu_mlp_fused};
use crate::weights_loader::DeviceWeight;

/// Single expert `(gate, up, down)` weight triplet.
#[derive(Clone)]
pub struct ExpertWeights {
    pub gate: DeviceWeight,
    pub up: DeviceWeight,
    pub down: DeviceWeight,
}

/// Optional shared expert attached to a sparse MoE layer.
#[derive(Clone)]
pub struct SharedMoeBranch {
    pub mlp: ExpertWeights,
    pub score_gate: Option<DeviceWeight>,
}

/// Configuration knobs controlling router top-k selection and softcapping for MoE layers.
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchOptions {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub use_sigmoid: bool,
    pub renorm: bool,
    pub route_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
}

/// Executes sparse MoE on GPU: router -> top-k -> selected expert MLPs -> weighted combine (+ optional shared).
#[allow(clippy::too_many_arguments)]
pub fn run_sparse_moe(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    router: &DeviceWeight,
    router_bias_f32: Option<CUdeviceptr>,
    experts: &[ExpertWeights],
    shared: Option<&SharedMoeBranch>,
    opts: MoeDispatchOptions,
    tokens: usize,
    out_bf16: CUdeviceptr,
) -> ModelResult<()> {
    let logits_f32 = DeviceBuffer::alloc(ctx, tokens * opts.num_experts * 4)?;
    router.project(
        cache,
        ctx,
        stream,
        x_bf16,
        tokens,
        logits_f32.as_device_ptr(),
        LinearOutDType::F32,
    )?;

    let ids_buf = DeviceBuffer::alloc(ctx, tokens * opts.top_k * 4)?;
    let weights_buf = DeviceBuffer::alloc(ctx, tokens * opts.top_k * 4)?;
    moe_router_topk_f32(
        cache,
        ctx,
        stream,
        logits_f32.as_device_ptr(),
        router_bias_f32,
        ids_buf.as_device_ptr(),
        weights_buf.as_device_ptr(),
        tokens,
        opts.num_experts,
        opts.top_k,
        opts.use_sigmoid,
        opts.renorm,
    )?;
    stream.synchronize()?;

    let mut raw_ids = vec![0u8; tokens * opts.top_k * 4];
    ids_buf.copy_to_host(&mut raw_ids)?;

    let mut _scaled_buf = None;
    let weights_ptr = if (opts.route_scale - 1.0).abs() > 1e-7 {
        let mut raw_w = vec![0u8; tokens * opts.top_k * 4];
        weights_buf.copy_to_host(&mut raw_w)?;
        let mut scaled = Vec::with_capacity(tokens * opts.top_k * 4);
        for ch in raw_w.chunks_exact(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * opts.route_scale;
            scaled.extend_from_slice(&v.to_le_bytes());
        }
        let mut wb = DeviceBuffer::alloc(ctx, scaled.len())?;
        wb.copy_from_host(&scaled)?;
        _scaled_buf = Some(wb);
        _scaled_buf
            .as_ref()
            .expect("scaled weights")
            .as_device_ptr()
    } else {
        weights_buf.as_device_ptr()
    };

    run_routed_gather(
        cache,
        ctx,
        stream,
        x_bf16,
        &raw_ids,
        weights_ptr,
        experts,
        shared,
        opts,
        tokens,
        out_bf16,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_routed_gather(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x_bf16: CUdeviceptr,
    raw_ids: &[u8],
    weights_ptr: CUdeviceptr,
    experts: &[ExpertWeights],
    shared: Option<&SharedMoeBranch>,
    opts: MoeDispatchOptions,
    tokens: usize,
    out_bf16: CUdeviceptr,
) -> ModelResult<()> {
    let slot_elems = tokens * opts.top_k * opts.hidden_size;
    let expert_outs = DeviceBuffer::alloc(ctx, slot_elems * 2)?;
    let row_bytes = opts.hidden_size * 2;
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); experts.len()];

    for (slot_idx, ch) in raw_ids.chunks_exact(4).enumerate() {
        let eid = usize::try_from(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .map_err(|_| ModelError::InvalidInput("negative routed expert index".into()))?;
        if eid >= experts.len() {
            return Err(ModelError::InvalidInput(format!(
                "routed expert {eid} out of range"
            )));
        }
        by_expert[eid].push((slot_idx / opts.top_k, slot_idx));
    }

    let drv = infernix_core::cuda::CudaDriver::global()?;
    let batch_bytes = if tokens > 1 { tokens * row_bytes } else { 0 };
    let batch_in = DeviceBuffer::alloc(ctx, batch_bytes)?;
    let batch_out = DeviceBuffer::alloc(ctx, batch_bytes)?;
    for (eid, pairs) in by_expert.iter().enumerate() {
        if pairs.is_empty() {
            continue;
        }
        if pairs.len() == 1 {
            let (t, slot_idx) = pairs[0];
            run_swiglu_mlp(
                cache,
                ctx,
                stream,
                x_bf16 + (t * row_bytes) as u64,
                &experts[eid],
                1,
                opts.intermediate_size,
                opts.gate_softcap,
                opts.up_softcap,
                expert_outs.as_device_ptr() + (slot_idx * row_bytes) as u64,
            )?;
            continue;
        }
        for (bi, &(t, _)) in pairs.iter().enumerate() {
            let rc = unsafe {
                (drv.cu_memcpy_d_to_d_async)(
                    batch_in.as_device_ptr() + (bi * row_bytes) as u64,
                    x_bf16 + (t * row_bytes) as u64,
                    row_bytes,
                    stream.raw(),
                )
            };
            drv.check(rc, "cuMemcpyDtoDAsync_v2")?;
        }
        run_swiglu_mlp(
            cache,
            ctx,
            stream,
            batch_in.as_device_ptr(),
            &experts[eid],
            pairs.len(),
            opts.intermediate_size,
            opts.gate_softcap,
            opts.up_softcap,
            batch_out.as_device_ptr(),
        )?;
        for (bi, &(_, slot_idx)) in pairs.iter().enumerate() {
            let rc = unsafe {
                (drv.cu_memcpy_d_to_d_async)(
                    expert_outs.as_device_ptr() + (slot_idx * row_bytes) as u64,
                    batch_out.as_device_ptr() + (bi * row_bytes) as u64,
                    row_bytes,
                    stream.raw(),
                )
            };
            drv.check(rc, "cuMemcpyDtoDAsync_v2")?;
        }
    }

    moe_weighted_combine_bf16(
        cache,
        ctx,
        stream,
        expert_outs.as_device_ptr(),
        weights_ptr,
        out_bf16,
        tokens,
        opts.top_k,
        opts.hidden_size,
    )?;

    if let Some(sh) = shared {
        let sh_out = DeviceBuffer::alloc(ctx, tokens * opts.hidden_size * 2)?;
        run_swiglu_mlp(
            cache,
            ctx,
            stream,
            x_bf16,
            &sh.mlp,
            tokens,
            sh.mlp.gate.dims_2d()?.0,
            0.0,
            0.0,
            sh_out.as_device_ptr(),
        )?;
        if let Some(sg) = &sh.score_gate {
            let sg_buf = DeviceBuffer::alloc(ctx, tokens * 2)?;
            sg.project(
                cache,
                ctx,
                stream,
                x_bf16,
                tokens,
                sg_buf.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            sigmoid_scalar_scale_add_bf16(
                cache,
                ctx,
                stream,
                sh_out.as_device_ptr(),
                sg_buf.as_device_ptr(),
                out_bf16,
                tokens,
                opts.hidden_size,
            )?;
        } else {
            residual_add_bf16(
                cache,
                ctx,
                stream,
                out_bf16,
                sh_out.as_device_ptr(),
                out_bf16,
                tokens * opts.hidden_size,
            )?;
        }
    }
    stream.synchronize()?;
    Ok(())
}
