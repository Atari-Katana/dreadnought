//! Host dispatch wrappers for sparse MoE routing, weighted combine,
//! token constraint masking, deterministic argmax, and GPU logit sampling.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::{OpsTuning, with_active_tuning};

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const MOE_SRC: &str = include_str!("../kernels/moe.cu");
const SAMPLING_SRC: &str = concat!(
    include_str!("../kernels/sampling_helpers.cuh"),
    "\n",
    include_str!("../kernels/sampling.cu")
);
const MOE_MOD: &str = "moe.cu";
const SAMPLING_MOD: &str = "sampling.cu";

fn sampling_defines(ops: &OpsTuning) -> [String; 2] {
    [
        format!("-DSAMPLE_TOPK_ITERS={}", ops.sample_topk_iters),
        format!("-DSAMPLE_TOPP_ITERS={}", ops.sample_topp_iters),
    ]
}

/// Routes `[tokens, num_experts]` FP32 gating logits to top-k expert IDs (`i32`) and weights (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn moe_router_topk_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    bias_f32: Option<CUdeviceptr>,
    expert_ids_i32: CUdeviceptr,
    expert_weights_f32: CUdeviceptr,
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    use_sigmoid: bool,
    renorm: bool,
) -> OpsResult<()> {
    if tokens == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts || num_experts > 1024 {
        return Err(OpsError::InvalidShape(format!(
            "moe_router_topk_f32 invalid args: tokens={tokens}, num_experts={num_experts}, top_k={top_k}"
        )));
    }
    let mut t_u32 = tokens as u32;
    let mut ne_u32 = num_experts as u32;
    let mut tk_u32 = top_k as u32;
    let mut sig_i32 = i32::from(use_sigmoid);
    let mut ren_i32 = i32::from(renorm);

    let module = cache.get_or_compile(ctx, MOE_MOD, MOE_SRC)?;
    let func = module.function("moe_router_topk_f32_kernel")?;
    let (mut pl, mut pb, mut pi, mut pw) = (
        logits_f32,
        bias_f32.unwrap_or(0),
        expert_ids_i32,
        expert_weights_f32,
    );
    let mut params: [*mut c_void; 9] = [
        (&mut pl as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut pi as *mut CUdeviceptr).cast(),
        (&mut pw as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut ne_u32 as *mut u32).cast(),
        (&mut tk_u32 as *mut u32).cast(),
        (&mut sig_i32 as *mut i32).cast(),
        (&mut ren_i32 as *mut i32).cast(),
    ];
    // SAFETY: Caller supplies valid `[tokens, num_experts]`, `[tokens, top_k]` buffers.
    let block = with_active_tuning(|t| t.ops.moe_block_threads);
    unsafe { func.launch([t_u32, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Weighted combine over `[tokens, top_k, hidden_dim]` expert BF16 outputs into `[tokens, hidden_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_weighted_combine_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    expert_outputs_bf16: CUdeviceptr,
    expert_weights_f32: CUdeviceptr,
    out_bf16: CUdeviceptr,
    tokens: usize,
    top_k: usize,
    hidden_dim: usize,
) -> OpsResult<()> {
    if tokens == 0 || top_k == 0 || hidden_dim == 0 {
        return Err(OpsError::InvalidShape(
            "moe_weighted_combine_bf16: zero dimension".into(),
        ));
    }
    let mut t_u32 = tokens as u32;
    let mut tk_u32 = top_k as u32;
    let mut hd_u32 = hidden_dim as u32;
    let total = tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| OpsError::InvalidShape("moe_weighted_combine overflow".into()))?;

    let module = cache.get_or_compile(ctx, MOE_MOD, MOE_SRC)?;
    let func = module.function("moe_weighted_combine_bf16_kernel")?;
    let (mut peo, mut pew, mut po) = (expert_outputs_bf16, expert_weights_f32, out_bf16);
    let mut params: [*mut c_void; 6] = [
        (&mut peo as *mut CUdeviceptr).cast(),
        (&mut pew as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut tk_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies valid device buffers.
    let block = with_active_tuning(|t| t.ops.moe_block_threads);
    unsafe {
        func.launch(
            [grid_1d(total, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Applies bitmask token constraints in-place (`-INFINITY` for zero bits in `bitmask_u32`).
pub fn apply_token_mask_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    bitmask_u32: CUdeviceptr,
    vocab_size: usize,
) -> OpsResult<()> {
    if vocab_size == 0 {
        return Err(OpsError::InvalidShape(
            "apply_token_mask_f32: zero vocab".into(),
        ));
    }
    let mut vs_u32 = u32::try_from(vocab_size)
        .map_err(|_| OpsError::InvalidShape("vocab_size overflows u32".into()))?;
    let block = with_active_tuning(|t| t.ops.moe_block_threads);
    let module = cache.get_or_compile_with(ctx, SAMPLING_MOD, SAMPLING_SRC, 1, false, || {
        with_active_tuning(|t| sampling_defines(&t.ops).to_vec())
    })?;
    let func = module.function("apply_token_mask_f32_kernel")?;
    let (mut pl, mut pm) = (logits_f32, bitmask_u32);
    let mut params: [*mut c_void; 3] = [
        (&mut pl as *mut CUdeviceptr).cast(),
        (&mut pm as *mut CUdeviceptr).cast(),
        (&mut vs_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies `[vocab_size]` logits and `ceil(vocab_size / 32)` bitmask words.
    unsafe {
        func.launch(
            [grid_1d(vocab_size, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Computes deterministic greedy argmax (smallest index breaks ties) into `out_token_i32`.
pub fn argmax_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    out_token_i32: CUdeviceptr,
    vocab_size: usize,
) -> OpsResult<()> {
    argmax_with_logprob_f32(cache, ctx, stream, logits_f32, out_token_i32, 0, vocab_size)
}

/// Computes deterministic greedy argmax into `out_token_i32` and optional `logprob` into `out_logprob_f32`.
pub fn argmax_with_logprob_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    out_token_i32: CUdeviceptr,
    out_logprob_f32: CUdeviceptr,
    vocab_size: usize,
) -> OpsResult<()> {
    if vocab_size == 0 {
        return Err(OpsError::InvalidShape("argmax_f32: zero vocab".into()));
    }
    let mut vs_u32 = u32::try_from(vocab_size)
        .map_err(|_| OpsError::InvalidShape("vocab_size overflows u32".into()))?;
    let block = with_active_tuning(|t| t.ops.argmax_block_threads);
    let module = cache.get_or_compile_with(ctx, SAMPLING_MOD, SAMPLING_SRC, 1, false, || {
        with_active_tuning(|t| sampling_defines(&t.ops).to_vec())
    })?;
    let func = module.function("argmax_f32_kernel")?;
    let (mut pl, mut po, mut plp) = (logits_f32, out_token_i32, out_logprob_f32);
    let mut params: [*mut c_void; 4] = [
        (&mut pl as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut plp as *mut CUdeviceptr).cast(),
        (&mut vs_u32 as *mut u32).cast(),
    ];
    // SAFETY: Single-block deterministic reduction over `[vocab_size]` FP32 logits.
    unsafe { func.launch([1, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Samples one token on GPU from `[vocab_size]` FP32 logits with temperature, top-k, top-p, min-p, and seed.
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    out_token_i32: CUdeviceptr,
    vocab_size: usize,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    seed: u64,
) -> OpsResult<()> {
    sample_logits_with_logprob_f32(
        cache,
        ctx,
        stream,
        logits_f32,
        out_token_i32,
        0,
        vocab_size,
        temperature,
        top_k,
        top_p,
        min_p,
        seed,
    )
}

/// Samples one token on GPU into `out_token_i32` and optional logprob into `out_logprob_f32`.
#[allow(clippy::too_many_arguments)]
pub fn sample_logits_with_logprob_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    logits_f32: CUdeviceptr,
    out_token_i32: CUdeviceptr,
    out_logprob_f32: CUdeviceptr,
    vocab_size: usize,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    seed: u64,
) -> OpsResult<()> {
    if vocab_size == 0 {
        return Err(OpsError::InvalidShape(
            "sample_logits_f32: zero vocab".into(),
        ));
    }
    let mut vs_u32 = u32::try_from(vocab_size)
        .map_err(|_| OpsError::InvalidShape("vocab_size overflows u32".into()))?;
    let mut temp = temperature;
    let mut tk = top_k;
    let mut tp = top_p.clamp(0.0, 1.0);
    let mut mp = min_p.clamp(0.0, 1.0);
    let mut sd = seed;

    let block = with_active_tuning(|t| t.ops.sample_block_threads);
    let module = cache.get_or_compile_with(ctx, SAMPLING_MOD, SAMPLING_SRC, 1, false, || {
        with_active_tuning(|t| sampling_defines(&t.ops).to_vec())
    })?;
    let func = module.function("sample_logits_f32_kernel")?;
    let (mut pl, mut po, mut plp) = (logits_f32, out_token_i32, out_logprob_f32);
    let mut params: [*mut c_void; 9] = [
        (&mut pl as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut plp as *mut CUdeviceptr).cast(),
        (&mut vs_u32 as *mut u32).cast(),
        (&mut temp as *mut f32).cast(),
        (&mut tk as *mut u32).cast(),
        (&mut tp as *mut f32).cast(),
        (&mut mp as *mut f32).cast(),
        (&mut sd as *mut u64).cast(),
    ];
    // SAFETY: Single-block GPU categorical sampler over `[vocab_size]` FP32 logits.
    unsafe { func.launch([1, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
