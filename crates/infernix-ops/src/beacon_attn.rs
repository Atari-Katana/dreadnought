//! Host dispatch wrappers for Activation Beacon Q-only 1D RoPE, stepwise-expansion GQA,
//! and race-free two-pass staged P=64 paged KV-cache compaction across arbitrary plane byte strides.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/beacon_attn.cu");
const MOD_NAME: &str = "beacon_attn.cu";

fn rope_block() -> u32 {
    with_active_tuning(|t| t.ops.norm_rope_block_threads)
}

fn attn_block() -> u32 {
    with_active_tuning(|t| t.ops.attention_block_threads)
}

/// Applies 1D RoPE exclusively to `q` (`[tokens, q_heads, head_dim]`), leaving beacon keys RoPE-free.
#[allow(clippy::too_many_arguments)]
pub fn rope_1d_q_only_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    positions_i32: CUdeviceptr,
    q: CUdeviceptr,
    tokens: usize,
    q_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
) -> OpsResult<()> {
    if tokens == 0 || q_heads == 0 || head_dim == 0 || rotary_dim < 2 {
        return Err(OpsError::InvalidShape(
            "rope_1d_q_only_bf16: invalid dimension".into(),
        ));
    }
    if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(OpsError::InvalidShape(format!(
            "rope_1d_q_only_bf16: rotary_dim {rotary_dim} must be even and <= head_dim {head_dim}"
        )));
    }
    let half = rotary_dim / 2;
    let total_pairs = tokens
        .checked_mul(half)
        .ok_or_else(|| OpsError::InvalidShape("rope_1d_q_only_bf16 overflow".into()))?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("rope_1d_q_only_bf16 tokens overflows u32".into()))?;
    let mut qh_u32 = q_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut rd_u32 = rotary_dim as u32;
    let mut th = theta;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("rope_1d_q_only_bf16_kernel")?;
    let (mut ppos, mut pq) = (positions_i32, q);
    let mut params: [*mut c_void; 7] = [
        (&mut ppos as *mut CUdeviceptr).cast(),
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut qh_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut rd_u32 as *mut u32).cast(),
        (&mut th as *mut f32).cast(),
    ];
    let b = rope_block();
    // SAFETY: Valid `[tokens]` i32 positions and `[tokens, q_heads, head_dim]` BF16 buffer on device.
    unsafe {
        func.launch(
            [grid_1d(total_pairs, b), 1, 1],
            [b, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Evaluates stepwise-expansion online-softmax GQA for `beacon_count` beacon queries.
#[allow(clippy::too_many_arguments)]
pub fn beacon_stepwise_attention_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    prev_beacons: usize,
    raw_len: usize,
    beacon_count: usize,
    ratio: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> OpsResult<()> {
    if beacon_count == 0
        || raw_len == 0
        || ratio == 0
        || n_heads == 0
        || n_kv_heads == 0
        || head_dim == 0
        || head_dim > 256
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return Err(OpsError::InvalidShape(
            "beacon_stepwise_attention_bf16: invalid attention geometry".into(),
        ));
    }
    let b = attn_block();
    if b < 32 {
        return Err(OpsError::InvalidShape(
            "beacon_stepwise_attention_bf16 requires >= 32 threads/block".into(),
        ));
    }
    let warps_per_block = (b / 32) as usize;
    let total_warps = beacon_count
        .checked_mul(n_heads)
        .ok_or_else(|| OpsError::InvalidShape("beacon attention warp overflow".into()))?;
    let grid_x = u32::try_from(total_warps.div_ceil(warps_per_block).max(1))
        .map_err(|_| OpsError::InvalidShape("beacon attention grid overflow".into()))?;

    let mut pb_u32 = prev_beacons as u32;
    let mut rl_u32 = raw_len as u32;
    let mut bc_u32 = beacon_count as u32;
    let mut rat_u32 = ratio as u32;
    let mut nh_u32 = n_heads as u32;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("beacon_stepwise_attention_bf16_kernel")?;
    let (mut pq, mut pkc, mut pvc, mut ppt, mut po) = (q, k_cache, v_cache, page_table_i32, out);
    let mut params: [*mut c_void; 13] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pkc as *mut CUdeviceptr).cast(),
        (&mut pvc as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut pb_u32 as *mut u32).cast(),
        (&mut rl_u32 as *mut u32).cast(),
        (&mut bc_u32 as *mut u32).cast(),
        (&mut rat_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
    ];
    // SAFETY: Caller supplies allocated `[beacon_count, n_heads, head_dim]` Q/out and paged KV.
    unsafe { func.launch([grid_x, 1, 1], [b, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Pass 1 of race-free KV compaction: stages `[src_start, src_start + count)` slots into `stage_out`.
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_stage_read_bytes(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    plane: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    stage_out: CUdeviceptr,
    src_start: usize,
    count: usize,
    n_kv_heads: usize,
    slot_bytes: usize,
) -> OpsResult<()> {
    launch_stage_copy(
        cache,
        ctx,
        stream,
        "kv_cache_stage_read_bytes_kernel",
        plane,
        page_table_i32,
        stage_out,
        src_start,
        count,
        n_kv_heads,
        slot_bytes,
    )
}

/// Pass 2 of race-free KV compaction: writes `stage_in` into `[dst_start, dst_start + count)` slots.
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_stage_write_bytes(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    stage_in: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    plane: CUdeviceptr,
    dst_start: usize,
    count: usize,
    n_kv_heads: usize,
    slot_bytes: usize,
) -> OpsResult<()> {
    launch_stage_copy(
        cache,
        ctx,
        stream,
        "kv_cache_stage_write_bytes_kernel",
        stage_in,
        page_table_i32,
        plane,
        dst_start,
        count,
        n_kv_heads,
        slot_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_stage_copy(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    kernel_name: &str,
    a_ptr: CUdeviceptr,
    page_table_i32: CUdeviceptr,
    b_ptr: CUdeviceptr,
    pos_start: usize,
    count: usize,
    n_kv_heads: usize,
    slot_bytes: usize,
) -> OpsResult<()> {
    if count == 0 {
        return Ok(());
    }
    if n_kv_heads == 0 || slot_bytes == 0 || a_ptr == 0 || b_ptr == 0 {
        return Err(OpsError::InvalidShape(
            "kv_cache_stage_bytes: invalid plane geometry".into(),
        ));
    }
    let total = count
        .checked_mul(n_kv_heads)
        .and_then(|v| v.checked_mul(slot_bytes))
        .ok_or_else(|| OpsError::InvalidShape("kv_cache_stage_bytes overflow".into()))?;

    let mut pos_u32 = u32::try_from(pos_start)
        .map_err(|_| OpsError::InvalidShape("kv_cache_stage_bytes pos overflows u32".into()))?;
    let mut cnt_u32 = u32::try_from(count)
        .map_err(|_| OpsError::InvalidShape("kv_cache_stage_bytes count overflows u32".into()))?;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut sb_u32 = u32::try_from(slot_bytes).map_err(|_| {
        OpsError::InvalidShape("kv_cache_stage_bytes slot_bytes overflows u32".into())
    })?;

    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function(kernel_name)?;
    let (mut pa, mut ppt, mut pb) = (a_ptr, page_table_i32, b_ptr);
    let mut params: [*mut c_void; 7] = [
        (&mut pa as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut pos_u32 as *mut u32).cast(),
        (&mut cnt_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut sb_u32 as *mut u32).cast(),
    ];
    let block = 256u32;
    // SAFETY: Caller ensures `page_table` covers `[pos_start + count]` and staging buffer fits `total` bytes.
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
