//! Host dispatch wrappers for `P=64` quantized paged KV-cache append and
//! online-softmax GQA attention across all 8 [`KvCacheStorage`] profiles.

use std::ffi::c_void;
use std::sync::OnceLock;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_core::tuning::with_active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};
pub use crate::kv_quant_dev::{
    kv_cache_append_quant_pos_dev, paged_softmax_attention_quant_pos_dev,
    paged_softmax_attention_quant_splitk_pos_dev,
};
pub use crate::kv_quant_splitk::paged_softmax_attention_quant_splitk;

const VQ2_TABLES_CUH: &str = include_str!("../kernels/kv_cache_vq2_tables.cuh");
const CODECS_CUH: &str = include_str!("../kernels/kv_cache_codecs.cuh");
const FAST_CUH: &str = include_str!("../kernels/kv_cache_fast.cuh");
const KERNEL_CU: &str = include_str!("../kernels/kv_cache_quant.cu");
const SPLITK_CUH: &str = include_str!("../kernels/kv_cache_splitk.cuh");
pub(crate) const MOD_NAME: &str = "kv_cache_quant.cu";

pub(crate) fn combined_kernel_source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        let mut s = String::with_capacity(
            VQ2_TABLES_CUH.len()
                + CODECS_CUH.len()
                + FAST_CUH.len()
                + KERNEL_CU.len()
                + SPLITK_CUH.len()
                + 8,
        );
        s.push_str(VQ2_TABLES_CUH);
        s.push('\n');
        s.push_str(CODECS_CUH);
        s.push('\n');
        s.push_str(FAST_CUH);
        s.push('\n');
        s.push_str(KERNEL_CU);
        s.push('\n');
        s.push_str(SPLITK_CUH);
        s
    })
}

/// Device backing plane pointers for one `P=64` paged KV layer.
#[derive(Debug, Clone, Copy)]
pub struct PagedKvPlanes {
    /// Physical K data/code plane.
    pub k_data: CUdeviceptr,
    /// Physical V data/code plane.
    pub v_data: CUdeviceptr,
    /// Physical K scale/side plane (`0` for [`KvCacheStorage::BFloat16`]).
    pub k_scale: CUdeviceptr,
    /// Physical V scale/side plane (`0` for [`KvCacheStorage::BFloat16`]).
    pub v_scale: CUdeviceptr,
}

pub(crate) fn validate_planes(
    storage: KvCacheStorage,
    head_dim: usize,
    planes: &PagedKvPlanes,
) -> OpsResult<()> {
    let hd_i32 = i32::try_from(head_dim)
        .map_err(|_| OpsError::InvalidShape("KV head_dim overflows i32".into()))?;
    let layout = paged_kv_storage_layout(storage, hd_i32)?;
    if planes.k_data == 0 || planes.v_data == 0 {
        return Err(OpsError::InvalidShape(
            "PagedKvPlanes requires non-null k_data and v_data".into(),
        ));
    }
    if layout.key.has_scale() && planes.k_scale == 0 {
        return Err(OpsError::InvalidShape(format!(
            "KV storage {storage:?} requires non-null k_scale plane"
        )));
    }
    if layout.value.has_scale() && planes.v_scale == 0 {
        return Err(OpsError::InvalidShape(format!(
            "KV storage {storage:?} requires non-null v_scale plane"
        )));
    }
    Ok(())
}

/// Appends `[tokens, n_kv_heads, head_dim]` BF16 K/V tensors into `P=64` quantized
/// physical page buffers indexed by `page_table_i32` for any of the 8 [`KvCacheStorage`] profiles.
#[allow(clippy::too_many_arguments)]
pub fn kv_cache_append_quant(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    start_pos: usize,
    tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> OpsResult<()> {
    kv_cache_append_quant_impl(
        cache,
        ctx,
        stream,
        storage,
        k_in,
        v_in,
        planes,
        page_table_i32,
        start_pos,
        0,
        tokens,
        n_kv_heads,
        head_dim,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_cache_append_quant_impl(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    k_in: CUdeviceptr,
    v_in: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    start_pos: usize,
    pos_ptr: CUdeviceptr,
    tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> OpsResult<()> {
    if tokens == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "kv_cache_append_quant invalid shape tokens={tokens} kv_heads={n_kv_heads} head_dim={head_dim}"
        )));
    }
    validate_planes(storage, head_dim, &planes)?;
    if k_in == 0 || v_in == 0 || page_table_i32 == 0 {
        return Err(OpsError::InvalidShape(
            "kv_cache_append_quant requires non-null input and page_table pointers".into(),
        ));
    }
    let mut sp_u32 = u32::try_from(start_pos).map_err(|_| {
        OpsError::InvalidShape("kv_cache_append_quant start_pos overflows u32".into())
    })?;
    let mut t_u32 = u32::try_from(tokens)
        .map_err(|_| OpsError::InvalidShape("kv_cache_append_quant tokens overflows u32".into()))?;
    let mut nkv_u32 = u32::try_from(n_kv_heads).map_err(|_| {
        OpsError::InvalidShape("kv_cache_append_quant n_kv_heads overflows u32".into())
    })?;
    let mut hd_u32 = head_dim as u32;
    let mut st_u32 = u32::from(storage as u8);

    let block = with_active_tuning(|t| t.ops.kv_quant_block_threads);
    let warps = (block / 32).max(1) as usize;
    let total_units = tokens
        .checked_mul(n_kv_heads)
        .ok_or_else(|| OpsError::InvalidShape("kv_cache_append_quant unit overflow".into()))?;
    let grid_x = u32::try_from(total_units.div_ceil(warps).max(1))
        .map_err(|_| OpsError::InvalidShape("kv_cache_append_quant grid overflow".into()))?;

    let module =
        cache.get_or_compile_with(ctx, MOD_NAME, combined_kernel_source(), 1, false, || {
            vec![format!("-DKV_QUANT_WARPS={warps}u")]
        })?;
    let func = module.function("kv_cache_append_quant_kernel")?;
    let (mut pki, mut pvi) = (k_in, v_in);
    let (mut pkd, mut pvd, mut pks, mut pvs, mut ppt, mut ppos) = (
        planes.k_data,
        planes.v_data,
        planes.k_scale,
        planes.v_scale,
        page_table_i32,
        pos_ptr,
    );
    let mut params: [*mut c_void; 13] = [
        (&mut pki as *mut CUdeviceptr).cast(),
        (&mut pvi as *mut CUdeviceptr).cast(),
        (&mut pkd as *mut CUdeviceptr).cast(),
        (&mut pvd as *mut CUdeviceptr).cast(),
        (&mut pks as *mut CUdeviceptr).cast(),
        (&mut pvs as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut sp_u32 as *mut u32).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut st_u32 as *mut u32).cast(),
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    // SAFETY: Caller provides valid BF16 `[tokens, n_kv_heads, head_dim]` inputs and paged planes.
    unsafe { func.launch([grid_x, 1, 1], [block, 1, 1], 0, stream, &mut params) }?;
    Ok(())
}

/// Evaluates causal online-softmax GQA attention over `P=64` quantized paged KV cache
/// for any of the 8 [`KvCacheStorage`] profiles.
#[allow(clippy::too_many_arguments)]
pub fn paged_softmax_attention_quant(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    q: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
) -> OpsResult<()> {
    paged_softmax_attention_quant_impl(
        cache,
        ctx,
        stream,
        storage,
        q,
        planes,
        page_table_i32,
        out,
        q_tokens,
        past_len,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_logits,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_softmax_attention_quant_impl(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    storage: KvCacheStorage,
    q: CUdeviceptr,
    planes: PagedKvPlanes,
    page_table_i32: CUdeviceptr,
    out: CUdeviceptr,
    q_tokens: usize,
    past_len: usize,
    pos_ptr: CUdeviceptr,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: usize,
    sink_logits: Option<CUdeviceptr>,
) -> OpsResult<()> {
    if q_tokens == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 256 {
        return Err(OpsError::InvalidShape(format!(
            "paged_softmax_attention_quant invalid shape qt={q_tokens} h={n_heads}/{n_kv_heads} d={head_dim}"
        )));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(OpsError::InvalidShape(format!(
            "GQA n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
        )));
    }
    validate_planes(storage, head_dim, &planes)?;
    if q == 0 || out == 0 || page_table_i32 == 0 {
        return Err(OpsError::InvalidShape(
            "paged_softmax_attention_quant requires non-null q, out, and page_table".into(),
        ));
    }

    let mut qt_u32 = u32::try_from(q_tokens)
        .map_err(|_| OpsError::InvalidShape("q_tokens overflows u32".into()))?;
    let mut past_u32 = u32::try_from(past_len)
        .map_err(|_| OpsError::InvalidShape("past_len overflows u32".into()))?;
    let mut nh_u32 = n_heads as u32;
    let mut nkv_u32 = n_kv_heads as u32;
    let mut hd_u32 = head_dim as u32;
    let mut sc = scale;
    let mut sw_u32 = u32::try_from(sliding_window)
        .map_err(|_| OpsError::InvalidShape("sliding_window overflows u32".into()))?;
    let mut st_u32 = u32::from(storage as u8);

    let threads = q_tokens
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(|| {
            OpsError::InvalidShape("paged_softmax_attention_quant thread overflow".into())
        })?;

    let block = with_active_tuning(|t| t.ops.kv_quant_block_threads);
    let warps = (block / 32).max(1);
    let module =
        cache.get_or_compile_with(ctx, MOD_NAME, combined_kernel_source(), 1, false, || {
            vec![format!("-DKV_QUANT_WARPS={warps}u")]
        })?;
    let func = module.function("paged_softmax_attention_quant_kernel")?;
    let (mut pq, mut pkd, mut pvd, mut pks, mut pvs, mut ppt, mut psink, mut po, mut ppos) = (
        q,
        planes.k_data,
        planes.v_data,
        planes.k_scale,
        planes.v_scale,
        page_table_i32,
        sink_logits.unwrap_or(0),
        out,
        pos_ptr,
    );
    let mut params: [*mut c_void; 17] = [
        (&mut pq as *mut CUdeviceptr).cast(),
        (&mut pkd as *mut CUdeviceptr).cast(),
        (&mut pvd as *mut CUdeviceptr).cast(),
        (&mut pks as *mut CUdeviceptr).cast(),
        (&mut pvs as *mut CUdeviceptr).cast(),
        (&mut ppt as *mut CUdeviceptr).cast(),
        (&mut psink as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut qt_u32 as *mut u32).cast(),
        (&mut past_u32 as *mut u32).cast(),
        (&mut nh_u32 as *mut u32).cast(),
        (&mut nkv_u32 as *mut u32).cast(),
        (&mut hd_u32 as *mut u32).cast(),
        (&mut sc as *mut f32).cast(),
        (&mut sw_u32 as *mut u32).cast(),
        (&mut st_u32 as *mut u32).cast(),
        (&mut ppos as *mut CUdeviceptr).cast(),
    ];
    // SAFETY: Caller supplies valid Q/out BF16 buffers and populated quantized KV planes.
    unsafe {
        func.launch(
            [grid_1d(threads, block), 1, 1],
            [block, 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}
