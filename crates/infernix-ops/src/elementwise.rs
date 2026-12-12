//! Host wrappers for elementwise, cast, embedding gather, and L2-normalization ops.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream};
use infernix_core::tuning::active_tuning;

use crate::error::{OpsError, OpsResult};
use crate::kernel_cache::{KernelCache, grid_1d};

const KERNEL_SRC: &str = include_str!("../kernels/elementwise.cu");
const MOD_NAME: &str = "elementwise.cu";

fn block() -> u32 {
    active_tuning().ops.elementwise_block_threads
}

fn check_non_empty(n: usize, label: &str) -> OpsResult<u64> {
    if n == 0 {
        return Err(OpsError::InvalidShape(format!("{label}: zero elements")));
    }
    Ok(n as u64)
}

fn is_aligned_16(ptr: CUdeviceptr) -> bool {
    (ptr & 15) == 0
}

#[allow(clippy::too_many_arguments)]
fn launch_bf16_binop_1d(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    label: &str,
    scalar_kernel: &str,
    vec8_kernel: &str,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    let mut n_elem = check_non_empty(n, label)?;
    let use_vec8 =
        n.is_multiple_of(8) && is_aligned_16(a) && is_aligned_16(b) && is_aligned_16(out);
    let (kname, launch_elems) = if use_vec8 {
        n_elem = (n >> 3) as u64;
        (vec8_kernel, n >> 3)
    } else {
        (scalar_kernel, n)
    };
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function(kname)?;
    let (mut pa, mut pb, mut po) = (a, b, out);
    let mut params: [*mut c_void; 4] = [
        (&mut pa as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut n_elem as *mut u64).cast(),
    ];
    // SAFETY: Caller supplies valid device buffers for `n` BF16 elements.
    unsafe {
        func.launch(
            [grid_1d(launch_elems, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Computes `out[i] = bf16(float(a[i]) + float(b[i]))` over `n` BF16 elements on `stream`.
pub fn residual_add_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    launch_bf16_binop_1d(
        cache,
        ctx,
        stream,
        "residual_add_bf16",
        "residual_add_bf16_kernel",
        "residual_add_bf16_vec8_kernel",
        a,
        b,
        out,
        n,
    )
}

/// Evaluates `out[m, n] = bf16(silu(gate_up[m, n]) * gate_up[m, n + n_half])` over `[m_rows, 2 * n_half]`.
pub fn swiglu_packed_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    gate_up: CUdeviceptr,
    out: CUdeviceptr,
    m_rows: usize,
    n_half: usize,
) -> OpsResult<()> {
    let total = m_rows
        .checked_mul(n_half)
        .ok_or_else(|| OpsError::InvalidShape("swiglu_packed_bf16 total overflow".into()))?;
    check_non_empty(total, "swiglu_packed_bf16")?;
    let mut m_u32 = u32::try_from(m_rows)
        .map_err(|_| OpsError::InvalidShape("swiglu_packed_bf16 m_rows overflows u32".into()))?;
    let n_u32 = u32::try_from(n_half)
        .map_err(|_| OpsError::InvalidShape("swiglu_packed_bf16 n_half overflows u32".into()))?;
    let use_vec8 = n_half.is_multiple_of(8) && is_aligned_16(gate_up) && is_aligned_16(out);
    let (kname, mut n_arg, launch_elems) = if use_vec8 {
        ("swiglu_packed_bf16_vec8_kernel", n_u32 >> 3, total >> 3)
    } else {
        ("swiglu_packed_bf16_kernel", n_u32, total)
    };
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function(kname)?;
    let (mut pgu, mut po) = (gate_up, out);
    let mut params: [*mut c_void; 4] = [
        (&mut pgu as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_arg as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies `[m_rows, 2 * n_half]` gate_up and `[m_rows, n_half]` out BF16 buffers.
    unsafe {
        func.launch(
            [grid_1d(launch_elems, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Computes `out[r, c] = bf16(float(x[r, c]) + float(bias[c]))` over `[rows, cols]`.
#[allow(clippy::too_many_arguments)]
pub fn add_bias_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    bias: CUdeviceptr,
    out: CUdeviceptr,
    rows: usize,
    cols: usize,
) -> OpsResult<()> {
    if rows == 0 || cols == 0 {
        return Err(OpsError::InvalidShape("add_bias_bf16: empty shape".into()));
    }
    let mut r_u64 = rows as u64;
    let mut c_u32 = u32::try_from(cols)
        .map_err(|_| OpsError::InvalidShape("add_bias_bf16: cols overflows u32".into()))?;
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| OpsError::InvalidShape("add_bias_bf16: element overflow".into()))?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("add_bias_bf16_kernel")?;
    let (mut px, mut pb, mut po) = (x, bias, out);
    let mut params: [*mut c_void; 5] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut pb as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut r_u64 as *mut u64).cast(),
        (&mut c_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller provides `[rows, cols]` x/out and `[cols]` bias in device memory.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Computes `out[i] = bf16(silu(gate[i]) * up[i])` over `n` BF16 elements.
pub fn silu_and_mul_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    launch_bf16_binop_1d(
        cache,
        ctx,
        stream,
        "silu_and_mul_bf16",
        "silu_and_mul_bf16_kernel",
        "silu_and_mul_bf16_vec8_kernel",
        gate,
        up,
        out,
        n,
    )
}

/// Computes `out[i] = bf16(x[i] * sigmoid(z[i]))` over `n` BF16 elements.
pub fn sigmoid_gate_mul_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    z: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    launch_bf16_binop_1d(
        cache,
        ctx,
        stream,
        "sigmoid_gate_mul_bf16",
        "sigmoid_gate_mul_bf16_kernel",
        "sigmoid_gate_mul_bf16_vec8_kernel",
        x,
        z,
        out,
        n,
    )
}

/// Computes `out[i] = bf16(gelu_tanh(x[i]))` over `n` BF16 elements.
pub fn gelu_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    let mut n_elem = check_non_empty(n, "gelu_bf16")?;
    let use_vec8 = n.is_multiple_of(8) && is_aligned_16(x) && is_aligned_16(out);
    let (kname, launch_elems) = if use_vec8 {
        n_elem = (n >> 3) as u64;
        ("gelu_bf16_vec8_kernel", n >> 3)
    } else {
        ("gelu_bf16_kernel", n)
    };
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function(kname)?;
    let (mut px, mut po) = (x, out);
    let mut params: [*mut c_void; 3] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut n_elem as *mut u64).cast(),
    ];
    // SAFETY: Caller supplies valid device buffers for `n` BF16 elements.
    unsafe {
        func.launch(
            [grid_1d(launch_elems, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Converts `n` BF16 elements into FP32 on GPU.
pub fn cast_bf16_to_f32(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    let mut n_u64 = check_non_empty(n, "cast_bf16_to_f32")?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("cast_bf16_to_f32_kernel")?;
    let (mut ps, mut pd) = (src, dst);
    let mut params: [*mut c_void; 3] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut n_u64 as *mut u64).cast(),
    ];
    // SAFETY: Valid `n`-element BF16 and FP32 device buffers.
    unsafe {
        func.launch(
            [grid_1d(n, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Converts `n` FP32 elements into round-to-nearest-even BF16 on GPU.
pub fn cast_f32_to_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: usize,
) -> OpsResult<()> {
    let mut n_u64 = check_non_empty(n, "cast_f32_to_bf16")?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("cast_f32_to_bf16_kernel")?;
    let (mut ps, mut pd) = (src, dst);
    let mut params: [*mut c_void; 3] = [
        (&mut ps as *mut CUdeviceptr).cast(),
        (&mut pd as *mut CUdeviceptr).cast(),
        (&mut n_u64 as *mut u64).cast(),
    ];
    // SAFETY: Valid `n`-element FP32 and BF16 device buffers.
    unsafe {
        func.launch(
            [grid_1d(n, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Gathers BF16 embedding rows `out[t, :] = table[token_ids[t], :]` with bounds checking against `vocab_size`.
#[allow(clippy::too_many_arguments)]
pub fn embed_gather_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    table: CUdeviceptr,
    token_ids: CUdeviceptr,
    out: CUdeviceptr,
    num_tokens: usize,
    hidden_dim: usize,
    vocab_size: usize,
) -> OpsResult<()> {
    if num_tokens == 0 || hidden_dim == 0 || vocab_size == 0 {
        return Err(OpsError::InvalidShape(
            "embed_gather_bf16: zero dimension".into(),
        ));
    }
    let mut t_u32 = u32::try_from(num_tokens)
        .map_err(|_| OpsError::InvalidShape("embed_gather num_tokens overflows u32".into()))?;
    let mut h_u32 = u32::try_from(hidden_dim)
        .map_err(|_| OpsError::InvalidShape("embed_gather hidden_dim overflows u32".into()))?;
    let mut v_u32 = u32::try_from(vocab_size)
        .map_err(|_| OpsError::InvalidShape("embed_gather vocab_size overflows u32".into()))?;
    let total = num_tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| OpsError::InvalidShape("embed_gather total overflow".into()))?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("embed_gather_bf16_kernel")?;
    let (mut pt, mut pi, mut po) = (table, token_ids, out);
    let mut params: [*mut c_void; 6] = [
        (&mut pt as *mut CUdeviceptr).cast(),
        (&mut pi as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut t_u32 as *mut u32).cast(),
        (&mut h_u32 as *mut u32).cast(),
        (&mut v_u32 as *mut u32).cast(),
    ];
    // SAFETY: Caller supplies `[vocab_size, hidden_dim]` table, `[num_tokens]` i32 ids, `[num_tokens, hidden_dim]` out.
    unsafe {
        func.launch(
            [grid_1d(total, block()), 1, 1],
            [block(), 1, 1],
            0,
            stream,
            &mut params,
        )
    }?;
    Ok(())
}

/// Normalizes each BF16 row `[rows, dim]` by its L2 norm (`x / sqrt(sum(x^2) + eps)`).
#[allow(clippy::too_many_arguments)]
pub fn l2norm_bf16(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: CUdeviceptr,
    out: CUdeviceptr,
    rows: usize,
    dim: usize,
    eps: f32,
) -> OpsResult<()> {
    if rows == 0 || dim == 0 {
        return Err(OpsError::InvalidShape("l2norm_bf16: zero dimension".into()));
    }
    let mut r_u64 = rows as u64;
    let mut d_u32 = u32::try_from(dim)
        .map_err(|_| OpsError::InvalidShape("l2norm_bf16 dim overflows u32".into()))?;
    let mut eps_val = eps;
    let grid_x = u32::try_from(rows)
        .map_err(|_| OpsError::InvalidShape("l2norm_bf16 rows overflows u32 grid".into()))?;
    let module = cache.get_or_compile(ctx, MOD_NAME, KERNEL_SRC)?;
    let func = module.function("l2norm_bf16_kernel")?;
    let (mut px, mut po) = (x, out);
    let mut params: [*mut c_void; 5] = [
        (&mut px as *mut CUdeviceptr).cast(),
        (&mut po as *mut CUdeviceptr).cast(),
        (&mut r_u64 as *mut u64).cast(),
        (&mut d_u32 as *mut u32).cast(),
        (&mut eps_val as *mut f32).cast(),
    ];
    // SAFETY: Caller provides `[rows, dim]` BF16 buffers in device memory.
    unsafe { func.launch([grid_x, 1, 1], [block(), 1, 1], 0, stream, &mut params) }?;
    Ok(())
}
