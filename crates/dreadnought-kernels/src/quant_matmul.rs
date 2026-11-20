use crate::error::{KernelError, KernelResult};
use crate::weights::DeviceTensorBinding;
use dreadnought_core::DType;
use half::f16;
use std::sync::OnceLock;

static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

#[inline]
fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut table = Vec::with_capacity(65536);
        for i in 0..65536u32 {
            table.push(f16::from_bits(i as u16).to_f32());
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("F16 LUT must contain 65536 entries")
    })
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    f16_lut()[bits as usize]
}

/// Embedded NVRTC CUDA C kernels for fused on-the-fly `Q8_0`, `Q4_K`, and `Q6_K` linear projections
/// (`Y[M, N] = X[M, K] @ W[N, K]^T + optional_bias[N]`).
pub const QUANT_MATMUL_CUDA_SRC: &str = r#"
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, mask);
    }
    return v;
}

extern "C" __global__ void gemv_q8_0_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_q8,
    const float* __restrict__ bias,
    float* __restrict__ y,
    const int K,
    const int N)
{
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (col >= N) return;

    const int blocks_per_row = K >> 5;
    const float* x_row = x + ((size_t)row * K);
    const unsigned char* w_row = w_q8 + ((size_t)col * blocks_per_row * 34);

    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = w_row + b * 34;
        const unsigned short d_bits = ((unsigned short)blk[0]) | (((unsigned short)blk[1]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        const signed char q = (signed char)blk[2 + lane];
        acc += (d * (float)q) * x_row[(b << 5) + lane];
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[col];
        y[(size_t)row * N + col] = acc;
    }
}

__device__ __forceinline__ void unpack_q4_k_scale_min_dev(
    const int j,
    const unsigned char* __restrict__ sc_bytes,
    unsigned char& sc,
    unsigned char& m)
{
    if (j < 4) {
        sc = sc_bytes[j] & 63;
        m = sc_bytes[j + 4] & 63;
    } else {
        sc = (sc_bytes[j + 4] & 0x0F) | ((sc_bytes[j - 4] >> 6) << 4);
        m = (sc_bytes[j + 4] >> 4) | ((sc_bytes[j] >> 6) << 4);
    }
}

extern "C" __global__ void gemv_q4_k_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_q4k,
    const float* __restrict__ bias,
    float* __restrict__ y,
    const int K,
    const int N)
{
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    if (col >= N) return;

    const int super_blocks = K >> 8;
    const float* x_row = x + ((size_t)row * K);
    const unsigned char* w_row = w_q4k + ((size_t)col * super_blocks * 144);

    float acc = 0.0f;
    for (int sb = 0; sb < super_blocks; ++sb) {
        const unsigned char* blk = w_row + sb * 144;
        const unsigned short d_bits = ((unsigned short)blk[0]) | (((unsigned short)blk[1]) << 8);
        const unsigned short dmin_bits = ((unsigned short)blk[2]) | (((unsigned short)blk[3]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        const float dmin = __half2float(__ushort_as_half(dmin_bits));
        const unsigned char* scales = blk + 4;
        const unsigned char* qs = blk + 16;
        const float* x_sb = x_row + (sb << 8);

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            unsigned char sc1, m1, sc2, m2;
            unpack_q4_k_scale_min_dev(chunk * 2, scales, sc1, m1);
            unpack_q4_k_scale_min_dev(chunk * 2 + 1, scales, sc2, m2);
            const unsigned char packed = qs[chunk * 32 + lane];
            const float w_lo = (d * (float)sc1) * (float)(packed & 0x0F) - (dmin * (float)m1);
            const float w_hi = (d * (float)sc2) * (float)(packed >> 4) - (dmin * (float)m2);
            acc += w_lo * x_sb[chunk * 64 + lane];
            acc += w_hi * x_sb[chunk * 64 + 32 + lane];
        }
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[col];
        y[(size_t)row * N + col] = acc;
    }
}

extern "C" __global__ void gemv_q6_k_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_q6k,
    const float* __restrict__ bias,
    float* __restrict__ y,
    const int K,
    const int N)
{
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    const int l = threadIdx.x;
    if (col >= N) return;

    const int super_blocks = K >> 8;
    const float* x_row = x + ((size_t)row * K);
    const unsigned char* w_row = w_q6k + ((size_t)col * super_blocks * 210);
    const int is = l >> 4;

    float acc = 0.0f;
    for (int sb = 0; sb < super_blocks; ++sb) {
        const unsigned char* blk = w_row + sb * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        const unsigned short d_bits = ((unsigned short)blk[208]) | (((unsigned short)blk[209]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));
        const float* x_sb = x_row + (sb << 8);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned char ql0 = ql[h * 64 + l];
            const unsigned char ql32 = ql[h * 64 + l + 32];
            const unsigned char qhb = qh[h * 32 + l];
            const signed char* sch = sc + h * 8;
            const float* xh = x_sb + h * 128;

            const int q1 = (int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql32 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql32 >> 4) | (((qhb >> 6) & 3) << 4)) - 32;

            acc += d * (
                ((float)sch[is + 0] * (float)q1) * xh[l + 0] +
                ((float)sch[is + 2] * (float)q2) * xh[l + 32] +
                ((float)sch[is + 4] * (float)q3) * xh[l + 64] +
                ((float)sch[is + 6] * (float)q4) * xh[l + 96]
            );
        }
    }
    acc = warp_sum32(acc);
    if (l == 0) {
        if (bias != nullptr) acc += bias[col];
        y[(size_t)row * N + col] = acc;
    }
}
"#;

/// Computes `out[M, N] = x[M, K] @ weight[N, K]^T + optional_bias[N]` directly from a `WeightArena`
/// `DeviceTensorBinding` (`F32`, `F16`, `Q8_0`, `Q4KM`, or `Q6K`) with zero heap allocations.
pub fn quantized_linear_f32(
    x: &[f32],
    num_tokens: usize,
    weight: &DeviceTensorBinding,
    bias: Option<&DeviceTensorBinding>,
    out: &mut [f32],
) -> KernelResult<()> {
    if weight.shape.0.len() != 2 {
        return Err(KernelError::InvalidDimension(
            "Linear weight tensor must be 2D [out_features, in_features]",
        ));
    }
    let out_features = weight.shape.0[0];
    let in_features = weight.shape.0[1];
    if x.len() != num_tokens * in_features || out.len() != num_tokens * out_features {
        return Err(KernelError::InvalidDimension(
            "Activation or output slice shape mismatch in quantized_linear_f32",
        ));
    }
    let raw_w: &[u8] = unsafe {
        std::slice::from_raw_parts(weight.view.device_ptr as *const u8, weight.view.byte_len)
    };
    let bias_f32_slice: Option<BiasAccessor<'_>> = match bias {
        Some(b) => {
            if b.shape.numel() != out_features {
                return Err(KernelError::InvalidDimension("Bias length != out_features"));
            }
            let raw_b = unsafe {
                std::slice::from_raw_parts(b.view.device_ptr as *const u8, b.view.byte_len)
            };
            Some(BiasAccessor::from_raw(raw_b, b.view.dtype)?)
        }
        None => None,
    };

    match weight.view.dtype {
        DType::F32
        | DType::F16
        | DType::BF16
        | DType::Q8_0
        | DType::Q2K
        | DType::Q3K
        | DType::Q4KM
        | DType::Q5K
        | DType::Q6K
        | DType::IQ1S
        | DType::IQ1M
        | DType::IQ2XXS
        | DType::IQ2XS
        | DType::IQ2S
        | DType::IQ3XXS
        | DType::IQ3S
        | DType::IQ4XS => {}
        _ => {
            return Err(KernelError::InvalidDimension(
                "Unsupported weight DType in quantized_linear_f32",
            ))
        }
    }

    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }

    let dtype = weight.view.dtype;
    let work = num_tokens
        .saturating_mul(out_features)
        .saturating_mul(in_features);
    let workers = if work >= 1_048_576 && out_features >= 64 {
        let max_hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(12);
        (work / 524_288).clamp(1, max_hw)
    } else {
        1
    };

    if workers <= 1 {
        compute_token_chunk(
            x,
            num_tokens,
            raw_w,
            dtype,
            in_features,
            out_features,
            bias_f32_slice,
            out,
        );
        return Ok(());
    }

    if num_tokens >= 4 {
        let eff_workers = workers.min(num_tokens);
        let tokens_per_worker = num_tokens.div_ceil(eff_workers);
        let mut x_chunks = x.chunks(tokens_per_worker * in_features);
        let mut out_chunks = out.chunks_mut(tokens_per_worker * out_features);

        let first_x = x_chunks.next();
        let first_out = out_chunks.next();

        std::thread::scope(|s| {
            for (x_chunk, out_chunk) in x_chunks.zip(out_chunks) {
                let chunk_tokens = out_chunk.len() / out_features;
                s.spawn(move || {
                    compute_token_chunk(
                        x_chunk,
                        chunk_tokens,
                        raw_w,
                        dtype,
                        in_features,
                        out_features,
                        bias_f32_slice,
                        out_chunk,
                    );
                });
            }

            if let (Some(x_chunk), Some(out_chunk)) = (first_x, first_out) {
                let chunk_tokens = out_chunk.len() / out_features;
                compute_token_chunk(
                    x_chunk,
                    chunk_tokens,
                    raw_w,
                    dtype,
                    in_features,
                    out_features,
                    bias_f32_slice,
                    out_chunk,
                );
            }
        });
    } else {
        let eff_workers = workers.min(out_features);
        let rows_per_worker = out_features.div_ceil(eff_workers);
        let mut token_iters: [Option<std::slice::ChunksMut<'_, f32>>; 3] = [None, None, None];
        for (slot, tok_out) in token_iters
            .iter_mut()
            .zip(out.chunks_exact_mut(out_features))
        {
            *slot = Some(tok_out.chunks_mut(rows_per_worker));
        }

        let mut first_slices: [Option<&mut [f32]>; 3] = [None, None, None];
        let mut first_rows = 0usize;
        for m in 0..num_tokens {
            if let Some(iter) = token_iters[m].as_mut() {
                if let Some(slice) = iter.next() {
                    first_rows = slice.len();
                    first_slices[m] = Some(slice);
                }
            }
        }

        std::thread::scope(|s| {
            let mut row_start = first_rows;
            loop {
                let mut chunk_slices: [Option<&mut [f32]>; 3] = [None, None, None];
                let mut chunk_rows = 0usize;
                for m in 0..num_tokens {
                    if let Some(iter) = token_iters[m].as_mut() {
                        if let Some(slice) = iter.next() {
                            chunk_rows = slice.len();
                            chunk_slices[m] = Some(slice);
                        }
                    }
                }
                if chunk_rows == 0 {
                    break;
                }
                let start = row_start;
                row_start += chunk_rows;
                s.spawn(move || {
                    compute_row_chunk(
                        x,
                        num_tokens,
                        raw_w,
                        dtype,
                        in_features,
                        start,
                        chunk_rows,
                        bias_f32_slice,
                        chunk_slices,
                    );
                });
            }

            if first_rows > 0 {
                compute_row_chunk(
                    x,
                    num_tokens,
                    raw_w,
                    dtype,
                    in_features,
                    0,
                    first_rows,
                    bias_f32_slice,
                    first_slices,
                );
            }
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compute_token_chunk(
    x_chunk: &[f32],
    chunk_tokens: usize,
    raw_w: &[u8],
    dtype: DType,
    in_features: usize,
    out_features: usize,
    bias: Option<BiasAccessor<'_>>,
    out_chunk: &mut [f32],
) {
    match dtype {
        DType::F32 => {
            let w_f32: &[f32] = bytemuck::cast_slice(raw_w);
            for n in 0..out_features {
                let w_row = &w_f32[n * in_features..(n + 1) * in_features];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_f32_row(w_row, x_row) + b;
                }
            }
        }
        DType::F16 => {
            let w_f16: &[f16] = bytemuck::cast_slice(raw_w);
            for n in 0..out_features {
                let w_row = &w_f16[n * in_features..(n + 1) * in_features];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_f16_row(w_row, x_row) + b;
                }
            }
        }
        DType::Q8_0 => {
            let row_bytes = (in_features / 32) * 34;
            for n in 0..out_features {
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_q8_0_row(w_row, x_row) + b;
                }
            }
        }
        DType::Q4KM => {
            let row_bytes = (in_features / 256) * 144;
            for n in 0..out_features {
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_q4_k_row(w_row, x_row) + b;
                }
            }
        }
        DType::Q6K => {
            let row_bytes = (in_features / 256) * 210;
            for n in 0..out_features {
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_q6_k_row(w_row, x_row) + b;
                }
            }
        }
        other => {
            let row_bytes = other
                .storage_bytes_for_numel(in_features)
                .expect("validated row byte length");
            let mut deq = vec![0.0f32; in_features];
            for n in 0..out_features {
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                crate::ggml_quants::dequantize_row_to_f32(other, w_row, &mut deq)
                    .expect("dequantize_row_to_f32");
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..chunk_tokens {
                    let x_row = &x_chunk[m * in_features..(m + 1) * in_features];
                    out_chunk[m * out_features + n] = dot_f32_row(&deq, x_row) + b;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_row_chunk(
    x: &[f32],
    num_tokens: usize,
    raw_w: &[u8],
    dtype: DType,
    in_features: usize,
    row_start: usize,
    chunk_rows: usize,
    bias: Option<BiasAccessor<'_>>,
    mut out_slices: [Option<&mut [f32]>; 3],
) {
    match dtype {
        DType::F32 => {
            let w_f32: &[f32] = bytemuck::cast_slice(raw_w);
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &w_f32[n * in_features..(n + 1) * in_features];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_f32_row(w_row, x_row) + b;
                    }
                }
            }
        }
        DType::F16 => {
            let w_f16: &[f16] = bytemuck::cast_slice(raw_w);
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &w_f16[n * in_features..(n + 1) * in_features];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_f16_row(w_row, x_row) + b;
                    }
                }
            }
        }
        DType::Q8_0 => {
            let row_bytes = (in_features / 32) * 34;
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_q8_0_row(w_row, x_row) + b;
                    }
                }
            }
        }
        DType::Q4KM => {
            let row_bytes = (in_features / 256) * 144;
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_q4_k_row(w_row, x_row) + b;
                    }
                }
            }
        }
        DType::Q6K => {
            let row_bytes = (in_features / 256) * 210;
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_q6_k_row(w_row, x_row) + b;
                    }
                }
            }
        }
        other => {
            let row_bytes = other
                .storage_bytes_for_numel(in_features)
                .expect("validated row byte length");
            let mut deq = vec![0.0f32; in_features];
            for n_local in 0..chunk_rows {
                let n = row_start + n_local;
                let w_row = &raw_w[n * row_bytes..(n + 1) * row_bytes];
                crate::ggml_quants::dequantize_row_to_f32(other, w_row, &mut deq)
                    .expect("dequantize_row_to_f32");
                let b = bias.map_or(0.0, |ba| ba.get(n));
                for m in 0..num_tokens {
                    let x_row = &x[m * in_features..(m + 1) * in_features];
                    if let Some(out_s) = out_slices[m].as_deref_mut() {
                        out_s[n_local] = dot_f32_row(&deq, x_row) + b;
                    }
                }
            }
        }
    }
}

/// 4-way unrolled `F32` dot product for auto-vectorized SIMD FMA accumulation.
#[inline]
fn dot_f32_row(w_row: &[f32], x_row: &[f32]) -> f32 {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let w_chunks = w_row.chunks_exact(4);
    let x_chunks = x_row.chunks_exact(4);
    let w_rem = w_chunks.remainder();
    let x_rem = x_chunks.remainder();
    for (wc, xc) in w_chunks.zip(x_chunks) {
        a0 += wc[0] * xc[0];
        a1 += wc[1] * xc[1];
        a2 += wc[2] * xc[2];
        a3 += wc[3] * xc[3];
    }
    let mut sum = (a0 + a1) + (a2 + a3);
    for (&wv, &xv) in w_rem.iter().zip(x_rem.iter()) {
        sum += wv * xv;
    }
    sum
}

/// 4-way unrolled `F16` dot product using the L2-resident `F16 -> F32` LUT.
#[inline]
fn dot_f16_row(w_row: &[f16], x_row: &[f32]) -> f32 {
    let lut = f16_lut();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let w_chunks = w_row.chunks_exact(4);
    let x_chunks = x_row.chunks_exact(4);
    let w_rem = w_chunks.remainder();
    let x_rem = x_chunks.remainder();
    for (wc, xc) in w_chunks.zip(x_chunks) {
        a0 += lut[wc[0].to_bits() as usize] * xc[0];
        a1 += lut[wc[1].to_bits() as usize] * xc[1];
        a2 += lut[wc[2].to_bits() as usize] * xc[2];
        a3 += lut[wc[3].to_bits() as usize] * xc[3];
    }
    let mut sum = (a0 + a1) + (a2 + a3);
    for (&wv, &xv) in w_rem.iter().zip(x_rem.iter()) {
        sum += f16_bits_to_f32(wv.to_bits()) * xv;
    }
    sum
}

/// Fused in-register `Q8_0` dot product.
#[inline]
pub fn dot_q8_0_row(w_blocks: &[u8], x_row: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_blocks.chunks_exact(34).zip(x_row.chunks_exact(32)) {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs: &[u8; 32] = blk[2..34].try_into().unwrap();
        let xb: &[f32; 32] = x_blk.try_into().unwrap();
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for i in 0..8 {
            let k = i * 4;
            a0 += ((qs[k] as i8) as f32) * xb[k];
            a1 += ((qs[k + 1] as i8) as f32) * xb[k + 1];
            a2 += ((qs[k + 2] as i8) as f32) * xb[k + 2];
            a3 += ((qs[k + 3] as i8) as f32) * xb[k + 3];
        }
        total += d * ((a0 + a1) + (a2 + a3));
    }
    total
}

/// Fused in-register `Q4_K` super-block dot product.
#[inline]
pub fn dot_q4_k_row(w_blocks: &[u8], x_row: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_sb) in w_blocks.chunks_exact(144).zip(x_row.chunks_exact(256)) {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs = &blk[16..144];
        for j in 0..4 {
            let (sc1, m1) = unpack_scale_min(j * 2, scales);
            let (sc2, m2) = unpack_scale_min(j * 2 + 1, scales);
            let d_lo = d * (sc1 as f32);
            let m_lo = dmin * (m1 as f32);
            let d_hi = d * (sc2 as f32);
            let m_hi = dmin * (m2 as f32);

            let base = j * 64;
            let qs_chunk: &[u8; 32] = qs[j * 32..(j + 1) * 32].try_into().unwrap();
            let x_lo: &[f32; 32] = x_sb[base..base + 32].try_into().unwrap();
            let x_hi: &[f32; 32] = x_sb[base + 32..base + 64].try_into().unwrap();

            let (mut lo0, mut lo1, mut lo2, mut lo3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut hi0, mut hi1, mut hi2, mut hi3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut s_lo0, mut s_lo1, mut s_lo2, mut s_lo3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut s_hi0, mut s_hi1, mut s_hi2, mut s_hi3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            for i in 0..8 {
                let k = i * 4;
                let b0 = qs_chunk[k];
                let b1 = qs_chunk[k + 1];
                let b2 = qs_chunk[k + 2];
                let b3 = qs_chunk[k + 3];

                let xl0 = x_lo[k];
                let xl1 = x_lo[k + 1];
                let xl2 = x_lo[k + 2];
                let xl3 = x_lo[k + 3];

                let xh0 = x_hi[k];
                let xh1 = x_hi[k + 1];
                let xh2 = x_hi[k + 2];
                let xh3 = x_hi[k + 3];

                lo0 += ((b0 & 0x0F) as f32) * xl0;
                lo1 += ((b1 & 0x0F) as f32) * xl1;
                lo2 += ((b2 & 0x0F) as f32) * xl2;
                lo3 += ((b3 & 0x0F) as f32) * xl3;

                s_lo0 += xl0;
                s_lo1 += xl1;
                s_lo2 += xl2;
                s_lo3 += xl3;

                hi0 += ((b0 >> 4) as f32) * xh0;
                hi1 += ((b1 >> 4) as f32) * xh1;
                hi2 += ((b2 >> 4) as f32) * xh2;
                hi3 += ((b3 >> 4) as f32) * xh3;

                s_hi0 += xh0;
                s_hi1 += xh1;
                s_hi2 += xh2;
                s_hi3 += xh3;
            }

            let dot_lo = (lo0 + lo1) + (lo2 + lo3);
            let sum_lo = (s_lo0 + s_lo1) + (s_lo2 + s_lo3);
            let dot_hi = (hi0 + hi1) + (hi2 + hi3);
            let sum_hi = (s_hi0 + s_hi1) + (s_hi2 + s_hi3);

            total += (d_lo * dot_lo - m_lo * sum_lo) + (d_hi * dot_hi - m_hi * sum_hi);
        }
    }
    total
}

/// Fused in-register `Q6_K` super-block dot product.
#[inline]
pub fn dot_q6_k_row(w_blocks: &[u8], x_row: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_sb) in w_blocks.chunks_exact(210).zip(x_row.chunks_exact(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut sb_acc = 0.0f32;
        for half_idx in 0..2 {
            let ql_h = &ql[half_idx * 64..(half_idx + 1) * 64];
            let qh_h = &qh[half_idx * 32..(half_idx + 1) * 32];
            let sc_h: &[u8; 8] = scales[half_idx * 8..(half_idx + 1) * 8].try_into().unwrap();
            let x_h = &x_sb[half_idx * 128..(half_idx + 1) * 128];

            for is in 0..2 {
                let base = is * 16;
                let ql_lo: &[u8; 16] = ql_h[base..base + 16].try_into().unwrap();
                let ql_hi: &[u8; 16] = ql_h[base + 32..base + 48].try_into().unwrap();
                let qh_s: &[u8; 16] = qh_h[base..base + 16].try_into().unwrap();
                let x0: &[f32; 16] = x_h[base..base + 16].try_into().unwrap();
                let x1: &[f32; 16] = x_h[base + 32..base + 48].try_into().unwrap();
                let x2: &[f32; 16] = x_h[base + 64..base + 80].try_into().unwrap();
                let x3: &[f32; 16] = x_h[base + 96..base + 112].try_into().unwrap();

                let s0 = (sc_h[is] as i8) as f32;
                let s2 = (sc_h[is + 2] as i8) as f32;
                let s4 = (sc_h[is + 4] as i8) as f32;
                let s6 = (sc_h[is + 6] as i8) as f32;

                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut acc2 = 0.0f32;
                let mut acc3 = 0.0f32;

                for l in 0..16 {
                    let ql0 = ql_lo[l];
                    let ql32 = ql_hi[l];
                    let qhb = qh_s[l];

                    let q1 = (((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) as i8 - 32) as f32;
                    let q2 = (((ql32 & 0x0F) | (((qhb >> 2) & 3) << 4)) as i8 - 32) as f32;
                    let q3 = (((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) as i8 - 32) as f32;
                    let q4 = (((ql32 >> 4) | (((qhb >> 6) & 3) << 4)) as i8 - 32) as f32;

                    acc0 += q1 * x0[l];
                    acc1 += q2 * x1[l];
                    acc2 += q3 * x2[l];
                    acc3 += q4 * x3[l];
                }

                sb_acc += s0 * acc0 + s2 * acc1 + s4 * acc2 + s6 * acc3;
            }
        }
        total += d * sb_acc;
    }
    total
}

#[inline]
fn unpack_scale_min(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

#[derive(Copy, Clone)]
enum BiasAccessor<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
}

impl<'a> BiasAccessor<'a> {
    fn from_raw(raw: &'a [u8], dtype: DType) -> KernelResult<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32(bytemuck::cast_slice(raw))),
            DType::F16 => Ok(Self::F16(bytemuck::cast_slice(raw))),
            _ => Err(KernelError::InvalidDimension("Bias must be F32 or F16")),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> f32 {
        match self {
            Self::F32(s) => s[idx],
            Self::F16(s) => f16_bits_to_f32(s[idx].to_bits()),
        }
    }
}
