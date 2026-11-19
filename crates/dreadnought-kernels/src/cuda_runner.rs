use crate::error::{KernelError, KernelResult};
use crate::model_runner::{KvWriteMode, LogitsMode, ModelWeights};
use crate::transformer::TransformerArchConfig;
use cudarc::driver::{
    CudaDevice, CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, DeviceSlice, LaunchAsync,
    LaunchConfig,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use dreadnought_core::{DType, PageId};
use std::sync::Arc;

const CUDA_MODULE_NAME: &str = "dreadnought_transformer_cuda_v4";

const CUDA_KERNEL_NAMES: &[&str] = &[
    "dn_gather_embed_f32",
    "dn_rmsnorm_f32",
    "dn_residual_rmsnorm_f32",
    "dn_quant_linear_q4_k",
    "dn_quant_linear_q4_k_batched8",
    "dn_q4_k_qkv_fused",
    "dn_q4_k_qkv_fused_batched8",
    "dn_q4_k_gate_up_swiglu",
    "dn_q4_k_gate_up_swiglu_batched8",
    "dn_quant_linear_q6_k",
    "dn_quant_linear_q8_0",
    "dn_quant_linear_f16",
    "dn_quant_linear_f32",
    "dn_rope_in_place_f32",
    "dn_rope_qk_in_place_f32",
    "dn_commit_kv_f32",
    "dn_paged_tree_attn_f32",
    "dn_fused_swiglu_f32",
    "dn_residual_add_f32",
];

const DREADNOUGHT_CUDA_TRANSFORMER_SRC: &str = r#"
__device__ __forceinline__ float dn_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short dn_read_u16_le(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ float dn_warp_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ void dn_unpack_q4k_scale_min(
    int is,
    const unsigned char* scales,
    unsigned char* sc,
    unsigned char* m
) {
    if (is < 4) {
        *sc = scales[is] & 63;
        *m = scales[is + 4] & 63;
    } else {
        *sc = (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4);
        *m = (scales[is + 4] >> 4) | ((scales[is] >> 6) << 4);
    }
}

__device__ __forceinline__ float dn_read_bias(
    const unsigned char* bias_ptr,
    int bias_dtype,
    int row
) {
    if (bias_ptr == 0 || bias_dtype < 0) return 0.0f;
    if (bias_dtype == 0) {
        return ((const float*)bias_ptr)[row];
    } else {
        return dn_f16_to_f32(((const unsigned short*)bias_ptr)[row]);
    }
}

// Vectorized Q4_K super-block dot: 32 lanes read all 128B of qs in ONE coalesced uint32_t load
// and all 256 floats of x in TWO coalesced float4 (LDG.128) loads, with zero j-loop!
__device__ __forceinline__ float dn_q4k_dot_row_warp(
    const unsigned char* __restrict__ w_row,
    const float* __restrict__ x_row,
    int num_blocks,
    int lane
) {
    int j = lane >> 3;       // 0..3 (which 64-elem chunk)
    int sub4 = lane & 7;     // 0..7 (which float4 inside the 32-elem half-chunk)
    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + b * 144;
        float d = 0.0f, dmin = 0.0f;
        float sc_f = 0.0f, m_f = 0.0f;
        if (lane == 0) {
            d = dn_f16_to_f32(dn_read_u16_le(blk));
            dmin = dn_f16_to_f32(dn_read_u16_le(blk + 2));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        dmin = __shfl_sync(0xffffffffu, dmin, 0);
        if (lane < 8) {
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(lane, blk + 4, &sc, &m);
            sc_f = d * (float)sc;
            m_f = dmin * (float)m;
        }
        float d_lo = __shfl_sync(0xffffffffu, sc_f, j * 2);
        float m_lo = __shfl_sync(0xffffffffu, m_f, j * 2);
        float d_hi = __shfl_sync(0xffffffffu, sc_f, j * 2 + 1);
        float m_hi = __shfl_sync(0xffffffffu, m_f, j * 2 + 1);

        unsigned int q4 = ((const unsigned int*)(blk + 16))[lane];
        const float* xchunk = x_row + b * 256 + j * 64;
        float4 xl = ((const float4*)xchunk)[sub4];
        float4 xh = ((const float4*)(xchunk + 32))[sub4];

        float dot_lo = (float)(q4 & 0x0Fu) * xl.x
                     + (float)((q4 >> 8) & 0x0Fu) * xl.y
                     + (float)((q4 >> 16) & 0x0Fu) * xl.z
                     + (float)((q4 >> 24) & 0x0Fu) * xl.w;
        float sum_lo = xl.x + xl.y + xl.z + xl.w;

        float dot_hi = (float)((q4 >> 4) & 0x0Fu) * xh.x
                     + (float)((q4 >> 12) & 0x0Fu) * xh.y
                     + (float)((q4 >> 20) & 0x0Fu) * xh.z
                     + (float)((q4 >> 28) & 0x0Fu) * xh.w;
        float sum_hi = xh.x + xh.y + xh.z + xh.w;

        acc += (d_lo * dot_lo - m_lo * sum_lo) + (d_hi * dot_hi - m_hi * sum_hi);
    }
    return dn_warp_sum(acc);
}

// dtype codes: 0=F32, 1=F16, 2=Q8_0, 3=Q4_K, 4=Q6_K
extern "C" __global__ void dn_gather_embed_f32(
    const unsigned char* __restrict__ w_ptr,
    int dtype,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ out_hidden,
    int num_tokens,
    int hidden_size
) {
    int tok_idx = blockIdx.x;
    if (tok_idx >= num_tokens) return;
    unsigned int tok = token_ids[tok_idx];
    float* dst = out_hidden + (size_t)tok_idx * hidden_size;

    if (dtype == 0) {
        const float* row = (const float*)w_ptr + (size_t)tok * hidden_size;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            dst[i] = row[i];
        }
    } else if (dtype == 1) {
        const unsigned short* row = (const unsigned short*)w_ptr + (size_t)tok * hidden_size;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            dst[i] = dn_f16_to_f32(row[i]);
        }
    } else if (dtype == 2) {
        int nblocks = hidden_size / 32;
        const unsigned char* row = w_ptr + (size_t)tok * nblocks * 34;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            int b = i >> 5;
            int off = i & 31;
            const unsigned char* blk = row + b * 34;
            float d = dn_f16_to_f32(dn_read_u16_le(blk));
            dst[i] = d * (float)((signed char)blk[2 + off]);
        }
    } else if (dtype == 3) {
        int nblocks = hidden_size / 256;
        const unsigned char* row = w_ptr + (size_t)tok * nblocks * 144;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            int b = i >> 8;
            int rem = i & 255;
            int chunk = rem >> 6;
            int sub = (rem >> 5) & 1;
            int l = rem & 31;
            const unsigned char* blk = row + b * 144;
            float d = dn_f16_to_f32(dn_read_u16_le(blk));
            float dmin = dn_f16_to_f32(dn_read_u16_le(blk + 2));
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(chunk * 2 + sub, blk + 4, &sc, &m);
            unsigned char qbyte = blk[16 + chunk * 32 + l];
            unsigned char q = (sub == 0) ? (qbyte & 0x0F) : (qbyte >> 4);
            dst[i] = (d * (float)sc) * (float)q - (dmin * (float)m);
        }
    } else if (dtype == 4) {
        int nblocks = hidden_size / 256;
        const unsigned char* row = w_ptr + (size_t)tok * nblocks * 210;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            int b = i >> 8;
            int rem = i & 255;
            int half_idx = rem >> 7;
            int hrem = rem & 127;
            int quad = hrem >> 5;
            int l = hrem & 31;
            const unsigned char* blk = row + b * 210;
            const unsigned char* ql = blk + half_idx * 64;
            const unsigned char* qh = blk + 128 + half_idx * 32;
            const unsigned char* sc = blk + 192 + half_idx * 8;
            float d = dn_f16_to_f32(dn_read_u16_le(blk + 208));
            int is = l >> 4;
            int qval = 0;
            int sidx = 0;
            if (quad == 0) {
                qval = (int)((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) - 32;
                sidx = is;
            } else if (quad == 1) {
                qval = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) - 32;
                sidx = is + 2;
            } else if (quad == 2) {
                qval = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) - 32;
                sidx = is + 4;
            } else {
                qval = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) - 32;
                sidx = is + 6;
            }
            dst[i] = d * (float)((signed char)sc[sidx]) * (float)qval;
        }
    }
}

extern "C" __global__ void dn_rmsnorm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_ptr,
    int w_dtype,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    float eps
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const float* x_row = x + (size_t)tok * hidden_size;
    float* o_row = out + (size_t)tok * hidden_size;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = x_row[i];
        ss += v * v;
    }
    ss = dn_warp_sum(ss);
    __shared__ float smem[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = dn_warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    if (w_dtype == 0) {
        const float* w = (const float*)w_ptr;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            o_row[i] = x_row[i] * inv_rms * w[i];
        }
    } else {
        const unsigned short* w = (const unsigned short*)w_ptr;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            o_row[i] = x_row[i] * inv_rms * dn_f16_to_f32(w[i]);
        }
    }
}

extern "C" __global__ void dn_residual_rmsnorm_f32(
    float* __restrict__ hidden,
    const float* __restrict__ delta,
    const unsigned char* __restrict__ w_ptr,
    int w_dtype,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    float eps
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    float* h_row = hidden + (size_t)tok * hidden_size;
    const float* d_row = delta + (size_t)tok * hidden_size;
    float* o_row = out + (size_t)tok * hidden_size;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = h_row[i] + d_row[i];
        h_row[i] = v;
        ss += v * v;
    }
    ss = dn_warp_sum(ss);
    __shared__ float smem[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = dn_warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)hidden_size + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    if (w_dtype == 0) {
        const float* w = (const float*)w_ptr;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            o_row[i] = h_row[i] * inv_rms * w[i];
        }
    } else {
        const unsigned short* w = (const unsigned short*)w_ptr;
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            o_row[i] = h_row[i] * inv_rms * dn_f16_to_f32(w[i]);
        }
    }
}

extern "C" __global__ void dn_quant_linear_q4_k(
    const unsigned char* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_features || tok >= num_tokens) return;

    int num_blocks = in_features / 256;
    const unsigned char* w_row = w_ptr + (size_t)row * num_blocks * 144;
    const float* x_row = x + (size_t)tok * in_features;
    float sum = dn_q4k_dot_row_warp(w_row, x_row, num_blocks, lane);
    if (lane == 0) {
        out[(size_t)tok * out_features + row] = sum + dn_read_bias(bias_ptr, bias_dtype, row);
    }
}

// Vectorized uint32_t + float4 Batched Q4_K GEMM (TM = 8, zero __syncthreads stalls!)
extern "C" __global__ void dn_quant_linear_q4_k_batched8(
    const unsigned char* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok_base = blockIdx.y * 8;
    if (row >= out_features || tok_base >= num_tokens) return;
    int n_toks = num_tokens - tok_base;
    if (n_toks > 8) n_toks = 8;

    int j = lane >> 3;
    int sub4 = lane & 7;
    int num_blocks = in_features / 256;
    const unsigned char* w_row = w_ptr + (size_t)row * num_blocks * 144;
    const float* x_base = x + (size_t)tok_base * in_features;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + b * 144;
        float d = 0.0f, dmin = 0.0f, sc_f = 0.0f, m_f = 0.0f;
        if (lane == 0) {
            d = dn_f16_to_f32(dn_read_u16_le(blk));
            dmin = dn_f16_to_f32(dn_read_u16_le(blk + 2));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        dmin = __shfl_sync(0xffffffffu, dmin, 0);
        if (lane < 8) {
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(lane, blk + 4, &sc, &m);
            sc_f = d * (float)sc;
            m_f = dmin * (float)m;
        }
        float d_lo = __shfl_sync(0xffffffffu, sc_f, j * 2);
        float m_lo = __shfl_sync(0xffffffffu, m_f, j * 2);
        float d_hi = __shfl_sync(0xffffffffu, sc_f, j * 2 + 1);
        float m_hi = __shfl_sync(0xffffffffu, m_f, j * 2 + 1);

        unsigned int q4 = ((const unsigned int*)(blk + 16))[lane];
        float wl0 = d_lo * (float)(q4 & 0x0Fu) - m_lo;
        float wl1 = d_lo * (float)((q4 >> 8) & 0x0Fu) - m_lo;
        float wl2 = d_lo * (float)((q4 >> 16) & 0x0Fu) - m_lo;
        float wl3 = d_lo * (float)((q4 >> 24) & 0x0Fu) - m_lo;
        float wh0 = d_hi * (float)((q4 >> 4) & 0x0Fu) - m_hi;
        float wh1 = d_hi * (float)((q4 >> 12) & 0x0Fu) - m_hi;
        float wh2 = d_hi * (float)((q4 >> 20) & 0x0Fu) - m_hi;
        float wh3 = d_hi * (float)((q4 >> 28) & 0x0Fu) - m_hi;

        int k_chunk = b * 256 + j * 64;
        if (n_toks == 8) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                acc[t] += wl0 * xl.x + wl1 * xl.y + wl2 * xl.z + wl3 * xl.w
                        + wh0 * xh.x + wh1 * xh.y + wh2 * xh.z + wh3 * xh.w;
            }
        } else {
            for (int t = 0; t < n_toks; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                acc[t] += wl0 * xl.x + wl1 * xl.y + wl2 * xl.z + wl3 * xl.w
                        + wh0 * xh.x + wh1 * xh.y + wh2 * xh.z + wh3 * xh.w;
            }
        }
    }
    float bias_v = (lane == 0) ? dn_read_bias(bias_ptr, bias_dtype, row) : 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < n_toks) {
            float sum = dn_warp_sum(acc[t]);
            if (lane == 0) {
                out[(size_t)(tok_base + t) * out_features + row] = sum + bias_v;
            }
        }
    }
}

// Fused Q + K + V Q4_K projection (single launch instead of 3!)
extern "C" __global__ void dn_q4_k_qkv_fused(
    const unsigned char* __restrict__ wq,
    const unsigned char* __restrict__ wk,
    const unsigned char* __restrict__ wv,
    const float* __restrict__ x,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int num_tokens,
    int q_dim,
    int kv_dim,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    int total_rows = q_dim + 2 * kv_dim;
    if (g_row >= total_rows || tok >= num_tokens) return;

    int num_blocks = in_features / 256;
    const unsigned char* w_row;
    float* dst_ptr;
    if (g_row < q_dim) {
        w_row = wq + (size_t)g_row * num_blocks * 144;
        dst_ptr = q_out + (size_t)tok * q_dim + g_row;
    } else if (g_row < q_dim + kv_dim) {
        int r = g_row - q_dim;
        w_row = wk + (size_t)r * num_blocks * 144;
        dst_ptr = k_out + (size_t)tok * kv_dim + r;
    } else {
        int r = g_row - q_dim - kv_dim;
        w_row = wv + (size_t)r * num_blocks * 144;
        dst_ptr = v_out + (size_t)tok * kv_dim + r;
    }
    const float* x_row = x + (size_t)tok * in_features;
    float sum = dn_q4k_dot_row_warp(w_row, x_row, num_blocks, lane);
    if (lane == 0) *dst_ptr = sum;
}

// Vectorized uint32_t + float4 Fused Q+K+V Q4_K (TM = 8, zero __syncthreads stalls!)
extern "C" __global__ void dn_q4_k_qkv_fused_batched8(
    const unsigned char* __restrict__ wq,
    const unsigned char* __restrict__ wk,
    const unsigned char* __restrict__ wv,
    const float* __restrict__ x,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int num_tokens,
    int q_dim,
    int kv_dim,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + warp_id;
    int tok_base = blockIdx.y * 8;
    int total_rows = q_dim + 2 * kv_dim;
    if (g_row >= total_rows || tok_base >= num_tokens) return;
    int n_toks = num_tokens - tok_base;
    if (n_toks > 8) n_toks = 8;

    int j = lane >> 3;
    int sub4 = lane & 7;
    int num_blocks = in_features / 256;
    const unsigned char* w_row;
    int which, local_r;
    if (g_row < q_dim) {
        which = 0; local_r = g_row;
        w_row = wq + (size_t)local_r * num_blocks * 144;
    } else if (g_row < q_dim + kv_dim) {
        which = 1; local_r = g_row - q_dim;
        w_row = wk + (size_t)local_r * num_blocks * 144;
    } else {
        which = 2; local_r = g_row - q_dim - kv_dim;
        w_row = wv + (size_t)local_r * num_blocks * 144;
    }
    const float* x_base = x + (size_t)tok_base * in_features;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + b * 144;
        float d = 0.0f, dmin = 0.0f, sc_f = 0.0f, m_f = 0.0f;
        if (lane == 0) {
            d = dn_f16_to_f32(dn_read_u16_le(blk));
            dmin = dn_f16_to_f32(dn_read_u16_le(blk + 2));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        dmin = __shfl_sync(0xffffffffu, dmin, 0);
        if (lane < 8) {
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(lane, blk + 4, &sc, &m);
            sc_f = d * (float)sc;
            m_f = dmin * (float)m;
        }
        float d_lo = __shfl_sync(0xffffffffu, sc_f, j * 2);
        float m_lo = __shfl_sync(0xffffffffu, m_f, j * 2);
        float d_hi = __shfl_sync(0xffffffffu, sc_f, j * 2 + 1);
        float m_hi = __shfl_sync(0xffffffffu, m_f, j * 2 + 1);

        unsigned int q4 = ((const unsigned int*)(blk + 16))[lane];
        float wl0 = d_lo * (float)(q4 & 0x0Fu) - m_lo;
        float wl1 = d_lo * (float)((q4 >> 8) & 0x0Fu) - m_lo;
        float wl2 = d_lo * (float)((q4 >> 16) & 0x0Fu) - m_lo;
        float wl3 = d_lo * (float)((q4 >> 24) & 0x0Fu) - m_lo;
        float wh0 = d_hi * (float)((q4 >> 4) & 0x0Fu) - m_hi;
        float wh1 = d_hi * (float)((q4 >> 12) & 0x0Fu) - m_hi;
        float wh2 = d_hi * (float)((q4 >> 20) & 0x0Fu) - m_hi;
        float wh3 = d_hi * (float)((q4 >> 28) & 0x0Fu) - m_hi;

        int k_chunk = b * 256 + j * 64;
        if (n_toks == 8) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                acc[t] += wl0 * xl.x + wl1 * xl.y + wl2 * xl.z + wl3 * xl.w
                        + wh0 * xh.x + wh1 * xh.y + wh2 * xh.z + wh3 * xh.w;
            }
        } else {
            for (int t = 0; t < n_toks; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                acc[t] += wl0 * xl.x + wl1 * xl.y + wl2 * xl.z + wl3 * xl.w
                        + wh0 * xh.x + wh1 * xh.y + wh2 * xh.z + wh3 * xh.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < n_toks) {
            float sum = dn_warp_sum(acc[t]);
            if (lane == 0) {
                if (which == 0) q_out[(size_t)(tok_base + t) * q_dim + local_r] = sum;
                else if (which == 1) k_out[(size_t)(tok_base + t) * kv_dim + local_r] = sum;
                else v_out[(size_t)(tok_base + t) * kv_dim + local_r] = sum;
            }
        }
    }
}

// Vectorized uint32_t + float4 Fused Gate + Up + SwiGLU Q4_K (decode)
extern "C" __global__ void dn_q4_k_gate_up_swiglu(
    const unsigned char* __restrict__ w_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_swiglu,
    int num_tokens,
    int inter_size,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= inter_size || tok >= num_tokens) return;

    int j = lane >> 3;
    int sub4 = lane & 7;
    int num_blocks = in_features / 256;
    const unsigned char* wg_row = w_gate + (size_t)row * num_blocks * 144;
    const unsigned char* wu_row = w_up + (size_t)row * num_blocks * 144;
    const float* x_row = x + (size_t)tok * in_features;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* bg = wg_row + b * 144;
        const unsigned char* bu = wu_row + b * 144;
        float dg = 0.0f, dming = 0.0f, scg = 0.0f, mg = 0.0f;
        float du = 0.0f, dminu = 0.0f, scu = 0.0f, mu = 0.0f;
        if (lane == 0) {
            dg = dn_f16_to_f32(dn_read_u16_le(bg));
            dming = dn_f16_to_f32(dn_read_u16_le(bg + 2));
            du = dn_f16_to_f32(dn_read_u16_le(bu));
            dminu = dn_f16_to_f32(dn_read_u16_le(bu + 2));
        }
        dg = __shfl_sync(0xffffffffu, dg, 0);
        dming = __shfl_sync(0xffffffffu, dming, 0);
        du = __shfl_sync(0xffffffffu, du, 0);
        dminu = __shfl_sync(0xffffffffu, dminu, 0);
        if (lane < 8) {
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(lane, bg + 4, &sc, &m);
            scg = dg * (float)sc; mg = dming * (float)m;
            dn_unpack_q4k_scale_min(lane, bu + 4, &sc, &m);
            scu = du * (float)sc; mu = dminu * (float)m;
        }
        float dg_lo = __shfl_sync(0xffffffffu, scg, j * 2);
        float mg_lo = __shfl_sync(0xffffffffu, mg, j * 2);
        float dg_hi = __shfl_sync(0xffffffffu, scg, j * 2 + 1);
        float mg_hi = __shfl_sync(0xffffffffu, mg, j * 2 + 1);
        float du_lo = __shfl_sync(0xffffffffu, scu, j * 2);
        float mu_lo = __shfl_sync(0xffffffffu, mu, j * 2);
        float du_hi = __shfl_sync(0xffffffffu, scu, j * 2 + 1);
        float mu_hi = __shfl_sync(0xffffffffu, mu, j * 2 + 1);

        unsigned int qg = ((const unsigned int*)(bg + 16))[lane];
        unsigned int qu = ((const unsigned int*)(bu + 16))[lane];
        const float* xchunk = x_row + b * 256 + j * 64;
        float4 xl = ((const float4*)xchunk)[sub4];
        float4 xh = ((const float4*)(xchunk + 32))[sub4];
        float sum_lo = xl.x + xl.y + xl.z + xl.w;
        float sum_hi = xh.x + xh.y + xh.z + xh.w;

        float dg_dot_lo = (float)(qg & 0x0Fu) * xl.x + (float)((qg >> 8) & 0x0Fu) * xl.y
                        + (float)((qg >> 16) & 0x0Fu) * xl.z + (float)((qg >> 24) & 0x0Fu) * xl.w;
        float dg_dot_hi = (float)((qg >> 4) & 0x0Fu) * xh.x + (float)((qg >> 12) & 0x0Fu) * xh.y
                        + (float)((qg >> 20) & 0x0Fu) * xh.z + (float)((qg >> 28) & 0x0Fu) * xh.w;
        acc_g += (dg_lo * dg_dot_lo - mg_lo * sum_lo) + (dg_hi * dg_dot_hi - mg_hi * sum_hi);

        float du_dot_lo = (float)(qu & 0x0Fu) * xl.x + (float)((qu >> 8) & 0x0Fu) * xl.y
                        + (float)((qu >> 16) & 0x0Fu) * xl.z + (float)((qu >> 24) & 0x0Fu) * xl.w;
        float du_dot_hi = (float)((qu >> 4) & 0x0Fu) * xh.x + (float)((qu >> 12) & 0x0Fu) * xh.y
                        + (float)((qu >> 20) & 0x0Fu) * xh.z + (float)((qu >> 28) & 0x0Fu) * xh.w;
        acc_u += (du_lo * du_dot_lo - mu_lo * sum_lo) + (du_hi * du_dot_hi - mu_hi * sum_hi);
    }
    acc_g = dn_warp_sum(acc_g);
    acc_u = dn_warp_sum(acc_u);
    if (lane == 0) {
        out_swiglu[(size_t)tok * inter_size + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// Vectorized uint32_t + float4 Fused Gate + Up + SwiGLU Q4_K (TM = 8, zero __syncthreads stalls!)
extern "C" __global__ void dn_q4_k_gate_up_swiglu_batched8(
    const unsigned char* __restrict__ w_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out_swiglu,
    int num_tokens,
    int inter_size,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok_base = blockIdx.y * 8;
    if (row >= inter_size || tok_base >= num_tokens) return;
    int n_toks = num_tokens - tok_base;
    if (n_toks > 8) n_toks = 8;

    int j = lane >> 3;
    int sub4 = lane & 7;
    int num_blocks = in_features / 256;
    const unsigned char* wg_row = w_gate + (size_t)row * num_blocks * 144;
    const unsigned char* wu_row = w_up + (size_t)row * num_blocks * 144;
    const float* x_base = x + (size_t)tok_base * in_features;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* bg = wg_row + b * 144;
        const unsigned char* bu = wu_row + b * 144;
        float dg = 0.0f, dming = 0.0f, scg = 0.0f, mg = 0.0f;
        float du = 0.0f, dminu = 0.0f, scu = 0.0f, mu = 0.0f;
        if (lane == 0) {
            dg = dn_f16_to_f32(dn_read_u16_le(bg));
            dming = dn_f16_to_f32(dn_read_u16_le(bg + 2));
            du = dn_f16_to_f32(dn_read_u16_le(bu));
            dminu = dn_f16_to_f32(dn_read_u16_le(bu + 2));
        }
        dg = __shfl_sync(0xffffffffu, dg, 0);
        dming = __shfl_sync(0xffffffffu, dming, 0);
        du = __shfl_sync(0xffffffffu, du, 0);
        dminu = __shfl_sync(0xffffffffu, dminu, 0);
        if (lane < 8) {
            unsigned char sc, m;
            dn_unpack_q4k_scale_min(lane, bg + 4, &sc, &m);
            scg = dg * (float)sc; mg = dming * (float)m;
            dn_unpack_q4k_scale_min(lane, bu + 4, &sc, &m);
            scu = du * (float)sc; mu = dminu * (float)m;
        }
        float dg_lo = __shfl_sync(0xffffffffu, scg, j * 2);
        float mg_lo = __shfl_sync(0xffffffffu, mg, j * 2);
        float dg_hi = __shfl_sync(0xffffffffu, scg, j * 2 + 1);
        float mg_hi = __shfl_sync(0xffffffffu, mg, j * 2 + 1);
        float du_lo = __shfl_sync(0xffffffffu, scu, j * 2);
        float mu_lo = __shfl_sync(0xffffffffu, mu, j * 2);
        float du_hi = __shfl_sync(0xffffffffu, scu, j * 2 + 1);
        float mu_hi = __shfl_sync(0xffffffffu, mu, j * 2 + 1);

        unsigned int qg = ((const unsigned int*)(bg + 16))[lane];
        unsigned int qu = ((const unsigned int*)(bu + 16))[lane];
        float wgl0 = dg_lo * (float)(qg & 0x0Fu) - mg_lo;
        float wgl1 = dg_lo * (float)((qg >> 8) & 0x0Fu) - mg_lo;
        float wgl2 = dg_lo * (float)((qg >> 16) & 0x0Fu) - mg_lo;
        float wgl3 = dg_lo * (float)((qg >> 24) & 0x0Fu) - mg_lo;
        float wgh0 = dg_hi * (float)((qg >> 4) & 0x0Fu) - mg_hi;
        float wgh1 = dg_hi * (float)((qg >> 12) & 0x0Fu) - mg_hi;
        float wgh2 = dg_hi * (float)((qg >> 20) & 0x0Fu) - mg_hi;
        float wgh3 = dg_hi * (float)((qg >> 28) & 0x0Fu) - mg_hi;

        float wul0 = du_lo * (float)(qu & 0x0Fu) - mu_lo;
        float wul1 = du_lo * (float)((qu >> 8) & 0x0Fu) - mu_lo;
        float wul2 = du_lo * (float)((qu >> 16) & 0x0Fu) - mu_lo;
        float wul3 = du_lo * (float)((qu >> 24) & 0x0Fu) - mu_lo;
        float wuh0 = du_hi * (float)((qu >> 4) & 0x0Fu) - mu_hi;
        float wuh1 = du_hi * (float)((qu >> 12) & 0x0Fu) - mu_hi;
        float wuh2 = du_hi * (float)((qu >> 20) & 0x0Fu) - mu_hi;
        float wuh3 = du_hi * (float)((qu >> 28) & 0x0Fu) - mu_hi;

        int k_chunk = b * 256 + j * 64;
        if (n_toks == 8) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                ag[t] += wgl0 * xl.x + wgl1 * xl.y + wgl2 * xl.z + wgl3 * xl.w
                       + wgh0 * xh.x + wgh1 * xh.y + wgh2 * xh.z + wgh3 * xh.w;
                au[t] += wul0 * xl.x + wul1 * xl.y + wul2 * xl.z + wul3 * xl.w
                       + wuh0 * xh.x + wuh1 * xh.y + wuh2 * xh.z + wuh3 * xh.w;
            }
        } else {
            for (int t = 0; t < n_toks; ++t) {
                const float* xc = x_base + (size_t)t * in_features + k_chunk;
                float4 xl = ((const float4*)xc)[sub4];
                float4 xh = ((const float4*)(xc + 32))[sub4];
                ag[t] += wgl0 * xl.x + wgl1 * xl.y + wgl2 * xl.z + wgl3 * xl.w
                       + wgh0 * xh.x + wgh1 * xh.y + wgh2 * xh.z + wgh3 * xh.w;
                au[t] += wul0 * xl.x + wul1 * xl.y + wul2 * xl.z + wul3 * xl.w
                       + wuh0 * xh.x + wuh1 * xh.y + wuh2 * xh.z + wuh3 * xh.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < n_toks) {
            float sg = dn_warp_sum(ag[t]);
            float su = dn_warp_sum(au[t]);
            if (lane == 0) {
                out_swiglu[(size_t)(tok_base + t) * inter_size + row] =
                    (sg / (1.0f + expf(-sg))) * su;
            }
        }
    }
}

extern "C" __global__ void dn_quant_linear_q6_k(
    const unsigned char* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_features || tok >= num_tokens) return;

    int num_blocks = in_features / 256;
    const unsigned char* w_row = w_ptr + (size_t)row * num_blocks * 210;
    const float* x_row = x + (size_t)tok * in_features;
    int is = lane >> 4;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + b * 210;
        float d = 0.0f;
        if (lane == 0) d = dn_f16_to_f32(dn_read_u16_le(blk + 208));
        d = __shfl_sync(0xffffffffu, d, 0);
        float blk_acc = 0.0f;
        #pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half) {
            const unsigned char* ql = blk + n_half * 64;
            const unsigned char* qh = blk + 128 + n_half * 32;
            const unsigned char* sc = blk + 192 + n_half * 8;
            const float* xh = x_row + b * 256 + n_half * 128;
            unsigned char qh_v = qh[lane];
            unsigned char ql0 = ql[lane];
            unsigned char ql1 = ql[lane + 32];
            int q1 = (int)((ql0 & 0x0F) | ((qh_v & 0x03) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qh_v >> 4) & 0x03) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qh_v >> 6) & 0x03) << 4)) - 32;
            blk_acc += (float)((signed char)sc[is])     * (float)q1 * xh[lane]
                     + (float)((signed char)sc[is + 2]) * (float)q2 * xh[lane + 32]
                     + (float)((signed char)sc[is + 4]) * (float)q3 * xh[lane + 64]
                     + (float)((signed char)sc[is + 6]) * (float)q4 * xh[lane + 96];
        }
        acc += d * blk_acc;
    }
    acc = dn_warp_sum(acc);
    if (lane == 0) {
        out[(size_t)tok * out_features + row] = acc + dn_read_bias(bias_ptr, bias_dtype, row);
    }
}

extern "C" __global__ void dn_quant_linear_q8_0(
    const unsigned char* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_features || tok >= num_tokens) return;

    int num_blocks = in_features / 32;
    const unsigned char* w_row = w_ptr + (size_t)row * num_blocks * 34;
    const float* x_row = x + (size_t)tok * in_features;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + b * 34;
        float d = 0.0f;
        if (lane == 0) d = dn_f16_to_f32(dn_read_u16_le(blk));
        d = __shfl_sync(0xffffffffu, d, 0);
        acc += d * (float)((signed char)blk[2 + lane]) * x_row[b * 32 + lane];
    }
    acc = dn_warp_sum(acc);
    if (lane == 0) {
        out[(size_t)tok * out_features + row] = acc + dn_read_bias(bias_ptr, bias_dtype, row);
    }
}

extern "C" __global__ void dn_quant_linear_f16(
    const unsigned short* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_features || tok >= num_tokens) return;

    const unsigned short* w_row = w_ptr + (size_t)row * in_features;
    const float* x_row = x + (size_t)tok * in_features;
    float acc = 0.0f;
    for (int k = lane; k < in_features; k += 32) {
        acc += dn_f16_to_f32(w_row[k]) * x_row[k];
    }
    acc = dn_warp_sum(acc);
    if (lane == 0) {
        out[(size_t)tok * out_features + row] = acc + dn_read_bias(bias_ptr, bias_dtype, row);
    }
}

extern "C" __global__ void dn_quant_linear_f32(
    const float* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ out,
    const unsigned char* __restrict__ bias_ptr,
    int bias_dtype,
    int num_tokens,
    int out_features,
    int in_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= out_features || tok >= num_tokens) return;

    const float* w_row = w_ptr + (size_t)row * in_features;
    const float* x_row = x + (size_t)tok * in_features;
    float acc = 0.0f;
    for (int k = lane; k < in_features; k += 32) {
        acc += w_row[k] * x_row[k];
    }
    acc = dn_warp_sum(acc);
    if (lane == 0) {
        out[(size_t)tok * out_features + row] = acc + dn_read_bias(bias_ptr, bias_dtype, row);
    }
}

extern "C" __global__ void dn_rope_in_place_f32(
    float* __restrict__ data,
    const unsigned int* __restrict__ positions,
    int num_tokens,
    int num_heads,
    int head_dim,
    float rope_theta
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int half = head_dim >> 1;
    if (tok >= num_tokens || h >= num_heads) return;
    float pos = (float)positions[tok];
    float* base = data + ((size_t)tok * num_heads + h) * head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -((2.0f * (float)i) / (float)head_dim));
        float s, c;
        sincosf(pos * inv_freq, &s, &c);
        float x0 = base[i];
        float x1 = base[i + half];
        base[i] = x0 * c - x1 * s;
        base[i + half] = x0 * s + x1 * c;
    }
}

// Fused Q+K RoPE in a single launch (grid_y = num_q_heads + num_kv_heads)
extern "C" __global__ void dn_rope_qk_in_place_f32(
    float* __restrict__ q_data,
    float* __restrict__ k_data,
    const unsigned int* __restrict__ positions,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float rope_theta
) {
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int half = head_dim >> 1;
    if (tok >= num_tokens || h >= num_q_heads + num_kv_heads) return;
    float pos = (float)positions[tok];
    float* base = (h < num_q_heads)
        ? (q_data + ((size_t)tok * num_q_heads + h) * head_dim)
        : (k_data + ((size_t)tok * num_kv_heads + (h - num_q_heads)) * head_dim);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -((2.0f * (float)i) / (float)head_dim));
        float s, c;
        sincosf(pos * inv_freq, &s, &c);
        float x0 = base[i];
        float x1 = base[i + half];
        base[i] = x0 * c - x1 * s;
        base[i + half] = x0 * s + x1 * c;
    }
}

extern "C" __global__ void dn_commit_kv_f32(
    float* __restrict__ kv_slab,
    const float* __restrict__ tree_k,
    const float* __restrict__ tree_v,
    const unsigned int* __restrict__ page_table,
    const unsigned short* __restrict__ accepted_nodes,
    int num_accepted,
    int verified_kv_len,
    int num_kv_heads,
    int head_dim,
    int tokens_per_page
) {
    int step = blockIdx.x;
    if (step >= num_accepted) return;
    int kv_dim = num_kv_heads * head_dim;
    int node_idx = (int)accepted_nodes[step];
    int abs_pos = verified_kv_len + step;
    int page_idx = abs_pos / tokens_per_page;
    int slot = abs_pos % tokens_per_page;
    unsigned int page_id = page_table[page_idx];
    size_t page_stride = (size_t)2 * tokens_per_page * kv_dim;
    size_t k_dst = (size_t)page_id * page_stride + (size_t)slot * kv_dim;
    size_t v_dst = (size_t)page_id * page_stride + (size_t)(tokens_per_page + slot) * kv_dim;
    const float* k_src = tree_k + (size_t)node_idx * kv_dim;
    const float* v_src = tree_v + (size_t)node_idx * kv_dim;
    for (int d = threadIdx.x; d < kv_dim; d += blockDim.x) {
        kv_slab[k_dst + d] = k_src[d];
        kv_slab[v_dst + d] = v_src[d];
    }
}

extern "C" __global__ void dn_paged_tree_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ kv_slab,
    const float* __restrict__ tree_k,
    const float* __restrict__ tree_v,
    const unsigned int* __restrict__ page_table,
    const unsigned int* __restrict__ page_indptr,
    const unsigned int* __restrict__ tree_indptr,
    const unsigned int* __restrict__ prefix_lens,
    const unsigned long long* __restrict__ tree_masks,
    float* __restrict__ out,
    int num_seqs,
    int total_nodes,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int tokens_per_page
) {
    int global_node = blockIdx.x;
    int qh = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (global_node >= total_nodes || qh >= num_q_heads) return;

    int seq = 0;
    while (seq + 1 < num_seqs && (int)tree_indptr[seq + 1] <= global_node) {
        seq++;
    }
    int tree_start = (int)tree_indptr[seq];
    int tree_end = (int)tree_indptr[seq + 1];
    int tree_count = tree_end - tree_start;
    int prefix_len = (int)prefix_lens[seq];
    int page_start = (int)page_indptr[seq];
    unsigned long long my_mask = tree_masks[global_node];

    int gqa_group = num_q_heads / num_kv_heads;
    int kvh = qh / gqa_group;
    int kv_dim = num_kv_heads * head_dim;
    size_t page_stride = (size_t)2 * tokens_per_page * kv_dim;
    float scale = rsqrtf((float)head_dim);

    const float* q_vec = q + ((size_t)global_node * num_q_heads + qh) * head_dim;
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_regs = (head_dim + 31) >> 5;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int d = lane + r * 32;
        q_reg[r] = (d < head_dim) ? q_vec[d] : 0.0f;
    }

    float m_i = -1e38f;
    float l_i = 0.0f;

    int num_prefix_pages = (prefix_len + tokens_per_page - 1) / tokens_per_page;
    for (int p = 0; p < num_prefix_pages; ++p) {
        unsigned int page_id = page_table[page_start + p];
        int rem = prefix_len - p * tokens_per_page;
        int slots = (rem < tokens_per_page) ? rem : tokens_per_page;
        size_t p_base = (size_t)page_id * page_stride;
        for (int s = 0; s < slots; ++s) {
            const float* k_vec = kv_slab + p_base + (size_t)s * kv_dim + (size_t)kvh * head_dim;
            const float* v_vec = kv_slab + p_base + (size_t)(tokens_per_page + s) * kv_dim + (size_t)kvh * head_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = lane + r * 32;
                if (d < head_dim) dot += q_reg[r] * k_vec[d];
            }
            dot = dn_warp_sum(dot);
            float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            if (score > m_i) {
                float alpha = expf(m_i - score);
                m_i = score;
                l_i = l_i * alpha + 1.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) acc[r] = acc[r] * alpha + v_vec[d];
                }
            } else {
                float prob = expf(score - m_i);
                l_i += prob;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) acc[r] += prob * v_vec[d];
                }
            }
        }
    }

    unsigned long long mask = my_mask;
    while (mask != 0ULL) {
        int local_j = __ffsll((long long)mask) - 1;
        mask &= (mask - 1ULL);
        if (local_j >= tree_count) break;
        int gj = tree_start + local_j;
        const float* k_vec = tree_k + ((size_t)gj * num_kv_heads + kvh) * head_dim;
        const float* v_vec = tree_v + ((size_t)gj * num_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) dot += q_reg[r] * k_vec[d];
        }
        dot = dn_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        if (score > m_i) {
            float alpha = expf(m_i - score);
            m_i = score;
            l_i = l_i * alpha + 1.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = lane + r * 32;
                if (d < head_dim) acc[r] = acc[r] * alpha + v_vec[d];
            }
        } else {
            float prob = expf(score - m_i);
            l_i += prob;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = lane + r * 32;
                if (d < head_dim) acc[r] += prob * v_vec[d];
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* out_vec = out + ((size_t)global_node * num_q_heads + qh) * head_dim;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) out_vec[d] = acc[r] * inv_l;
        }
    }
}

extern "C" __global__ void dn_fused_swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void dn_residual_add_f32(
    float* __restrict__ hidden,
    const float* __restrict__ delta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        hidden[i] += delta[i];
    }
}
"#;

fn dtype_to_code(dt: DType) -> KernelResult<i32> {
    match dt {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::Q8_0 => Ok(2),
        DType::Q4KM => Ok(3),
        DType::Q6K => Ok(4),
        _ => Err(KernelError::InvalidDimension(
            "Unsupported DType for CUDA transformer kernel",
        )),
    }
}

fn compile_transformer_ptx() -> KernelResult<cudarc::nvrtc::Ptx> {
    let opts_89 = CompileOptions {
        arch: Some("compute_89"),
        options: vec!["--use_fast_math".to_string()],
        ..Default::default()
    };
    compile_ptx_with_opts(DREADNOUGHT_CUDA_TRANSFORMER_SRC, opts_89)
        .or_else(|_| compile_ptx_with_opts(DREADNOUGHT_CUDA_TRANSFORMER_SRC, CompileOptions::default()))
        .map_err(KernelError::from)
}

struct CachedCudaKernels {
    gather_embed: CudaFunction,
    rmsnorm: CudaFunction,
    residual_rmsnorm: CudaFunction,
    linear_q4_k: CudaFunction,
    linear_q4_k_batched8: CudaFunction,
    q4_k_qkv_fused: CudaFunction,
    q4_k_qkv_fused_batched8: CudaFunction,
    q4_k_gate_up_swiglu: CudaFunction,
    q4_k_gate_up_swiglu_batched8: CudaFunction,
    linear_q6_k: CudaFunction,
    linear_q8_0: CudaFunction,
    linear_f16: CudaFunction,
    linear_f32: CudaFunction,
    rope_qk: CudaFunction,
    commit_kv: CudaFunction,
    paged_attn: CudaFunction,
    swiglu: CudaFunction,
    residual_add: CudaFunction,
}

impl CachedCudaKernels {
    fn resolve(dev: &Arc<CudaDevice>) -> KernelResult<Self> {
        let get = |name: &str| {
            dev.get_func(CUDA_MODULE_NAME, name)
                .ok_or_else(|| KernelError::InvalidDimension("Missing cached CUDA kernel"))
        };
        Ok(Self {
            gather_embed: get("dn_gather_embed_f32")?,
            rmsnorm: get("dn_rmsnorm_f32")?,
            residual_rmsnorm: get("dn_residual_rmsnorm_f32")?,
            linear_q4_k: get("dn_quant_linear_q4_k")?,
            linear_q4_k_batched8: get("dn_quant_linear_q4_k_batched8")?,
            q4_k_qkv_fused: get("dn_q4_k_qkv_fused")?,
            q4_k_qkv_fused_batched8: get("dn_q4_k_qkv_fused_batched8")?,
            q4_k_gate_up_swiglu: get("dn_q4_k_gate_up_swiglu")?,
            q4_k_gate_up_swiglu_batched8: get("dn_q4_k_gate_up_swiglu_batched8")?,
            linear_q6_k: get("dn_quant_linear_q6_k")?,
            linear_q8_0: get("dn_quant_linear_q8_0")?,
            linear_f16: get("dn_quant_linear_f16")?,
            linear_f32: get("dn_quant_linear_f32")?,
            rope_qk: get("dn_rope_qk_in_place_f32")?,
            commit_kv: get("dn_commit_kv_f32")?,
            paged_attn: get("dn_paged_tree_attn_f32")?,
            swiglu: get("dn_fused_swiglu_f32")?,
            residual_add: get("dn_residual_add_f32")?,
        })
    }
}

pub struct CudaTransformerState {
    dev: Arc<CudaDevice>,
    kernels: CachedCudaKernels,
    layer_kv_slabs: Vec<CudaSlice<f32>>,
    d_hidden: CudaSlice<f32>,
    d_norm: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_proj: CudaSlice<f32>,
    d_gate: CudaSlice<f32>,
    d_up: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
    d_pending_k: Vec<CudaSlice<f32>>,
    d_pending_v: Vec<CudaSlice<f32>>,
    d_tokens: CudaSlice<u32>,
    d_positions: CudaSlice<u32>,
    d_masks: CudaSlice<u64>,
    d_page_table: CudaSlice<u32>,
    d_page_indptr: CudaSlice<u32>,
    d_tree_indptr: CudaSlice<u32>,
    d_prefix_lens: CudaSlice<u32>,
    d_commit_pages: CudaSlice<u32>,
    d_commit_acc: CudaSlice<u16>,
    host_pages_u32: Vec<u32>,
    host_commit_pages_u32: Vec<u32>,
    host_commit_nodes_u16: Vec<u16>,
}

impl CudaTransformerState {
    pub fn new(
        dev: Arc<CudaDevice>,
        cfg: &TransformerArchConfig,
        vocab_size: usize,
        num_pages: usize,
        cap: usize,
    ) -> KernelResult<Self> {
        if !dev.has_func(CUDA_MODULE_NAME, "dn_q4_k_gate_up_swiglu_batched8") {
            let ptx = compile_transformer_ptx()?;
            dev.load_ptx(ptx, CUDA_MODULE_NAME, CUDA_KERNEL_NAMES)?;
        }
        let kernels = CachedCudaKernels::resolve(&dev)?;

        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let single_layer_slab_elems = num_pages * 2 * cfg.tokens_per_page * kv_dim;
        let mut layer_kv_slabs = Vec::with_capacity(cfg.num_layers);
        let mut d_pending_k = Vec::with_capacity(cfg.num_layers);
        let mut d_pending_v = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layer_kv_slabs.push(dev.alloc_zeros::<f32>(single_layer_slab_elems)?);
            d_pending_k.push(dev.alloc_zeros::<f32>(cap * kv_dim)?);
            d_pending_v.push(dev.alloc_zeros::<f32>(cap * kv_dim)?);
        }

        let max_pages_meta = num_pages.max(1024);
        let max_seqs_meta = 128usize;

        Ok(Self {
            d_hidden: dev.alloc_zeros::<f32>(cap * cfg.hidden_size)?,
            d_norm: dev.alloc_zeros::<f32>(cap * cfg.hidden_size)?,
            d_q: dev.alloc_zeros::<f32>(cap * cfg.num_q_heads * cfg.head_dim)?,
            d_k: dev.alloc_zeros::<f32>(cap * kv_dim)?,
            d_v: dev.alloc_zeros::<f32>(cap * kv_dim)?,
            d_attn_out: dev.alloc_zeros::<f32>(cap * cfg.num_q_heads * cfg.head_dim)?,
            d_proj: dev.alloc_zeros::<f32>(cap * cfg.hidden_size)?,
            d_gate: dev.alloc_zeros::<f32>(cap * cfg.intermediate_size)?,
            d_up: dev.alloc_zeros::<f32>(cap * cfg.intermediate_size)?,
            d_logits: dev.alloc_zeros::<f32>(cap * vocab_size)?,
            d_tokens: dev.alloc_zeros::<u32>(cap)?,
            d_positions: dev.alloc_zeros::<u32>(cap)?,
            d_masks: dev.alloc_zeros::<u64>(cap)?,
            d_page_table: dev.alloc_zeros::<u32>(max_pages_meta)?,
            d_page_indptr: dev.alloc_zeros::<u32>(max_seqs_meta + 1)?,
            d_tree_indptr: dev.alloc_zeros::<u32>(max_seqs_meta + 1)?,
            d_prefix_lens: dev.alloc_zeros::<u32>(max_seqs_meta)?,
            d_commit_pages: dev.alloc_zeros::<u32>(max_pages_meta)?,
            d_commit_acc: dev.alloc_zeros::<u16>(cap)?,
            host_pages_u32: Vec::with_capacity(256),
            host_commit_pages_u32: Vec::with_capacity(256),
            host_commit_nodes_u16: Vec::with_capacity(64),
            layer_kv_slabs,
            d_pending_k,
            d_pending_v,
            kernels,
            dev,
        })
    }

    #[inline]
    fn launch_linear(
        &self,
        w: &crate::weights::DeviceTensorBinding,
        x_ptr: u64,
        out_ptr: u64,
        bias: Option<&crate::weights::DeviceTensorBinding>,
        num_tokens: usize,
    ) -> KernelResult<()> {
        let out_features = w.shape.0[0];
        let in_features = w.shape.0[1];
        let (bias_ptr, bias_dtype) = match bias {
            Some(b) => (b.view.device_ptr, dtype_to_code(b.view.dtype)?),
            None => (0u64, -1i32),
        };
        let (f, grid_y) = match w.view.dtype {
            DType::Q4KM if num_tokens >= 4 => (
                self.kernels.linear_q4_k_batched8.clone(),
                num_tokens.div_ceil(8) as u32,
            ),
            DType::Q4KM => (self.kernels.linear_q4_k.clone(), num_tokens as u32),
            DType::Q6K => (self.kernels.linear_q6_k.clone(), num_tokens as u32),
            DType::Q8_0 => (self.kernels.linear_q8_0.clone(), num_tokens as u32),
            DType::F16 => (self.kernels.linear_f16.clone(), num_tokens as u32),
            DType::F32 => (self.kernels.linear_f32.clone(), num_tokens as u32),
            _ => {
                return Err(KernelError::InvalidDimension(
                    "Unsupported weight dtype in CUDA linear",
                ))
            }
        };
        let grid_x = out_features.div_ceil(4) as u32;
        unsafe {
            f.launch(
                LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                (
                    w.view.device_ptr,
                    x_ptr,
                    out_ptr,
                    bias_ptr,
                    bias_dtype,
                    num_tokens as i32,
                    out_features as i32,
                    in_features as i32,
                ),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu(
        &mut self,
        cfg: &TransformerArchConfig,
        weights: &ModelWeights,
        tokens: &[u32],
        positions: &[u32],
        tree_masks: &[u64],
        page_table: &[PageId],
        page_indptr: &[u32],
        tree_indptr: &[u32],
        prefix_lens: &[u32],
        logits_mode: LogitsMode,
        kv_write: KvWriteMode<'_>,
        out_logits_host: &mut Vec<f32>,
    ) -> KernelResult<()> {
        let num_tokens = tokens.len();
        if num_tokens == 0 {
            return Ok(());
        }
        self.dev.bind_to_thread()?;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let num_seqs = prefix_lens.len();
        let stream = *self.dev.cu_stream();

        if self.d_tokens.len() < num_tokens {
            self.d_tokens = self.dev.alloc_zeros::<u32>(num_tokens)?;
            self.d_positions = self.dev.alloc_zeros::<u32>(num_tokens)?;
            self.d_masks = self.dev.alloc_zeros::<u64>(num_tokens)?;
            self.d_commit_acc = self.dev.alloc_zeros::<u16>(num_tokens)?;
        }
        if self.d_page_table.len() < page_table.len() {
            self.d_page_table = self.dev.alloc_zeros::<u32>(page_table.len().max(256))?;
        }

        self.host_pages_u32.clear();
        self.host_pages_u32.extend(page_table.iter().map(|p| p.0));
        unsafe {
            cudarc::driver::result::memcpy_htod_async(*self.d_tokens.device_ptr_mut(), tokens, stream)?;
            cudarc::driver::result::memcpy_htod_async(*self.d_positions.device_ptr_mut(), positions, stream)?;
            cudarc::driver::result::memcpy_htod_async(*self.d_masks.device_ptr_mut(), tree_masks, stream)?;
            if !self.host_pages_u32.is_empty() {
                cudarc::driver::result::memcpy_htod_async(
                    *self.d_page_table.device_ptr_mut(),
                    &self.host_pages_u32,
                    stream,
                )?;
            }
            cudarc::driver::result::memcpy_htod_async(*self.d_page_indptr.device_ptr_mut(), page_indptr, stream)?;
            cudarc::driver::result::memcpy_htod_async(*self.d_tree_indptr.device_ptr_mut(), tree_indptr, stream)?;
            cudarc::driver::result::memcpy_htod_async(*self.d_prefix_lens.device_ptr_mut(), prefix_lens, stream)?;
        }

        let direct_commit_info = match &kv_write {
            KvWriteMode::DirectCommit {
                page_slice,
                prefix_kv_len,
                accepted,
            } => {
                if self.d_commit_pages.len() < page_slice.len() {
                    self.d_commit_pages = self.dev.alloc_zeros::<u32>(page_slice.len().max(256))?;
                }
                if self.d_commit_acc.len() < accepted.len() {
                    self.d_commit_acc = self.dev.alloc_zeros::<u16>(accepted.len().max(64))?;
                }
                self.host_commit_pages_u32.clear();
                self.host_commit_pages_u32.extend(page_slice.iter().map(|p| p.0));
                unsafe {
                    if !self.host_commit_pages_u32.is_empty() {
                        cudarc::driver::result::memcpy_htod_async(
                            *self.d_commit_pages.device_ptr_mut(),
                            &self.host_commit_pages_u32,
                            stream,
                        )?;
                    }
                    if !accepted.is_empty() {
                        cudarc::driver::result::memcpy_htod_async(
                            *self.d_commit_acc.device_ptr_mut(),
                            *accepted,
                            stream,
                        )?;
                    }
                }
                Some((*prefix_kv_len, accepted.len()))
            }
            KvWriteMode::SnapshotToPendingTree => None,
        };

        let hidden_ptr = *self.d_hidden.device_ptr();
        let norm_ptr = *self.d_norm.device_ptr();
        let q_ptr = *self.d_q.device_ptr();
        let k_ptr = *self.d_k.device_ptr();
        let v_ptr = *self.d_v.device_ptr();
        let attn_out_ptr = *self.d_attn_out.device_ptr();
        let proj_ptr = *self.d_proj.device_ptr();
        let gate_ptr = *self.d_gate.device_ptr();
        let up_ptr = *self.d_up.device_ptr();
        let d_tokens_ptr = *self.d_tokens.device_ptr();
        let d_positions_ptr = *self.d_positions.device_ptr();
        let d_masks_ptr = *self.d_masks.device_ptr();
        let d_page_table_ptr = *self.d_page_table.device_ptr();
        let d_page_indptr_ptr = *self.d_page_indptr.device_ptr();
        let d_tree_indptr_ptr = *self.d_tree_indptr.device_ptr();
        let d_prefix_lens_ptr = *self.d_prefix_lens.device_ptr();
        let d_commit_pages_ptr = *self.d_commit_pages.device_ptr();
        let d_commit_acc_ptr = *self.d_commit_acc.device_ptr();
        let half_dim = (cfg.head_dim / 2).min(256) as u32;

        // 1. Token embedding gather on GPU
        {
            let emb_dt = dtype_to_code(weights.token_embd.view.dtype)?;
            unsafe {
                self.kernels.gather_embed.clone().launch(
                    LaunchConfig {
                        grid_dim: (num_tokens as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        weights.token_embd.view.device_ptr,
                        emb_dt,
                        d_tokens_ptr,
                        hidden_ptr,
                        num_tokens as i32,
                        h as i32,
                    ),
                )?;
            }
        }

        // 2. Transformer layers (fused QKV, fused Q+K RoPE, fused Residual+RMSNorm, fused Gate+Up+SwiGLU!)
        for l in 0..cfg.num_layers {
            let layer = &weights.layers[l];

            // 2a. Layer 0 pre-attention RMSNorm (layers 1..N fused with prev FFN residual)
            if l == 0 {
                let w_dt = dtype_to_code(layer.attn_norm.view.dtype)?;
                unsafe {
                    self.kernels.rmsnorm.clone().launch(
                        LaunchConfig {
                            grid_dim: (num_tokens as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            hidden_ptr,
                            layer.attn_norm.view.device_ptr,
                            w_dt,
                            norm_ptr,
                            num_tokens as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                }
            }

            // 2b. Q, K, V projections (fused single launch for Q4_K without bias!)
            let can_fuse_qkv = layer.wq.view.dtype == DType::Q4KM
                && layer.wk.view.dtype == DType::Q4KM
                && layer.wv.view.dtype == DType::Q4KM
                && layer.bq.is_none()
                && layer.bk.is_none()
                && layer.bv.is_none();
            if can_fuse_qkv {
                let total_rows = q_dim + 2 * kv_dim;
                let grid_x = total_rows.div_ceil(4) as u32;
                let (f, grid_y) = if num_tokens >= 4 {
                    (
                        self.kernels.q4_k_qkv_fused_batched8.clone(),
                        num_tokens.div_ceil(8) as u32,
                    )
                } else {
                    (self.kernels.q4_k_qkv_fused.clone(), num_tokens as u32)
                };
                unsafe {
                    f.launch(
                        LaunchConfig {
                            grid_dim: (grid_x, grid_y, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            layer.wq.view.device_ptr,
                            layer.wk.view.device_ptr,
                            layer.wv.view.device_ptr,
                            norm_ptr,
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            num_tokens as i32,
                            q_dim as i32,
                            kv_dim as i32,
                            h as i32,
                        ),
                    )?;
                }
            } else {
                self.launch_linear(&layer.wq, norm_ptr, q_ptr, layer.bq.as_ref(), num_tokens)?;
                self.launch_linear(&layer.wk, norm_ptr, k_ptr, layer.bk.as_ref(), num_tokens)?;
                self.launch_linear(&layer.wv, norm_ptr, v_ptr, layer.bv.as_ref(), num_tokens)?;
            }

            // 2c. Fused Q + K RoPE in 1 launch
            unsafe {
                self.kernels.rope_qk.clone().launch(
                    LaunchConfig {
                        grid_dim: (
                            num_tokens as u32,
                            (cfg.num_q_heads + cfg.num_kv_heads) as u32,
                            1,
                        ),
                        block_dim: (half_dim, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        q_ptr,
                        k_ptr,
                        d_positions_ptr,
                        num_tokens as i32,
                        cfg.num_q_heads as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        cfg.rope_theta,
                    ),
                )?;
            }

            // 2d. Paged Tree Attention
            {
                let mut q_p = q_ptr;
                let mut slab_p = *self.layer_kv_slabs[l].device_ptr();
                let mut k_p = k_ptr;
                let mut v_p = v_ptr;
                let mut pt_p = d_page_table_ptr;
                let mut pi_p = d_page_indptr_ptr;
                let mut ti_p = d_tree_indptr_ptr;
                let mut pl_p = d_prefix_lens_ptr;
                let mut m_p = d_masks_ptr;
                let mut o_p = attn_out_ptr;
                let mut n_seqs_i = num_seqs as i32;
                let mut n_tok_i = num_tokens as i32;
                let mut n_qh_i = cfg.num_q_heads as i32;
                let mut n_kvh_i = cfg.num_kv_heads as i32;
                let mut h_dim_i = cfg.head_dim as i32;
                let mut tpp_i = cfg.tokens_per_page as i32;
                let mut params: [*mut std::ffi::c_void; 16] = [
                    (&mut q_p as *mut u64).cast(),
                    (&mut slab_p as *mut u64).cast(),
                    (&mut k_p as *mut u64).cast(),
                    (&mut v_p as *mut u64).cast(),
                    (&mut pt_p as *mut u64).cast(),
                    (&mut pi_p as *mut u64).cast(),
                    (&mut ti_p as *mut u64).cast(),
                    (&mut pl_p as *mut u64).cast(),
                    (&mut m_p as *mut u64).cast(),
                    (&mut o_p as *mut u64).cast(),
                    (&mut n_seqs_i as *mut i32).cast(),
                    (&mut n_tok_i as *mut i32).cast(),
                    (&mut n_qh_i as *mut i32).cast(),
                    (&mut n_kvh_i as *mut i32).cast(),
                    (&mut h_dim_i as *mut i32).cast(),
                    (&mut tpp_i as *mut i32).cast(),
                ];
                unsafe {
                    self.kernels.paged_attn.clone().launch(
                        LaunchConfig {
                            grid_dim: (num_tokens as u32, cfg.num_q_heads as u32, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        &mut params[..],
                    )?;
                }
            }

            // 2e. KV commit or snapshot on GPU
            if let Some((verified_len, n_acc)) = direct_commit_info {
                if n_acc > 0 {
                    let slab_ptr = *self.layer_kv_slabs[l].device_ptr_mut();
                    unsafe {
                        self.kernels.commit_kv.clone().launch(
                            LaunchConfig {
                                grid_dim: (n_acc as u32, 1, 1),
                                block_dim: (kv_dim.min(256) as u32, 1, 1),
                                shared_mem_bytes: 0,
                            },
                            (
                                slab_ptr,
                                k_ptr,
                                v_ptr,
                                d_commit_pages_ptr,
                                d_commit_acc_ptr,
                                n_acc as i32,
                                verified_len as i32,
                                cfg.num_kv_heads as i32,
                                cfg.head_dim as i32,
                                cfg.tokens_per_page as i32,
                            ),
                        )?;
                    }
                }
            } else {
                let bytes = num_tokens * kv_dim * std::mem::size_of::<f32>();
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        *self.d_pending_k[l].device_ptr_mut(),
                        k_ptr,
                        bytes,
                        stream,
                    )?;
                    cudarc::driver::result::memcpy_dtod_async(
                        *self.d_pending_v[l].device_ptr_mut(),
                        v_ptr,
                        bytes,
                        stream,
                    )?;
                }
            }

            // 2f. Output projection + FUSED (residual add + pre-FFN RMSNorm)
            self.launch_linear(&layer.wo, attn_out_ptr, proj_ptr, None, num_tokens)?;
            {
                let w_dt = dtype_to_code(layer.ffn_norm.view.dtype)?;
                unsafe {
                    self.kernels.residual_rmsnorm.clone().launch(
                        LaunchConfig {
                            grid_dim: (num_tokens as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            hidden_ptr,
                            proj_ptr,
                            layer.ffn_norm.view.device_ptr,
                            w_dt,
                            norm_ptr,
                            num_tokens as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                }
            }

            // 2g. Fused Gate + Up + SwiGLU (1 launch instead of 3!)
            if layer.w_gate.view.dtype == DType::Q4KM && layer.w_up.view.dtype == DType::Q4KM {
                let grid_x = cfg.intermediate_size.div_ceil(4) as u32;
                let (f, grid_y) = if num_tokens >= 4 {
                    (
                        self.kernels.q4_k_gate_up_swiglu_batched8.clone(),
                        num_tokens.div_ceil(8) as u32,
                    )
                } else {
                    (self.kernels.q4_k_gate_up_swiglu.clone(), num_tokens as u32)
                };
                unsafe {
                    f.launch(
                        LaunchConfig {
                            grid_dim: (grid_x, grid_y, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            layer.w_gate.view.device_ptr,
                            layer.w_up.view.device_ptr,
                            norm_ptr,
                            gate_ptr,
                            num_tokens as i32,
                            cfg.intermediate_size as i32,
                            h as i32,
                        ),
                    )?;
                }
            } else {
                self.launch_linear(&layer.w_gate, norm_ptr, gate_ptr, None, num_tokens)?;
                self.launch_linear(&layer.w_up, norm_ptr, up_ptr, None, num_tokens)?;
                let n = num_tokens * cfg.intermediate_size;
                unsafe {
                    self.kernels.swiglu.clone().launch(
                        LaunchConfig {
                            grid_dim: (n.div_ceil(256) as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (gate_ptr, up_ptr, n as i32),
                    )?;
                }
            }

            self.launch_linear(&layer.w_down, gate_ptr, proj_ptr, None, num_tokens)?;
            if l + 1 < cfg.num_layers {
                let next_norm = &weights.layers[l + 1].attn_norm;
                let w_dt = dtype_to_code(next_norm.view.dtype)?;
                unsafe {
                    self.kernels.residual_rmsnorm.clone().launch(
                        LaunchConfig {
                            grid_dim: (num_tokens as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            hidden_ptr,
                            proj_ptr,
                            next_norm.view.device_ptr,
                            w_dt,
                            norm_ptr,
                            num_tokens as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                }
            } else {
                let n = num_tokens * h;
                unsafe {
                    self.kernels.residual_add.clone().launch(
                        LaunchConfig {
                            grid_dim: (n.div_ceil(256) as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (hidden_ptr, proj_ptr, n as i32),
                    )?;
                }
            }
        }

        // 3. Final RMSNorm + lm_head + single D2H logits copy
        let logits_ptr = *self.d_logits.device_ptr();
        let out_norm_dt = dtype_to_code(weights.output_norm.view.dtype)?;
        match logits_mode {
            LogitsMode::None => {
                self.dev.synchronize()?;
            }
            LogitsMode::LastTokenOnly => {
                let last_hidden_ptr =
                    hidden_ptr + (((num_tokens - 1) * h * std::mem::size_of::<f32>()) as u64);
                unsafe {
                    self.kernels.rmsnorm.clone().launch(
                        LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            last_hidden_ptr,
                            weights.output_norm.view.device_ptr,
                            out_norm_dt,
                            norm_ptr,
                            1i32,
                            h as i32,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                }
                self.launch_linear(&weights.lm_head, norm_ptr, logits_ptr, None, 1)?;
                let v = weights.vocab_size;
                if out_logits_host.len() < v {
                    out_logits_host.resize(v, 0.0);
                }
                self.dev
                    .dtoh_sync_copy_into(&self.d_logits.slice(0..v), &mut out_logits_host[..v])?;
            }
            LogitsMode::AllTokens => {
                unsafe {
                    self.kernels.rmsnorm.clone().launch(
                        LaunchConfig {
                            grid_dim: (num_tokens as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        (
                            hidden_ptr,
                            weights.output_norm.view.device_ptr,
                            out_norm_dt,
                            norm_ptr,
                            num_tokens as i32,
                            h as i32,
                            cfg.rms_norm_eps,
                        ),
                    )?;
                }
                self.launch_linear(&weights.lm_head, norm_ptr, logits_ptr, None, num_tokens)?;
                let total = num_tokens * weights.vocab_size;
                if out_logits_host.len() < total {
                    out_logits_host.resize(total, 0.0);
                }
                self.dev.dtoh_sync_copy_into(
                    &self.d_logits.slice(0..total),
                    &mut out_logits_host[..total],
                )?;
            }
        }
        Ok(())
    }

    pub fn commit_pending_tree_kv_gpu(
        &mut self,
        cfg: &TransformerArchConfig,
        seq_pages: &[PageId],
        verified_kv_len: u32,
        seq_tree_offset: usize,
        accepted_tree_nodes: &[u16],
    ) -> KernelResult<()> {
        if accepted_tree_nodes.is_empty() {
            return Ok(());
        }
        self.dev.bind_to_thread()?;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let stream = *self.dev.cu_stream();
        if self.d_commit_pages.len() < seq_pages.len() {
            self.d_commit_pages = self.dev.alloc_zeros::<u32>(seq_pages.len().max(256))?;
        }
        if self.d_commit_acc.len() < accepted_tree_nodes.len() {
            self.d_commit_acc = self
                .dev
                .alloc_zeros::<u16>(accepted_tree_nodes.len().max(64))?;
        }
        self.host_commit_pages_u32.clear();
        self.host_commit_pages_u32
            .extend(seq_pages.iter().map(|p| p.0));
        self.host_commit_nodes_u16.clear();
        self.host_commit_nodes_u16.extend(
            accepted_tree_nodes
                .iter()
                .map(|&n| (seq_tree_offset + (n as usize)) as u16),
        );
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                *self.d_commit_pages.device_ptr_mut(),
                &self.host_commit_pages_u32,
                stream,
            )?;
            cudarc::driver::result::memcpy_htod_async(
                *self.d_commit_acc.device_ptr_mut(),
                &self.host_commit_nodes_u16,
                stream,
            )?;
        }
        let d_p_ptr = *self.d_commit_pages.device_ptr();
        let d_acc_ptr = *self.d_commit_acc.device_ptr();
        let n_acc = self.host_commit_nodes_u16.len();

        for l in 0..cfg.num_layers {
            let slab_ptr = *self.layer_kv_slabs[l].device_ptr_mut();
            let k_ptr = *self.d_pending_k[l].device_ptr();
            let v_ptr = *self.d_pending_v[l].device_ptr();
            unsafe {
                self.kernels.commit_kv.clone().launch(
                    LaunchConfig {
                        grid_dim: (n_acc as u32, 1, 1),
                        block_dim: (kv_dim.min(256) as u32, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    (
                        slab_ptr,
                        k_ptr,
                        v_ptr,
                        d_p_ptr,
                        d_acc_ptr,
                        n_acc as i32,
                        verified_kv_len as i32,
                        cfg.num_kv_heads as i32,
                        cfg.head_dim as i32,
                        cfg.tokens_per_page as i32,
                    ),
                )?;
            }
        }
        Ok(())
    }
}
