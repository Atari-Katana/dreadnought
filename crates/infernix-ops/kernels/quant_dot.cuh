// Header-free NVRTC vectorized quantized dot-product & tile-decode helpers.
// Included via Rust concat! into linear_block.cu, linear_fused.cu, linear_quant_tc.cu, mixer_proj.cu.

#ifndef INFERNIX_QUANT_DOT_CUH
#define INFERNIX_QUANT_DOT_CUH

struct __align__(8) QVec64 {
    u32 x;
    u32 y;
};

struct __align__(16) QVec128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ float dot_e2m1_u32_bf16x4(
    u32 w4,
    u32 bx0,
    u32 bx1,
    u32 bx2,
    u32 bx3
) {
    // Two independent FMA chains avoid the 4-cycle FMA latency stall across 8 nibbles.
    float s0 = e2m1_2x_f32(w4 & 0x0Fu) * bf16_lo_to_f32(bx0);
    float s1 = e2m1_2x_f32((w4 >> 4) & 0x0Fu) * bf16_hi_to_f32(bx0);
    s0 = fmaf(e2m1_2x_f32((w4 >> 8) & 0x0Fu), bf16_lo_to_f32(bx1), s0);
    s1 = fmaf(e2m1_2x_f32((w4 >> 12) & 0x0Fu), bf16_hi_to_f32(bx1), s1);
    s0 = fmaf(e2m1_2x_f32((w4 >> 16) & 0x0Fu), bf16_lo_to_f32(bx2), s0);
    s1 = fmaf(e2m1_2x_f32((w4 >> 20) & 0x0Fu), bf16_hi_to_f32(bx2), s1);
    s0 = fmaf(e2m1_2x_f32((w4 >> 24) & 0x0Fu), bf16_lo_to_f32(bx3), s0);
    s1 = fmaf(e2m1_2x_f32(w4 >> 28), bf16_hi_to_f32(bx3), s1);
    return s0 + s1;
}

__device__ __forceinline__ QVec128 decode_e2m1_u32_to_bf16x8(u32 w4, float s_half) {
    QVec128 out;
    out.w0 = f32x2_to_bf16x2(
        e2m1_2x_f32(w4 & 0x0Fu) * s_half,
        e2m1_2x_f32((w4 >> 4) & 0x0Fu) * s_half
    );
    out.w1 = f32x2_to_bf16x2(
        e2m1_2x_f32((w4 >> 8) & 0x0Fu) * s_half,
        e2m1_2x_f32((w4 >> 12) & 0x0Fu) * s_half
    );
    out.w2 = f32x2_to_bf16x2(
        e2m1_2x_f32((w4 >> 16) & 0x0Fu) * s_half,
        e2m1_2x_f32((w4 >> 20) & 0x0Fu) * s_half
    );
    out.w3 = f32x2_to_bf16x2(
        e2m1_2x_f32((w4 >> 24) & 0x0Fu) * s_half,
        e2m1_2x_f32(w4 >> 28) * s_half
    );
    return out;
}

__device__ __forceinline__ float dot_e4m3_u32_bf16x2(u32 w4, u32 bx0, u32 bx1) {
    float s0 = e4m3fn_to_f32((u8)(w4 & 0xFFu)) * bf16_lo_to_f32(bx0);
    float s1 = e4m3fn_to_f32((u8)((w4 >> 8) & 0xFFu)) * bf16_hi_to_f32(bx0);
    s0 = fmaf(e4m3fn_to_f32((u8)((w4 >> 16) & 0xFFu)), bf16_lo_to_f32(bx1), s0);
    s1 = fmaf(e4m3fn_to_f32((u8)(w4 >> 24)), bf16_hi_to_f32(bx1), s1);
    return s0 + s1;
}

__device__ __forceinline__ QVec128 decode_e4m3_qvec64_to_bf16x8(QVec64 q, float scale) {
    QVec128 out;
    out.w0 = f32x2_to_bf16x2(
        e4m3fn_to_f32((u8)(q.x & 0xFFu)) * scale,
        e4m3fn_to_f32((u8)((q.x >> 8) & 0xFFu)) * scale
    );
    out.w1 = f32x2_to_bf16x2(
        e4m3fn_to_f32((u8)((q.x >> 16) & 0xFFu)) * scale,
        e4m3fn_to_f32((u8)(q.x >> 24)) * scale
    );
    out.w2 = f32x2_to_bf16x2(
        e4m3fn_to_f32((u8)(q.y & 0xFFu)) * scale,
        e4m3fn_to_f32((u8)((q.y >> 8) & 0xFFu)) * scale
    );
    out.w3 = f32x2_to_bf16x2(
        e4m3fn_to_f32((u8)((q.y >> 16) & 0xFFu)) * scale,
        e4m3fn_to_f32((u8)(q.y >> 24)) * scale
    );
    return out;
}

__device__ __forceinline__ float dot_bf16_vec4_warp(
    const u16* __restrict__ x_row,
    const u16* __restrict__ w_row,
    u32 k_cols,
    u32 lane
) {
    float acc = 0.0f;
    if (((k_cols & 7u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)w_row & 15u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec128* wv = (const QVec128*)w_row;
        u32 nvec = k_cols >> 3;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (u32 i = lane; i < nvec; i += 32u) {
            QVec128 a = xv[i];
            QVec128 b = wv[i];
            acc0 = fmaf(bf16_lo_to_f32(a.w0), bf16_lo_to_f32(b.w0), acc0);
            acc1 = fmaf(bf16_hi_to_f32(a.w0), bf16_hi_to_f32(b.w0), acc1);
            acc0 = fmaf(bf16_lo_to_f32(a.w1), bf16_lo_to_f32(b.w1), acc0);
            acc1 = fmaf(bf16_hi_to_f32(a.w1), bf16_hi_to_f32(b.w1), acc1);
            acc0 = fmaf(bf16_lo_to_f32(a.w2), bf16_lo_to_f32(b.w2), acc0);
            acc1 = fmaf(bf16_hi_to_f32(a.w2), bf16_hi_to_f32(b.w2), acc1);
            acc0 = fmaf(bf16_lo_to_f32(a.w3), bf16_lo_to_f32(b.w3), acc0);
            acc1 = fmaf(bf16_hi_to_f32(a.w3), bf16_hi_to_f32(b.w3), acc1);
        }
        acc = acc0 + acc1;
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            acc = fmaf(bf16_to_f32(x_row[c]), bf16_to_f32(w_row[c]), acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_fp8_row_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w_base,
    u32 n,
    u32 k_cols,
    u64 scale_offset,
    int scale_is_f32,
    u32 lane
) {
    const u8* c_row = w_base + (u64)n * (u64)k_cols;
    float scale = (scale_is_f32 != 0)
        ? ((const float*)(w_base + scale_offset))[n]
        : bf16_to_f32(((const u16*)(w_base + scale_offset))[n]);
    float acc = 0.0f;
    if (((k_cols & 7u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)c_row & 7u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec64* wv = (const QVec64*)c_row;
        u32 nvec = k_cols >> 3;
        for (u32 i = lane; i < nvec; i += 32u) {
            QVec128 xq = xv[i];
            QVec64 wq = wv[i];
            acc += dot_e4m3_u32_bf16x2(wq.x, xq.w0, xq.w1);
            acc += dot_e4m3_u32_bf16x2(wq.y, xq.w2, xq.w3);
        }
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            acc = fmaf(bf16_to_f32(x_row[c]), e4m3fn_to_f32(c_row[c]), acc);
        }
    }
    return warp_reduce_sum(acc) * scale;
}

__device__ __forceinline__ float dot_fp8_g32_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w_base,
    u32 n,
    u32 k_cols,
    u64 scale_offset,
    u32 lane
) {
    const u8* c_row = w_base + (u64)n * (u64)k_cols;
    const u8* scales = w_base + scale_offset;
    u32 groups = k_cols >> 5;
    u64 tile_base = (u64)(n >> 4) * (u64)groups * 16ull + (u64)(n & 15u);
    float acc = 0.0f;
    if (((k_cols & 31u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)c_row & 7u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec64* wv = (const QVec64*)c_row;
        for (u32 g = lane; g < groups; g += 32u) {
            float sc = ue8m0_to_f32(scales[tile_base + (u64)g * 16ull]);
            u32 b = g * 4u;
            float g_dot = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                QVec128 xq = xv[b + j];
                QVec64 wq = wv[b + j];
                g_dot += dot_e4m3_u32_bf16x2(wq.x, xq.w0, xq.w1);
                g_dot += dot_e4m3_u32_bf16x2(wq.y, xq.w2, xq.w3);
            }
            acc = fmaf(g_dot, sc, acc);
        }
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            u32 g = c >> 5;
            float w = e4m3fn_to_f32(c_row[c]) * ue8m0_to_f32(scales[tile_base + (u64)g * 16ull]);
            acc = fmaf(bf16_to_f32(x_row[c]), w, acc);
        }
    }
    return warp_reduce_sum(acc);
}

#endif
