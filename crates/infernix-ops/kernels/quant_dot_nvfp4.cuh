// NVFP4 (BlockScale4x16 and BlockScale16) warp-level dot-product helpers.
// Requires `quant_dot.cuh` to be concatenated beforehand.
#ifndef INFERNIX_QUANT_DOT_NVFP4_CUH
#define INFERNIX_QUANT_DOT_NVFP4_CUH

__device__ __forceinline__ float dot_nvfp4_block_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w_base,
    u32 n,
    u32 k_cols,
    u64 scale_offset,
    u64 coeff_offset,
    int multiply_coeff,
    u32 lane
) {
    const u8* c_row = w_base + (u64)n * (u64)(k_cols >> 1);
    const u8* scales = w_base + scale_offset;
    float coeff = *((const float*)(w_base + coeff_offset));
    u32 inner = n & 127u;
    u32 tile_row_base = (n >> 7) * (k_cols / 64u);
    u32 inner_off = (inner & 31u) * 16u + (inner >> 5) * 4u;
    float acc = 0.0f;
    if (((k_cols & 31u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)c_row & 15u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec128* cw = (const QVec128*)c_row;
        u32 pairs = k_cols >> 5;
        for (u32 gp = lane; gp < pairs; gp += 32u) {
            u64 s_off = (u64)(tile_row_base + (gp >> 1)) * 512ull
                      + (u64)(inner_off + ((gp & 1u) << 1));
            u16 sc2 = *(const u16*)(scales + s_off);
            float sh0 = e4m3fn_to_f32((u8)(sc2 & 0xFFu)) * 0.5f;
            float sh1 = e4m3fn_to_f32((u8)(sc2 >> 8)) * 0.5f;
            QVec128 wq = cw[gp];
            QVec128 x0 = xv[gp * 4u];
            QVec128 x1 = xv[gp * 4u + 1u];
            float d0 = dot_e2m1_u32_bf16x4(wq.w0, x0.w0, x0.w1, x0.w2, x0.w3)
                     + dot_e2m1_u32_bf16x4(wq.w1, x1.w0, x1.w1, x1.w2, x1.w3);
            QVec128 x2 = xv[gp * 4u + 2u];
            QVec128 x3 = xv[gp * 4u + 3u];
            float d1 = dot_e2m1_u32_bf16x4(wq.w2, x2.w0, x2.w1, x2.w2, x2.w3)
                     + dot_e2m1_u32_bf16x4(wq.w3, x3.w0, x3.w1, x3.w2, x3.w3);
            acc = fmaf(d0, sh0, fmaf(d1, sh1, acc));
        }
    } else if (((k_cols & 15u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)c_row & 7u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec64* c_grp = (const QVec64*)c_row;
        u32 groups = k_cols >> 4;
        for (u32 g = lane; g < groups; g += 32u) {
            u64 s_off = (u64)(tile_row_base + (g >> 2)) * 512ull + (u64)(inner_off + (g & 3u));
            float s_half = e4m3fn_to_f32(scales[s_off]) * 0.5f;
            QVec64 wq = c_grp[g];
            QVec128 x0 = xv[g * 2u];
            QVec128 x1 = xv[g * 2u + 1u];
            float g_dot = dot_e2m1_u32_bf16x4(wq.x, x0.w0, x0.w1, x0.w2, x0.w3)
                        + dot_e2m1_u32_bf16x4(wq.y, x1.w0, x1.w1, x1.w2, x1.w3);
            acc = fmaf(g_dot, s_half, acc);
        }
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            u8 b = c_row[c >> 1];
            u32 nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 g = c >> 4;
            u64 s_off = (u64)(tile_row_base + (g >> 2)) * 512ull + (u64)(inner_off + (g & 3u));
            float w = e2m1_to_f32(nib) * e4m3fn_to_f32(scales[s_off]);
            acc = fmaf(bf16_to_f32(x_row[c]), w, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    return (multiply_coeff != 0) ? (acc * coeff) : (acc / coeff);
}

__device__ __forceinline__ void dot_nvfp4_block_pair_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w1_base,
    u32 n1,
    const u8* __restrict__ w2_base,
    u32 n2,
    u32 k_cols,
    u64 scale_offset,
    u64 coeff_offset,
    int multiply_coeff,
    u32 lane,
    float* __restrict__ out1,
    float* __restrict__ out2
) {
    const u8* c1_row = w1_base + (u64)n1 * (u64)(k_cols >> 1);
    const u8* c2_row = w2_base + (u64)n2 * (u64)(k_cols >> 1);
    const u8* s1 = w1_base + scale_offset;
    const u8* s2 = w2_base + scale_offset;
    float coeff1 = *((const float*)(w1_base + coeff_offset));
    float coeff2 = *((const float*)(w2_base + coeff_offset));
    u32 tiles_k = k_cols / 64u;
    u32 in1 = n1 & 127u;
    u32 base1 = (n1 >> 7) * tiles_k;
    u32 off1 = (in1 & 31u) * 16u + (in1 >> 5) * 4u;
    u32 in2 = n2 & 127u;
    u32 base2 = (n2 >> 7) * tiles_k;
    u32 off2 = (in2 & 31u) * 16u + (in2 >> 5) * 4u;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    if (((k_cols & 31u) == 0u) && (((u64)x_row & 15u) == 0u) &&
        (((u64)c1_row & 15u) == 0u) && (((u64)c2_row & 15u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec128* cw1 = (const QVec128*)c1_row;
        const QVec128* cw2 = (const QVec128*)c2_row;
        u32 pairs = k_cols >> 5;
        for (u32 gp = lane; gp < pairs; gp += 32u) {
            u32 tk = base1 + (gp >> 1);
            u64 soff1 = (u64)tk * 512ull + (u64)(off1 + ((gp & 1u) << 1));
            u64 soff2 = (u64)(base2 + (gp >> 1)) * 512ull + (u64)(off2 + ((gp & 1u) << 1));
            u16 sp1 = *(const u16*)(s1 + soff1);
            u16 sp2 = *(const u16*)(s2 + soff2);
            QVec128 wq1 = cw1[gp];
            QVec128 wq2 = cw2[gp];
            QVec128 x0 = xv[gp * 4u];
            QVec128 x1 = xv[gp * 4u + 1u];
            float d1a = dot_e2m1_u32_bf16x4(wq1.w0, x0.w0, x0.w1, x0.w2, x0.w3)
                      + dot_e2m1_u32_bf16x4(wq1.w1, x1.w0, x1.w1, x1.w2, x1.w3);
            float d2a = dot_e2m1_u32_bf16x4(wq2.w0, x0.w0, x0.w1, x0.w2, x0.w3)
                      + dot_e2m1_u32_bf16x4(wq2.w1, x1.w0, x1.w1, x1.w2, x1.w3);
            QVec128 x2 = xv[gp * 4u + 2u];
            QVec128 x3 = xv[gp * 4u + 3u];
            float d1b = dot_e2m1_u32_bf16x4(wq1.w2, x2.w0, x2.w1, x2.w2, x2.w3)
                      + dot_e2m1_u32_bf16x4(wq1.w3, x3.w0, x3.w1, x3.w2, x3.w3);
            float d2b = dot_e2m1_u32_bf16x4(wq2.w2, x2.w0, x2.w1, x2.w2, x2.w3)
                      + dot_e2m1_u32_bf16x4(wq2.w3, x3.w0, x3.w1, x3.w2, x3.w3);
            acc1 = fmaf(d1a, e4m3fn_to_f32((u8)(sp1 & 0xFFu)) * 0.5f,
                        fmaf(d1b, e4m3fn_to_f32((u8)(sp1 >> 8)) * 0.5f, acc1));
            acc2 = fmaf(d2a, e4m3fn_to_f32((u8)(sp2 & 0xFFu)) * 0.5f,
                        fmaf(d2b, e4m3fn_to_f32((u8)(sp2 >> 8)) * 0.5f, acc2));
        }
    } else if (((k_cols & 15u) == 0u) && (((u64)x_row & 15u) == 0u) &&
        (((u64)c1_row & 7u) == 0u) && (((u64)c2_row & 7u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        const QVec64* cg1 = (const QVec64*)c1_row;
        const QVec64* cg2 = (const QVec64*)c2_row;
        u32 groups = k_cols >> 4;
        for (u32 g = lane; g < groups; g += 32u) {
            u64 soff1 = (u64)(base1 + (g >> 2)) * 512ull + (u64)(off1 + (g & 3u));
            u64 soff2 = (u64)(base2 + (g >> 2)) * 512ull + (u64)(off2 + (g & 3u));
            float sh1 = e4m3fn_to_f32(s1[soff1]) * 0.5f;
            float sh2 = e4m3fn_to_f32(s2[soff2]) * 0.5f;
            QVec128 x0 = xv[g * 2u];
            QVec128 x1 = xv[g * 2u + 1u];
            QVec64 wq1 = cg1[g];
            QVec64 wq2 = cg2[g];
            float d1 = dot_e2m1_u32_bf16x4(wq1.x, x0.w0, x0.w1, x0.w2, x0.w3)
                     + dot_e2m1_u32_bf16x4(wq1.y, x1.w0, x1.w1, x1.w2, x1.w3);
            float d2 = dot_e2m1_u32_bf16x4(wq2.x, x0.w0, x0.w1, x0.w2, x0.w3)
                     + dot_e2m1_u32_bf16x4(wq2.y, x1.w0, x1.w1, x1.w2, x1.w3);
            acc1 = fmaf(d1, sh1, acc1);
            acc2 = fmaf(d2, sh2, acc2);
        }
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            float xv = bf16_to_f32(x_row[c]);
            u32 g = c >> 4;
            u8 b1 = c1_row[c >> 1];
            u32 nib1 = (c & 1u) ? (b1 >> 4) : (b1 & 0x0Fu);
            u64 soff1 = (u64)(base1 + (g >> 2)) * 512ull + (u64)(off1 + (g & 3u));
            acc1 = fmaf(xv, e2m1_to_f32(nib1) * e4m3fn_to_f32(s1[soff1]), acc1);
            u8 b2 = c2_row[c >> 1];
            u32 nib2 = (c & 1u) ? (b2 >> 4) : (b2 & 0x0Fu);
            u64 soff2 = (u64)(base2 + (g >> 2)) * 512ull + (u64)(off2 + (g & 3u));
            acc2 = fmaf(xv, e2m1_to_f32(nib2) * e4m3fn_to_f32(s2[soff2]), acc2);
        }
    }
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);
    *out1 = (multiply_coeff != 0) ? (acc1 * coeff1) : (acc1 / coeff1);
    *out2 = (multiply_coeff != 0) ? (acc2 * coeff2) : (acc2 / coeff2);
}

__device__ __forceinline__ float dot_nvfp4_rg16_warp(
    const u16* __restrict__ x_row,
    const u8* __restrict__ w_base,
    u32 n,
    u32 k_cols,
    u64 coeff_offset,
    u32 lane
) {
    float mult = *((const float*)(w_base + coeff_offset));
    u32 grp = n >> 4;
    u32 r_in = n & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;
    float acc = 0.0f;
    if (((k_cols & 15u) == 0u) && (((u64)x_row & 15u) == 0u) && (((u64)w_base & 3u) == 0u)) {
        const QVec128* xv = (const QVec128*)x_row;
        u32 sh = (half != 0u) ? 4u : 0u;
        for (u32 blk = lane; blk < b_count; blk += 32u) {
            const u8* unit = w_base + ((u64)grp * (u64)b_count + (u64)blk) * 144ull;
            float s_half = e4m3fn_to_f32(unit[128u + r_in]) * 0.5f;
            QVec128 x0 = xv[blk * 2u];
            QVec128 x1 = xv[blk * 2u + 1u];
            u32 w0 = *(const u32*)(unit + row_half * 4u);
            u32 w1 = *(const u32*)(unit + 32u + row_half * 4u);
            u32 w2 = *(const u32*)(unit + 64u + row_half * 4u);
            u32 w3 = *(const u32*)(unit + 96u + row_half * 4u);
            float g_dot =
                e2m1_2x_f32((w0 >> sh) & 0x0Fu) * bf16_lo_to_f32(x0.w0)
              + e2m1_2x_f32((w0 >> (8u + sh)) & 0x0Fu) * bf16_hi_to_f32(x0.w0)
              + e2m1_2x_f32((w0 >> (16u + sh)) & 0x0Fu) * bf16_lo_to_f32(x0.w1)
              + e2m1_2x_f32((w0 >> (24u + sh)) & 0x0Fu) * bf16_hi_to_f32(x0.w1)
              + e2m1_2x_f32((w1 >> sh) & 0x0Fu) * bf16_lo_to_f32(x0.w2)
              + e2m1_2x_f32((w1 >> (8u + sh)) & 0x0Fu) * bf16_hi_to_f32(x0.w2)
              + e2m1_2x_f32((w1 >> (16u + sh)) & 0x0Fu) * bf16_lo_to_f32(x0.w3)
              + e2m1_2x_f32((w1 >> (24u + sh)) & 0x0Fu) * bf16_hi_to_f32(x0.w3)
              + e2m1_2x_f32((w2 >> sh) & 0x0Fu) * bf16_lo_to_f32(x1.w0)
              + e2m1_2x_f32((w2 >> (8u + sh)) & 0x0Fu) * bf16_hi_to_f32(x1.w0)
              + e2m1_2x_f32((w2 >> (16u + sh)) & 0x0Fu) * bf16_lo_to_f32(x1.w1)
              + e2m1_2x_f32((w2 >> (24u + sh)) & 0x0Fu) * bf16_hi_to_f32(x1.w1)
              + e2m1_2x_f32((w3 >> sh) & 0x0Fu) * bf16_lo_to_f32(x1.w2)
              + e2m1_2x_f32((w3 >> (8u + sh)) & 0x0Fu) * bf16_hi_to_f32(x1.w2)
              + e2m1_2x_f32((w3 >> (16u + sh)) & 0x0Fu) * bf16_lo_to_f32(x1.w3)
              + e2m1_2x_f32((w3 >> (24u + sh)) & 0x0Fu) * bf16_hi_to_f32(x1.w3);
            acc = fmaf(g_dot, s_half, acc);
        }
    } else {
        for (u32 c = lane; c < k_cols; c += 32u) {
            u32 blk = c >> 4;
            u32 kin = c & 15u;
            const u8* unit = w_base + ((u64)grp * (u64)b_count + blk) * 144ull;
            u8 b = unit[(kin >> 2) * 32u + row_half * 4u + (kin & 3u)];
            u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
            float w = e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]);
            acc = fmaf(bf16_to_f32(x_row[c]), w, acc);
        }
    }
    return warp_reduce_sum(acc) * mult;
}

#endif
