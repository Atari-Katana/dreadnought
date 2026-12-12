// Shared-memory quantized/BF16 weight tile loader for Tensor Core MMA kernels.

#ifndef INFERNIX_QUANT_TILE_SMEM_CUH
#define INFERNIX_QUANT_TILE_SMEM_CUH

__device__ __forceinline__ int tc_sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

__device__ __forceinline__ int decode_row_split_code(
    const u8* w_base,
    u32 n,
    u32 c,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes
) {
    const u8* c_row = w_base + (u64)n * code_row_bytes;
    if (bits == 8u) {
        return (int)((signed char)c_row[c]);
    }
    u32 g = c / group_size;
    u32 elem = c % group_size;
    if (bits == 2u) {
        u8 b = c_row[g * 16u + (elem >> 2)];
        return tc_sign_extend_i32((b >> ((elem & 3u) * 2u)) & 0x03u, 2u);
    }
    if (bits == 4u) {
        u8 b = c_row[g * 32u + (elem >> 1)];
        u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
        return tc_sign_extend_i32(u, 4u);
    }
    const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
    u8 b = c_row[g * 32u + (elem >> 1)];
    u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
    if (bits == 5u) {
        u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
        return tc_sign_extend_i32(lo | (hi << 4), 5u);
    }
    u32 bp = elem * 2u;
    u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
    return tc_sign_extend_i32(lo | (hi << 4), 6u);
}

__device__ __forceinline__ u16 decode_quant_elem_bf16(
    const u8* w_base,
    u32 gn,
    u32 gk,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset
) {
    if (quant_kind == 0u) {
        return ((const u16*)w_base)[(u64)gn * (u64)k_cols + (u64)gk];
    }
    if (quant_kind == 1u) {
        return f32_to_bf16_rn(e4m3fn_to_f32(w_base[(u64)gn * (u64)k_cols + (u64)gk]));
    }
    if (quant_kind == 2u) {
        u32 groups = k_cols >> 5;
        u64 s_idx = (u64)(gn >> 4) * (u64)groups * 16ull + (u64)(gn & 15u) + (u64)(gk >> 5) * 16ull;
        float w = e4m3fn_to_f32(w_base[(u64)gn * (u64)k_cols + (u64)gk]) *
                  ue8m0_to_f32(w_base[scale_offset + s_idx]);
        return f32_to_bf16_rn(w);
    }
    if (quant_kind == 3u) {
        int code = decode_row_split_code(
            w_base, gn, gk, bits, group_size, code_row_bytes, high_offset, high_row_bytes
        );
        return f32_to_bf16_rn((float)code);
    }
    if (quant_kind == 4u) {
        const u8* c_row = w_base + (u64)gn * (u64)(k_cols >> 1);
        u8 b = c_row[gk >> 1];
        u32 nib = (gk & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 inner = gn % 128u;
        u32 g = gk >> 4;
        u64 s_off = scale_offset +
                    (u64)((gn / 128u) * (k_cols / 64u) + (g >> 2)) * 512ull +
                    (u64)((inner % 32u) * 16u + (inner / 32u) * 4u + (g & 3u));
        return f32_to_bf16_rn(e2m1_to_f32(nib) * e4m3fn_to_f32(w_base[s_off]));
    }
    // quant_kind == 5u (Rg16)
    u32 grp = gn >> 4;
    u32 r_in = gn & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;
    u32 blk = gk >> 4;
    u32 kin = gk & 15u;
    const u8* unit = w_base + ((u64)grp * (u64)b_count + (u64)blk) * 144ull;
    u8 b = unit[(kin >> 2) * 32u + row_half * 4u + (kin & 3u)];
    u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
    return f32_to_bf16_rn(e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]));
}

__device__ __forceinline__ bool load_quant_tile_to_smem_bf16(
    u16* bs_smem,
    u32 bs_stride,
    u32 bn,
    u32 bk,
    u32 threads,
    u32 tid,
    const u8* w_base,
    u32 block_n,
    u32 n_rows,
    u64 k0,
    u32 k_cols,
    u32 quant_kind,
    u64 scale_offset
) {
    if (((u64)k_cols - k0 < (u64)bk) || ((bk & 15u) != 0u) || ((bs_stride & 7u) != 0u)) {
        return false;
    }
    const QVec128 zero128 = {0u, 0u, 0u, 0u};
    if (quant_kind == 4u && (k_cols & 31u) == 0u && (((u64)w_base & 15u) == 0u)) {
        u32 pairs_per_row = bk >> 5;
        u32 total_pairs = bn * pairs_per_row;
        u32 tiles_k = k_cols / 64u;
        const u8* scales = w_base + scale_offset;
        for (u32 idx = tid; idx < total_pairs; idx += threads) {
            u32 r = idx / pairs_per_row;
            u32 col0 = (idx % pairs_per_row) << 5;
            u32 gn = block_n + r;
            if (gn < n_rows) {
                u32 gp = ((u32)k0 + col0) >> 5;
                QVec128 wq = ((const QVec128*)(w_base + (u64)gn * (u64)(k_cols >> 1)))[gp];
                u32 inner = gn & 127u;
                u64 s_off = (u64)((gn >> 7) * tiles_k + (gp >> 1)) * 512ull
                          + (u64)((inner & 31u) * 16u + (inner >> 5) * 4u + ((gp & 1u) << 1));
                u16 sc2 = *(const u16*)(scales + s_off);
                float sh0 = e4m3fn_to_f32((u8)(sc2 & 0xFFu)) * 0.5f;
                float sh1 = e4m3fn_to_f32((u8)(sc2 >> 8)) * 0.5f;
                u16* dst = bs_smem + (u64)r * bs_stride + col0;
                *(QVec128*)(dst) = decode_e2m1_u32_to_bf16x8(wq.w0, sh0);
                *(QVec128*)(dst + 8u) = decode_e2m1_u32_to_bf16x8(wq.w1, sh0);
                *(QVec128*)(dst + 16u) = decode_e2m1_u32_to_bf16x8(wq.w2, sh1);
                *(QVec128*)(dst + 24u) = decode_e2m1_u32_to_bf16x8(wq.w3, sh1);
            } else {
                u16* dst = bs_smem + (u64)r * bs_stride + col0;
                *(QVec128*)(dst) = zero128;
                *(QVec128*)(dst + 8u) = zero128;
                *(QVec128*)(dst + 16u) = zero128;
                *(QVec128*)(dst + 24u) = zero128;
            }
        }
        return true;
    }
    if (quant_kind == 4u && (k_cols & 15u) == 0u && (((u64)w_base & 7u) == 0u)) {
        u32 grps_per_row = bk >> 4;
        u32 total_grps = bn * grps_per_row;
        u32 tiles_k = k_cols / 64u;
        const u8* scales = w_base + scale_offset;
        for (u32 idx = tid; idx < total_grps; idx += threads) {
            u32 r = idx / grps_per_row;
            u32 col0 = (idx % grps_per_row) << 4;
            u32 gn = block_n + r;
            if (gn < n_rows) {
                u32 g = ((u32)k0 + col0) >> 4;
                QVec64 wq = ((const QVec64*)(w_base + (u64)gn * (u64)(k_cols >> 1)))[g];
                u32 inner = gn & 127u;
                u64 s_off = (u64)((gn >> 7) * tiles_k + (g >> 2)) * 512ull
                          + (u64)((inner & 31u) * 16u + (inner >> 5) * 4u + (g & 3u));
                float s_half = e4m3fn_to_f32(scales[s_off]) * 0.5f;
                *(QVec128*)(bs_smem + (u64)r * bs_stride + col0) = decode_e2m1_u32_to_bf16x8(wq.x, s_half);
                *(QVec128*)(bs_smem + (u64)r * bs_stride + col0 + 8u) = decode_e2m1_u32_to_bf16x8(wq.y, s_half);
            } else {
                *(QVec128*)(bs_smem + (u64)r * bs_stride + col0) = zero128;
                *(QVec128*)(bs_smem + (u64)r * bs_stride + col0 + 8u) = zero128;
            }
        }
        return true;
    }
    if (quant_kind == 0u && (k_cols & 7u) == 0u && (((u64)w_base & 15u) == 0u)) {
        u32 vecs_per_row = bk >> 3;
        u32 total_vecs = bn * vecs_per_row;
        for (u32 v = tid; v < total_vecs; v += threads) {
            u32 r = v / vecs_per_row;
            u32 col = (v % vecs_per_row) << 3;
            u32 gn = block_n + r;
            QVec128 val = (gn < n_rows)
                ? *(const QVec128*)((const u16*)w_base + (u64)gn * k_cols + k0 + (u64)col)
                : zero128;
            *(QVec128*)(bs_smem + (u64)r * bs_stride + col) = val;
        }
        return true;
    }
    if ((quant_kind == 1u || quant_kind == 2u) && (k_cols & 7u) == 0u &&
        (quant_kind == 1u || (k_cols & 31u) == 0u) && (((u64)w_base & 7u) == 0u)) {
        u32 vecs_per_row = bk >> 3;
        u32 total_vecs = bn * vecs_per_row;
        u32 groups = k_cols >> 5;
        const u8* scales = w_base + scale_offset;
        for (u32 v = tid; v < total_vecs; v += threads) {
            u32 r = v / vecs_per_row;
            u32 col = (v % vecs_per_row) << 3;
            u32 gn = block_n + r;
            QVec128 val = zero128;
            if (gn < n_rows) {
                QVec64 q = *(const QVec64*)(w_base + (u64)gn * k_cols + k0 + (u64)col);
                float sc = 1.0f;
                if (quant_kind == 2u) {
                    u32 g = ((u32)k0 + col) >> 5;
                    u64 s_idx = (u64)(gn >> 4) * (u64)groups * 16ull + (u64)(gn & 15u) + (u64)g * 16ull;
                    sc = ue8m0_to_f32(scales[s_idx]);
                }
                val = decode_e4m3_qvec64_to_bf16x8(q, sc);
            }
            *(QVec128*)(bs_smem + (u64)r * bs_stride + col) = val;
        }
        return true;
    }
    return false;
}

#endif
