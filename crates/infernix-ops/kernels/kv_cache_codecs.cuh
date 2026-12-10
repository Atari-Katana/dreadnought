// Paged KV-cache D256 Hadamard rotation and quantized codec device helpers.

__device__ __forceinline__ u32 warp_min_u32(u32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 o = __shfl_xor_sync(0xffffffffu, v, off);
        v = (o < v) ? o : v;
    }
    return v;
}

__device__ __forceinline__ u32 warp_max_u32(u32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 o = __shfl_xor_sync(0xffffffffu, v, off);
        v = (o > v) ? o : v;
    }
    return v;
}

__device__ __forceinline__ u32 warp_sum_u32(u32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ u32 warp_or_u32(u32 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_xor_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void normalized_hadamard_d256_inplace(float (&values)[8], int lane) {
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        #pragma unroll
        for (int col = 0; col < 8; ++col) {
            float v = values[col];
            float p = __shfl_xor_sync(0xffffffffu, v, stride);
            values[col] = ((lane & stride) == 0) ? __fadd_rn(v, p) : __fsub_rn(p, v);
        }
    }
    #pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
        #pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
            #pragma unroll
            for (int off = 0; off < span; ++off) {
                float lo = values[base + off];
                float hi = values[base + off + span];
                values[base + off] = __fadd_rn(lo, hi);
                values[base + off + span] = __fsub_rn(lo, hi);
            }
        }
    }
    #pragma unroll
    for (int col = 0; col < 8; ++col) {
        values[col] = __fmul_rn(values[col], 0.0625f);
    }
}

__device__ __forceinline__ u8 f32_to_e4m3_rn(float x) {
    u16 packed = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(x), "f"(0.0f));
    return (u8)(packed & 0xffu);
}

__device__ __forceinline__ u8 f32x2_to_e2m1x2_rn(float x0, float x1) {
    u32 out = 0u;
    asm("{\n"
        ".reg .b8 b0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "mov.b32 %0, {b0, b0, b0, b0};\n"
        "}\n"
        : "=r"(out)
        : "f"(x0), "f"(x1));
    return (u8)(out & 0xffu);
}

// --- Int8Group64 ---
__device__ __forceinline__ void kv_int8_params(float absmax, u16& scale_fp16, float& inv_scale) {
    float raw = (absmax > 0.0f) ? (absmax / 127.0f) : 0.0f;
    scale_fp16 = f32_to_fp16_rn(raw);
    float rep = fp16_to_f32(scale_fp16);
    inv_scale = (rep > 0.0f) ? (1.0f / rep) : 0.0f;
}

__device__ __forceinline__ signed char kv_int8_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) {
        return (signed char)0;
    }
    int q = __float2int_rn(x * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (signed char)q;
}

// --- Fp8E4M3Row256 ---
__device__ __forceinline__ void kv_fp8_params(float absmax, u16& scale_fp16, float& inv_scale) {
    if (absmax == 0.0f) {
        scale_fp16 = 0u;
        inv_scale = 0.0f;
        return;
    }
    float raw = absmax / 448.0f;
    float bounded = fminf(65504.0f, fmaxf(0x1p-24f, raw));
    scale_fp16 = f32_to_fp16_rn(bounded);
    float rep = fp16_to_f32(scale_fp16);
    inv_scale = (rep > 0.0f) ? (1.0f / rep) : 0.0f;
}

__device__ __forceinline__ u8 kv_fp8_code(float x, float inv_scale) {
    return (inv_scale == 0.0f) ? (u8)0u : f32_to_e4m3_rn(x * inv_scale);
}

// --- Nvfp4Group16 (5-target Four-Over-Six) ---
__device__ __forceinline__ void kv_nvfp4_encode_warp(
    const float* row,
    int lane,
    u8* dst_codes,
    u8* dst_scales
) {
    const float inv_targets[5] = {
        1.0f / 6.0f, 1.0f / 4.0f, 1.0f / 4.5f, 1.0f / 5.0f, 1.0f / 5.5f
    };
    int grp = lane & 15;
    bool lower = lane < 16;
    float vals[16];
    float max_abs = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = row[grp * 16 + i];
        max_abs = fmaxf(max_abs, fabsf(vals[i]));
    }
    u32 best_lo = 0u, best_hi = 0u;
    u8 best_sc = 0u;
    float best_err = INFERNIX_POS_INF;
    if (max_abs != 0.0f) {
        int first = lower ? 0 : 3;
        int last = lower ? 3 : 5;
        for (int t = first; t < last; ++t) {
            float raw_sc = __fmul_rn(max_abs, inv_targets[t]);
            float bounded = fminf(448.0f, fmaxf(0x1p-9f, raw_sc));
            u8 sc_code = f32_to_e4m3_rn(bounded);
            float sc = e4m3fn_to_f32(sc_code);
            float inv = __frcp_rn(sc);
            u32 c_lo = 0u, c_hi = 0u;
            float err = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float q0 = __fmul_rn(vals[2 * p], inv);
                float q1 = __fmul_rn(vals[2 * p + 1], inv);
                u8 b = f32x2_to_e2m1x2_rn(q0, q1);
                if (p < 4) c_lo |= ((u32)b) << (8 * p);
                else c_hi |= ((u32)b) << (8 * (p - 4));
                float d0 = __fsub_rn(vals[2 * p], __fmul_rn(e2m1_to_f32(b & 0xfu), sc));
                float d1 = __fsub_rn(vals[2 * p + 1], __fmul_rn(e2m1_to_f32(b >> 4), sc));
                err = __fadd_rn(err, __fmul_rn(d0, d0));
                err = __fadd_rn(err, __fmul_rn(d1, d1));
            }
            if ((lower && t == first) || err < best_err) {
                best_err = err;
                best_lo = c_lo;
                best_hi = c_hi;
                best_sc = sc_code;
            }
        }
    }
    float up_err = __shfl_xor_sync(0xffffffffu, best_err, 16);
    u32 up_lo = __shfl_xor_sync(0xffffffffu, best_lo, 16);
    u32 up_hi = __shfl_xor_sync(0xffffffffu, best_hi, 16);
    u32 up_sc = __shfl_xor_sync(0xffffffffu, (u32)best_sc, 16);
    if (lower) {
        if (max_abs != 0.0f && up_err < best_err) {
            best_lo = up_lo;
            best_hi = up_hi;
            best_sc = (u8)up_sc;
        }
        ((u32*)(dst_codes + grp * 8))[0] = best_lo;
        ((u32*)(dst_codes + grp * 8))[1] = best_hi;
        dst_scales[grp] = best_sc;
    }
}

// --- Q4 Lloyd-Max Key Codec ---
__device__ __forceinline__ int kv_q4_mag_idx(float a) {
    return (a > 8.0f ? 1 : 0) + (a > 16.5f ? 1 : 0) + (a > 25.5f ? 1 : 0) +
           (a > 35.0f ? 1 : 0) + (a > 46.0f ? 1 : 0) + (a > 59.0f ? 1 : 0) +
           (a > 76.5f ? 1 : 0);
}

__device__ __forceinline__ float kv_q4_decode_nibble(u32 nib) {
    const int levels[8] = {4, 12, 21, 30, 40, 52, 66, 87};
    if (nib >= 8u) {
        return (float)levels[nib & 7u];
    }
    return -(float)levels[(nib & 7u) ^ 7u];
}

__device__ __forceinline__ void kv_q4_encode_warp(
    const float* y_row,
    float sum_sq,
    int lane,
    u8* dst_codes,
    u16* dst_scale
) {
    const int levels[8] = {4, 12, 21, 30, 40, 52, 66, 87};
    float sigma = sqrtf(sum_sq * (1.0f / 256.0f));
    float to_units = (sigma > 0.0f) ? (32.0f / sigma) : 0.0f;
    u32 word = 0u;
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float y = y_row[8 * lane + j];
        int m = kv_q4_mag_idx(__fmul_rn(fabsf(y), to_units));
        bool neg = y < 0.0f;
        u32 n = neg ? (u32)(7 - m) : (u32)(8 + m);
        word |= n << (4 * j);
        float c = neg ? -(float)levels[m] : (float)levels[m];
        dot = __fmaf_rn(y, c, dot);
    }
    if (sigma == 0.0f) {
        word = 0x77777777u;
        dot = 0.0f;
    }
    ((u32*)dst_codes)[lane] = word;
    dot = warp_sum_xor_f32(dot);
    if (lane == 0) {
        *dst_scale = f32_to_fp16_rn((sigma > 0.0f && dot > 0.0f) ? __fdiv_rn(sum_sq, dot) : 0.0f);
    }
}

// --- VQ2 Codec ---
__device__ __forceinline__ void kv_vq2_encode_warp(
    const float* y_row,
    float sum_sq,
    int lane,
    u8* dst_codes,
    u16* dst_scale
) {
    float sigma = sqrtf(sum_sq * (1.0f / 256.0f));
    float to_units = (sigma > 0.0f) ? (16.0f / sigma) : 0.0f;
    float a[8];
    u32 neg = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float y = y_row[8 * lane + j];
        a[j] = __fmul_rn(fabsf(y), to_units);
        if (y < 0.0f) neg |= (1u << j);
    }
    bool odd = (__popc(neg) & 1) != 0;
    float best_d = 3.402823466e38f;
    int best_p = 0;
    if (sigma > 0.0f) {
        for (int p = 0; p < 512; ++p) {
            const signed char* pat = k_vq2_codebook + p * 8;
            float norm = 0.0f;
            float t = __fmul_rn(a[0], (float)pat[0]);
            float dot = t;
            float mn = t;
            norm = __fmul_rn((float)pat[0], (float)pat[0]);
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                float pj = (float)pat[j];
                norm = __fmaf_rn(pj, pj, norm);
                t = __fmul_rn(a[j], pj);
                dot = __fadd_rn(dot, t);
                mn = fminf(mn, t);
            }
            float dist = __fmaf_rn(-2.0f, dot, norm);
            if (odd) dist = __fmaf_rn(4.0f, mn, dist);
            if (dist < best_d) {
                best_d = dist;
                best_p = p;
            }
        }
    }
    u32 sign = neg;
    if (sigma > 0.0f && odd) {
        const signed char* pat = k_vq2_codebook + best_p * 8;
        int flip = 0;
        float mn = __fmul_rn(a[0], (float)pat[0]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            float t = __fmul_rn(a[j], (float)pat[j]);
            if (t < mn) {
                mn = t;
                flip = j;
            }
        }
        sign ^= (1u << flip);
    }
    u16 code16 = (sigma > 0.0f) ? (u16)((u32)best_p | ((sign & 0x7fu) << 9)) : (u16)0u;
    ((u16*)dst_codes)[lane] = code16;
    float row_dot = 0.0f;
    if (sigma > 0.0f) {
        const signed char* pat = k_vq2_codebook + best_p * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float c = ((sign >> j) & 1u) ? -(float)pat[j] : (float)pat[j];
            row_dot = __fmaf_rn(y_row[8 * lane + j], c, row_dot);
        }
    }
    row_dot = warp_sum_xor_f32(row_dot);
    if (lane == 0) {
        *dst_scale = f32_to_fp16_rn((sigma > 0.0f && row_dot > 0.0f) ? __fdiv_rn(sum_sq, row_dot) : 0.0f);
    }
}

__device__ __forceinline__ float kv_vq2_decode_coord(const u8* codes, int d) {
    u16 code = ((const u16*)codes)[d >> 3];
    int p = (int)(code & 0x1ffu);
    u32 low7 = ((u32)code >> 9) & 0x7fu;
    u32 sign8 = low7 | ((__popc(low7) & 1u) << 7);
    int j = d & 7;
    float mag = (float)k_vq2_codebook[p * 8 + j];
    return ((sign8 >> j) & 1u) ? -mag : mag;
}

// --- Bf16Packed Codec ---
__device__ __forceinline__ void kv_bf16p_encode_row(
    const u16* src_bf16,
    int lane,
    u32* scratch,
    u8* dst_row,
    u8* dst_side
) {
    u16 h[8];
    u32 e[8];
    u32 lowest = 255u, highest = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = src_bf16[8 * lane + i];
        e[i] = ((u32)h[i] >> 7) & 0xffu;
        if (e[i] != 0u && e[i] != 255u) {
            if (e[i] < lowest) lowest = e[i];
            if (e[i] > highest) highest = e[i];
        }
    }
    lowest = warp_min_u32(lowest);
    highest = warp_max_u32(highest);
    u32 base = 1u;
    if (highest < lowest || (highest - lowest) < 14u) {
        base = (highest < lowest) ? 1u : ((lowest < 1u) ? 1u : ((lowest > 240u) ? 240u : lowest));
    } else {
        for (int i = 0; i < 8; ++i) scratch[8 * lane + i] = 0u;
        __syncwarp();
        for (int i = 0; i < 8; ++i) {
            if (e[i] != 0u && e[i] != 255u) atomicAdd(scratch + e[i], 1u);
        }
        __syncwarp();
        u32 bins[8], run = 0u;
        for (int i = 0; i < 8; ++i) {
            run += scratch[8 * lane + i];
            bins[i] = run;
        }
        u32 off = run;
        for (int d = 1; d < 32; d <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, off, d);
            if (lane >= d) off += n;
        }
        off -= run;
        __syncwarp();
        for (int i = 0; i < 8; ++i) scratch[8 * lane + i] = bins[i] + off;
        __syncwarp();
        u32 best = 0u;
        for (int i = 0; i < 8; ++i) {
            int b = 8 * lane + 1 + i;
            if (b <= 240) {
                u32 cnt = scratch[b + 13] - scratch[b - 1];
                u32 cand = (cnt << 8) | (u32)(255 - b);
                if (cand > best) best = cand;
            }
        }
        best = warp_max_u32(best);
        base = 255u - (best & 0xffu);
        __syncwarp();
    }
    u32 nibbles = 0u, escaped = 0u, zero = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 diff = e[i] - base;
        bool inside = (e[i] != 0u) && (e[i] != 255u) && (diff < 14u);
        u32 nib = (e[i] == 0u) ? 14u : (inside ? diff : 15u);
        nibbles |= nib << (4 * i);
        if (nib == 15u) escaped |= (1u << i);
        if (e[i] == 0u) zero = 1u;
    }
    u32 mine = (u32)__popc(escaped);
    u32 total = warp_sum_u32(mine);
    bool any_zero = (__any_sync(0xffffffffu, zero != 0u) != 0);
    u32 code0 = 0u, code1 = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 cbyte = (((u32)h[i] >> 8) & 0x80u) | ((u32)h[i] & 0x7fu);
        if (i < 4) code0 |= cbyte << (8 * i);
        else code1 |= cbyte << (8 * (i - 4));
    }
    ((u32*)(dst_row + 8 * lane))[0] = code0;
    ((u32*)(dst_row + 8 * lane))[1] = code1;
    ((u32*)(dst_row + 256))[lane] = nibbles;

    u32 before = mine;
    for (int d = 1; d < 32; d <<= 1) {
        u32 n = __shfl_up_sync(0xffffffffu, before, d);
        if (lane >= d) before += n;
    }
    before -= mine;
    u64 record = 0ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if ((escaped >> i) & 1u) {
            if (before < 6u) record |= ((u64)e[i]) << (8u * (2u + before));
            ++before;
        }
    }
    u32 rec_lo = warp_or_u32((u32)record);
    u32 rec_hi = warp_or_u32((u32)(record >> 32));
    u32 cnt_field = ((total < 6u) ? total : 6u) | (any_zero ? 0x80u : 0u);
    if (lane == 0) {
        ((u32*)dst_side)[0] = rec_lo | base | (cnt_field << 8);
        ((u32*)dst_side)[1] = rec_hi;
    }
}

__device__ __forceinline__ void kv_bf16p_decode_row(
    const u8* src_row,
    const u8* src_side,
    int lane,
    bool as_fp16,
    float* out_smem
) {
    u32 s0 = ((const u32*)src_side)[0];
    u32 s1 = ((const u32*)src_side)[1];
    u32 base = s0 & 0xffu;
    u32 nibs = ((const u32*)(src_row + 256))[lane];
    u32 esc_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (((nibs >> (4 * i)) & 0xfu) == 15u) esc_mask |= (1u << i);
    }
    u32 mine = (u32)__popc(esc_mask);
    u32 idx = mine;
    for (int d = 1; d < 32; d <<= 1) {
        u32 n = __shfl_up_sync(0xffffffffu, idx, d);
        if (lane >= d) idx += n;
    }
    idx -= mine;
    u64 exps = ((((u64)s1) << 32) | (u64)s0) >> 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u8 c = src_row[8 * lane + i];
        u32 nib = (nibs >> (4 * i)) & 0xfu;
        u32 exp = (nib < 14u) ? (base + nib) : (nib == 14u ? 0u : ((idx < 6u) ? (u32)((exps >> (8u * idx++)) & 0xffu) : 0u));
        u16 bf = (u16)(((u32)(c & 0x80u) << 8) | (exp << 7) | (u32)(c & 0x7fu));
        float val = bf16_to_f32(bf);
        if (as_fp16) val = fp16_to_f32(f32_to_fp16_rn(val));
        out_smem[8 * lane + i] = val;
    }
    __syncwarp();
}
