// Fused mixer projection kernels: attn_input_proj, gdn_input_proj, gdn_gating_proj,
// hyper_connection_mix helpers, and ple_project.

__device__ __forceinline__ int mp_sign_extend_i32(u32 val, u32 bits) {
    u32 sign = 1u << (bits - 1u);
    return (val & sign) ? ((int)val - (int)(1u << bits)) : (int)val;
}

__device__ __forceinline__ float mp_decode_weight_f32(
    const u8* w_base,
    u32 n,
    u32 c,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg
) {
    if (quant_kind == 0u) {
        return bf16_to_f32(((const u16*)w_base)[(u64)n * (u64)k_cols + (u64)c]);
    }
    if (quant_kind == 1u) {
        float sc = (flag_arg != 0)
            ? ((const float*)(w_base + scale_offset))[n]
            : bf16_to_f32(((const u16*)(w_base + scale_offset))[n]);
        return e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]) * sc;
    }
    if (quant_kind == 2u) {
        u32 groups = k_cols >> 5;
        u64 s_idx = (u64)(n >> 4) * (u64)groups * 16ull + (u64)(n & 15u) + (u64)(c >> 5) * 16ull;
        return e4m3fn_to_f32(w_base[(u64)n * (u64)k_cols + (u64)c]) *
               ue8m0_to_f32(w_base[scale_offset + s_idx]);
    }
    if (quant_kind == 3u) {
        const u8* c_row = w_base + (u64)n * code_row_bytes;
        const u8* s_row = w_base + scale_offset + (u64)n * scale_row_bytes;
        u32 g = c / group_size;
        u32 elem = c % group_size;
        u16 s_bits = (u16)s_row[g * 2u] | ((u16)s_row[g * 2u + 1u] << 8);
        float scale = fp16_to_f32(s_bits);
        int code = 0;
        if (bits == 8u) {
            code = (int)((signed char)c_row[c]);
        } else if (bits == 2u) {
            u8 b = c_row[g * 16u + (elem >> 2)];
            code = mp_sign_extend_i32((b >> ((elem & 3u) * 2u)) & 0x03u, 2u);
        } else if (bits == 4u) {
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 u = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            code = mp_sign_extend_i32(u, 4u);
        } else if (bits == 5u) {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 hi = (h_row[g * 8u + (elem >> 3)] >> (elem & 7u)) & 0x01u;
            code = mp_sign_extend_i32(lo | (hi << 4), 5u);
        } else {
            const u8* h_row = w_base + high_offset + (u64)n * high_row_bytes;
            u8 b = c_row[g * 32u + (elem >> 1)];
            u32 lo = (elem & 1u) ? (b >> 4) : (b & 0x0Fu);
            u32 bp = elem * 2u;
            u32 hi = (h_row[g * 16u + (bp >> 3)] >> (bp & 7u)) & 0x03u;
            code = mp_sign_extend_i32(lo | (hi << 4), 6u);
        }
        return (float)code * scale;
    }
    float coeff = *((const float*)(w_base + coeff_offset));
    if (quant_kind == 4u) {
        const u8* c_row = w_base + (u64)n * (u64)(k_cols >> 1);
        u8 b = c_row[c >> 1];
        u32 nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
        u32 inner = n % 128u;
        u32 g = c >> 4;
        u64 s_off = scale_offset +
                    (u64)((n / 128u) * (k_cols / 64u) + (g >> 2)) * 512ull +
                    (u64)((inner % 32u) * 16u + (inner / 32u) * 4u + (g & 3u));
        float w = e2m1_to_f32(nib) * e4m3fn_to_f32(w_base[s_off]);
        return (flag_arg != 0) ? (w * coeff) : (w / coeff);
    }
    u32 grp = n >> 4;
    u32 r_in = n & 15u;
    u32 half = r_in >> 3;
    u32 row_half = r_in & 7u;
    u32 b_count = k_cols >> 4;
    u32 blk = c >> 4;
    u32 kin = c & 15u;
    const u8* unit = w_base + ((u64)grp * (u64)b_count + (u64)blk) * 144ull;
    u8 b = unit[(kin >> 2) * 32u + row_half * 4u + (kin & 3u)];
    u32 nib = (half != 0u) ? (b >> 4) : (b & 0x0Fu);
    return e2m1_to_f32(nib) * e4m3fn_to_f32(unit[128u + r_in]) * coeff;
}

extern "C" __global__ void attn_input_proj_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    u16* __restrict__ q_out,
    u16* __restrict__ k_out,
    u16* __restrict__ gate_out,
    u16* __restrict__ v_out,
    u32 m_rows,
    u32 q_rows,
    u32 k_rows,
    u32 gate_rows,
    u32 v_rows,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg
) {
    u32 n_total = q_rows + k_rows + gate_rows + v_rows;
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= (u64)m_rows * (u64)n_total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_total);
    u32 n = (u32)(warp_id % (u64)n_total);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        float w = mp_decode_weight_f32(
            w_base, n, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg
        );
        acc += bf16_to_f32(x_row[c]) * w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        u16 val = f32_to_bf16_rn(acc);
        if (n < q_rows) {
            q_out[(u64)m * q_rows + n] = val;
        } else if (n < q_rows + k_rows) {
            k_out[(u64)m * k_rows + (n - q_rows)] = val;
        } else if (n < q_rows + k_rows + gate_rows) {
            gate_out[(u64)m * gate_rows + (n - q_rows - k_rows)] = val;
        } else {
            v_out[(u64)m * v_rows + (n - q_rows - k_rows - gate_rows)] = val;
        }
    }
}

extern "C" __global__ void gdn_input_proj_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    u16* __restrict__ qkv_out,
    u16* __restrict__ z_out,
    u32 m_rows,
    u32 qkv_rows,
    u32 z_rows,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg
) {
    u32 n_total = qkv_rows + z_rows;
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= (u64)m_rows * (u64)n_total) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)n_total);
    u32 n = (u32)(warp_id % (u64)n_total);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        float w = mp_decode_weight_f32(
            w_base, n, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg
        );
        acc += bf16_to_f32(x_row[c]) * w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        u16 val = f32_to_bf16_rn(acc);
        if (n < qkv_rows) {
            qkv_out[(u64)m * qkv_rows + n] = val;
        } else {
            z_out[(u64)m * z_rows + (n - qkv_rows)] = val;
        }
    }
}

extern "C" __global__ void gdn_gating_proj_kernel(
    const u16* __restrict__ x,
    const u8* __restrict__ w_base,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    u32 m_rows,
    u32 heads,
    u32 k_cols,
    u32 quant_kind,
    u32 bits,
    u32 group_size,
    u64 code_row_bytes,
    u64 high_offset,
    u64 high_row_bytes,
    u64 scale_offset,
    u64 scale_row_bytes,
    u64 coeff_offset,
    int flag_arg
) {
    u64 warp_id = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp_id >= (u64)m_rows * (u64)heads) {
        return;
    }
    u32 m = (u32)(warp_id / (u64)heads);
    u32 h = (u32)(warp_id % (u64)heads);
    const u16* x_row = x + (u64)m * (u64)k_cols;

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (u32 c = lane; c < k_cols; c += 32u) {
        float xv = bf16_to_f32(x_row[c]);
        float wa = mp_decode_weight_f32(
            w_base, h, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg
        );
        float wb = mp_decode_weight_f32(
            w_base, h + heads, c, k_cols, quant_kind, bits, group_size,
            code_row_bytes, high_offset, high_row_bytes, scale_offset,
            scale_row_bytes, coeff_offset, flag_arg
        );
        acc_a += xv * wa;
        acc_b += xv * wb;
    }
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);
    if (lane == 0u) {
        float g_val = -expf(a_log[h]) * softplus_f32(acc_a + dt_bias[h]);
        float b_val = sigmoid_f32(acc_b);
        g_out[warp_id] = g_val;
        beta_out[warp_id] = b_val;
    }
}

extern "C" __global__ void hc_per_stream_rmsnorm_kernel(
    const u16* __restrict__ residual,
    const u16* __restrict__ norm_weight,
    u16* __restrict__ rn_out,
    u32 tokens,
    u32 streams,
    u32 hidden,
    float eps
) {
    __shared__ float s_reduce[32];
    u32 unit = blockIdx.x;
    if (unit >= tokens * streams) {
        return;
    }
    u32 s = unit % streams;
    u32 tid = threadIdx.x;
    const u16* src = residual + (u64)unit * (u64)hidden;
    const u16* nw = norm_weight + (u64)s * (u64)hidden;
    u16* dst = rn_out + (u64)unit * (u64)hidden;

    float sq = 0.0f;
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float v = bf16_to_f32(src[d]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if ((tid & 31u) == 0u) s_reduce[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? s_reduce[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0u) s_reduce[0] = rsqrtf(v / (float)hidden + eps);
    }
    __syncthreads();
    float inv = s_reduce[0];
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float v = bf16_to_f32(src[d]) * inv * (1.0f + bf16_to_f32(nw[d]));
        dst[d] = f32_to_bf16_rn(v);
    }
}

extern "C" __global__ void ple_embed_fp8_kernel(
    const u8* __restrict__ rows,
    const u16* __restrict__ scale,
    u16* __restrict__ out,
    u64 total
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    float sc = bf16_to_f32(scale[0]);
    out[idx] = f32_to_bf16_rn(e4m3fn_to_f32(rows[idx]) * sc);
}

extern "C" __global__ void ple_gate_kernel(
    const u16* __restrict__ key,
    const u16* __restrict__ value,
    const u16* __restrict__ residual,
    const u16* __restrict__ key_norm,
    const u16* __restrict__ query_norm,
    const u16* __restrict__ conv_norm,
    u16* __restrict__ gated_out,
    u16* __restrict__ norm_out,
    u32 tokens,
    u32 streams,
    u32 hidden,
    float eps
) {
    __shared__ float s_r0[32];
    __shared__ float s_r1[32];
    __shared__ float s_dot[32];

    u32 unit = blockIdx.x;
    if (unit >= tokens * streams) {
        return;
    }
    u32 t = unit / streams;
    u32 s = unit % streams;
    u32 tid = threadIdx.x;

    const u16* k_ptr = key + (u64)unit * hidden;
    const u16* r_ptr = residual + (u64)unit * hidden;
    const u16* v_ptr = value + (u64)t * hidden;
    const u16* kn_ptr = key_norm + (u64)s * hidden;
    const u16* qn_ptr = query_norm + (u64)s * hidden;
    const u16* cn_ptr = conv_norm + (u64)s * hidden;

    float k_sq = 0.0f, r_sq = 0.0f;
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float kv = bf16_to_f32(k_ptr[d]);
        float rv = bf16_to_f32(r_ptr[d]);
        k_sq += kv * kv;
        r_sq += rv * rv;
    }
    k_sq = warp_reduce_sum(k_sq);
    r_sq = warp_reduce_sum(r_sq);
    if ((tid & 31u) == 0u) {
        s_r0[tid >> 5] = k_sq;
        s_r1[tid >> 5] = r_sq;
    }
    __syncthreads();
    if (tid < 32u) {
        float a = (tid < (blockDim.x >> 5)) ? s_r0[tid] : 0.0f;
        float b = (tid < (blockDim.x >> 5)) ? s_r1[tid] : 0.0f;
        a = warp_reduce_sum(a);
        b = warp_reduce_sum(b);
        if (tid == 0u) {
            s_r0[0] = rsqrtf(a / (float)hidden + eps);
            s_r1[0] = rsqrtf(b / (float)hidden + eps);
        }
    }
    __syncthreads();
    float k_inv = s_r0[0];
    float r_inv = s_r1[0];

    float dot = 0.0f;
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float nk = bf16_to_f32(k_ptr[d]) * k_inv * (1.0f + bf16_to_f32(kn_ptr[d]));
        float nq = bf16_to_f32(r_ptr[d]) * r_inv * (1.0f + bf16_to_f32(qn_ptr[d]));
        dot += nk * nq;
    }
    dot = warp_reduce_sum(dot);
    if ((tid & 31u) == 0u) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32u) {
        float dsum = (tid < (blockDim.x >> 5)) ? s_dot[tid] : 0.0f;
        dsum = warp_reduce_sum(dsum);
        if (tid == 0u) {
            float g = dsum * rsqrtf((float)hidden);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float gs = (g < 0.0f) ? -mag : mag;
            s_dot[0] = sigmoid_f32(gs);
        }
    }
    __syncthreads();
    float gate_sig = s_dot[0];

    u16* g_out = gated_out + (u64)unit * hidden;
    u16* n_out = norm_out + (u64)unit * hidden;
    float g_sq = 0.0f;
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float gv = gate_sig * bf16_to_f32(v_ptr[d]);
        u16 g_bf = f32_to_bf16_rn(gv);
        g_out[d] = g_bf;
        float gvf = bf16_to_f32(g_bf);
        g_sq += gvf * gvf;
    }
    g_sq = warp_reduce_sum(g_sq);
    if ((tid & 31u) == 0u) s_r0[tid >> 5] = g_sq;
    __syncthreads();
    if (tid < 32u) {
        float c = (tid < (blockDim.x >> 5)) ? s_r0[tid] : 0.0f;
        c = warp_reduce_sum(c);
        if (tid == 0u) s_r0[0] = rsqrtf(c / (float)hidden + eps);
    }
    __syncthreads();
    float g_inv = s_r0[0];
    for (u32 d = tid; d < hidden; d += blockDim.x) {
        float nv = bf16_to_f32(g_out[d]) * g_inv * (1.0f + bf16_to_f32(cn_ptr[d]));
        n_out[d] = f32_to_bf16_rn(nv);
    }
}

extern "C" __global__ void ple_conv_inject_kernel(
    const u16* __restrict__ gated,
    const u16* __restrict__ normalized,
    const u16* __restrict__ conv_weight,
    u16* __restrict__ residual_inout,
    u32 tokens,
    u32 channels,
    u32 kernel_size,
    u32 dilation
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)tokens * (u64)channels;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / (u64)channels);
    u32 c = (u32)(idx % (u64)channels);

    float conv_acc = 0.0f;
    for (u32 j = 0u; j < kernel_size; ++j) {
        u32 lag = (kernel_size - 1u - j) * dilation;
        if (t >= lag) {
            u32 src_t = t - lag;
            float w = bf16_to_f32(conv_weight[(u64)j * channels + c]);
            float x = bf16_to_f32(normalized[(u64)src_t * channels + c]);
            conv_acc += w * x;
        }
    }
    float res = bf16_to_f32(residual_inout[idx]) + bf16_to_f32(gated[idx]) + silu_f32(conv_acc);
    residual_inout[idx] = f32_to_bf16_rn(res);
}
