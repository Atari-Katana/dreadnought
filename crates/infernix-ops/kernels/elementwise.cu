// Elementwise, cast, embedding gather, and row L2-normalization CUDA kernels.

struct __align__(16) EV128 {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

__device__ __forceinline__ u32 bf16x2_add(u32 a, u32 b) {
    return f32x2_to_bf16x2(
        bf16_lo_to_f32(a) + bf16_lo_to_f32(b),
        bf16_hi_to_f32(a) + bf16_hi_to_f32(b)
    );
}

__device__ __forceinline__ u32 bf16x2_silu_mul(u32 g, u32 u) {
    return f32x2_to_bf16x2(
        silu_f32(bf16_lo_to_f32(g)) * bf16_lo_to_f32(u),
        silu_f32(bf16_hi_to_f32(g)) * bf16_hi_to_f32(u)
    );
}

__device__ __forceinline__ u32 bf16x2_sigmoid_mul(u32 x, u32 z) {
    return f32x2_to_bf16x2(
        bf16_lo_to_f32(x) * sigmoid_f32(bf16_lo_to_f32(z)),
        bf16_hi_to_f32(x) * sigmoid_f32(bf16_hi_to_f32(z))
    );
}

__device__ __forceinline__ EV128 ev128_silu_mul(EV128 g, EV128 u) {
    return {
        bf16x2_silu_mul(g.w0, u.w0),
        bf16x2_silu_mul(g.w1, u.w1),
        bf16x2_silu_mul(g.w2, u.w2),
        bf16x2_silu_mul(g.w3, u.w3)
    };
}

extern "C" __global__ void residual_add_bf16_kernel(
    const u16* __restrict__ a,
    const u16* __restrict__ b,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    }
}

extern "C" __global__ void residual_add_bf16_vec8_kernel(
    const EV128* __restrict__ a,
    const EV128* __restrict__ b,
    EV128* __restrict__ out,
    u64 nvec
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        EV128 av = a[i];
        EV128 bv = b[i];
        out[i] = {
            bf16x2_add(av.w0, bv.w0),
            bf16x2_add(av.w1, bv.w1),
            bf16x2_add(av.w2, bv.w2),
            bf16x2_add(av.w3, bv.w3)
        };
    }
}

extern "C" __global__ void add_bias_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ bias,
    u16* __restrict__ out,
    u64 rows,
    u32 cols
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = rows * (u64)cols;
    if (idx < total) {
        u32 c = (u32)(idx % (u64)cols);
        out[idx] = f32_to_bf16_rn(bf16_to_f32(x[idx]) + bf16_to_f32(bias[c]));
    }
}

extern "C" __global__ void silu_and_mul_bf16_kernel(
    const u16* __restrict__ gate,
    const u16* __restrict__ up,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = silu_f32(bf16_to_f32(gate[i]));
        float u = bf16_to_f32(up[i]);
        out[i] = f32_to_bf16_rn(g * u);
    }
}

extern "C" __global__ void silu_and_mul_bf16_vec8_kernel(
    const EV128* __restrict__ gate,
    const EV128* __restrict__ up,
    EV128* __restrict__ out,
    u64 nvec
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        out[i] = ev128_silu_mul(gate[i], up[i]);
    }
}

extern "C" __global__ void swiglu_packed_bf16_kernel(
    const u16* __restrict__ gate_up,
    u16* __restrict__ out,
    u32 m_rows,
    u32 n_half
) {
    u64 total = (u64)m_rows * (u64)n_half;
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    u32 m = (u32)(i / (u64)n_half);
    u32 n = (u32)(i % (u64)n_half);
    u64 row_base = (u64)m * (u64)(n_half * 2u);
    float g = silu_f32(bf16_to_f32(gate_up[row_base + n]));
    float u = bf16_to_f32(gate_up[row_base + n_half + n]);
    out[i] = f32_to_bf16_rn(g * u);
}

extern "C" __global__ void swiglu_packed_bf16_vec8_kernel(
    const EV128* __restrict__ gate_up,
    EV128* __restrict__ out,
    u32 m_rows,
    u32 n_half_vec
) {
    u64 total_vec = (u64)m_rows * (u64)n_half_vec;
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_vec) {
        return;
    }
    u32 m = (u32)(i / (u64)n_half_vec);
    u32 n = (u32)(i % (u64)n_half_vec);
    u64 row_base = (u64)m * (u64)(n_half_vec * 2u);
    out[i] = ev128_silu_mul(gate_up[row_base + n], gate_up[row_base + n_half_vec + n]);
}

extern "C" __global__ void sigmoid_gate_mul_bf16_kernel(
    const u16* __restrict__ x,
    const u16* __restrict__ z,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xv = bf16_to_f32(x[i]);
        float zv = bf16_to_f32(z[i]);
        out[i] = f32_to_bf16_rn(xv * sigmoid_f32(zv));
    }
}

extern "C" __global__ void sigmoid_gate_mul_bf16_vec8_kernel(
    const EV128* __restrict__ x,
    const EV128* __restrict__ z,
    EV128* __restrict__ out,
    u64 nvec
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        EV128 xv = x[i];
        EV128 zv = z[i];
        out[i] = {
            bf16x2_sigmoid_mul(xv.w0, zv.w0),
            bf16x2_sigmoid_mul(xv.w1, zv.w1),
            bf16x2_sigmoid_mul(xv.w2, zv.w2),
            bf16x2_sigmoid_mul(xv.w3, zv.w3)
        };
    }
}

extern "C" __global__ void gelu_bf16_kernel(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(gelu_tanh_f32(bf16_to_f32(x[i])));
    }
}

extern "C" __global__ void gelu_bf16_vec8_kernel(
    const EV128* __restrict__ x,
    EV128* __restrict__ out,
    u64 nvec
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nvec) {
        EV128 xv = x[i];
        out[i] = {
            f32x2_to_bf16x2(gelu_tanh_f32(bf16_lo_to_f32(xv.w0)), gelu_tanh_f32(bf16_hi_to_f32(xv.w0))),
            f32x2_to_bf16x2(gelu_tanh_f32(bf16_lo_to_f32(xv.w1)), gelu_tanh_f32(bf16_hi_to_f32(xv.w1))),
            f32x2_to_bf16x2(gelu_tanh_f32(bf16_lo_to_f32(xv.w2)), gelu_tanh_f32(bf16_hi_to_f32(xv.w2))),
            f32x2_to_bf16x2(gelu_tanh_f32(bf16_lo_to_f32(xv.w3)), gelu_tanh_f32(bf16_hi_to_f32(xv.w3)))
        };
    }
}

extern "C" __global__ void cast_bf16_to_f32_kernel(
    const u16* __restrict__ src,
    float* __restrict__ dst,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

extern "C" __global__ void cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    u16* __restrict__ dst,
    u64 n
) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_bf16_rn(src[i]);
    }
}

extern "C" __global__ void embed_gather_bf16_kernel(
    const u16* __restrict__ table,
    const int* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_dim,
    u32 vocab_size
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)num_tokens * (u64)hidden_dim;
    if (idx >= total) {
        return;
    }
    u32 t = (u32)(idx / (u64)hidden_dim);
    u32 d = (u32)(idx % (u64)hidden_dim);
    int tok = token_ids[t];
    if (tok < 0 || (u32)tok >= vocab_size) {
        out[idx] = 0;
        return;
    }
    out[idx] = table[(u64)tok * (u64)hidden_dim + d];
}

extern "C" __global__ void l2norm_bf16_kernel(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u64 rows,
    u32 dim,
    float eps
) {
    __shared__ float s_warps[32];
    u64 row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    const u16* row_in = x + row * (u64)dim;
    u16* row_out = out + row * (u64)dim;

    bool vec_ok = ((dim & 7u) == 0u) && (((u64)row_in & 15u) == 0u) && (((u64)row_out & 15u) == 0u);
    if (vec_ok) {
        u32 nvec = dim >> 3;
        const EV128* vx = (const EV128*)row_in;
        EV128* vo = (EV128*)row_out;
        float sum_sq = 0.0f;
        if (nvec <= blockDim.x * 4u) {
            EV128 cache[4];
            u32 k = 0u;
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                EV128 xv = vx[v];
                cache[k++] = xv;
                float a0 = bf16_lo_to_f32(xv.w0), a1 = bf16_hi_to_f32(xv.w0);
                float a2 = bf16_lo_to_f32(xv.w1), a3 = bf16_hi_to_f32(xv.w1);
                float a4 = bf16_lo_to_f32(xv.w2), a5 = bf16_hi_to_f32(xv.w2);
                float a6 = bf16_lo_to_f32(xv.w3), a7 = bf16_hi_to_f32(xv.w3);
                sum_sq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
            }
            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0u) s_warps[warp] = sum_sq;
            __syncthreads();
            float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
            if (warp == 0u) {
                total_sq = warp_reduce_sum(total_sq);
                if (lane == 0u) s_warps[0] = rsqrtf(total_sq + eps);
            }
            __syncthreads();
            float inv = s_warps[0];
            k = 0u;
            for (u32 v = tid; v < nvec; v += blockDim.x) {
                EV128 xv = cache[k++];
                EV128 ov;
                ov.w0 = f32x2_to_bf16x2(bf16_lo_to_f32(xv.w0) * inv, bf16_hi_to_f32(xv.w0) * inv);
                ov.w1 = f32x2_to_bf16x2(bf16_lo_to_f32(xv.w1) * inv, bf16_hi_to_f32(xv.w1) * inv);
                ov.w2 = f32x2_to_bf16x2(bf16_lo_to_f32(xv.w2) * inv, bf16_hi_to_f32(xv.w2) * inv);
                ov.w3 = f32x2_to_bf16x2(bf16_lo_to_f32(xv.w3) * inv, bf16_hi_to_f32(xv.w3) * inv);
                vo[v] = ov;
            }
            return;
        }
    }

    float sum_sq = 0.0f;
    for (u32 c = tid; c < dim; c += blockDim.x) {
        float v = bf16_to_f32(row_in[c]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        s_warps[warp] = sum_sq;
    }
    __syncthreads();

    float total_sq = (tid < num_warps) ? s_warps[tid] : 0.0f;
    if (warp == 0u) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            s_warps[0] = rsqrtf(total_sq + eps);
        }
    }
    __syncthreads();

    float inv = s_warps[0];
    for (u32 c = tid; c < dim; c += blockDim.x) {
        row_out[c] = f32_to_bf16_rn(bf16_to_f32(row_in[c]) * inv);
    }
}
