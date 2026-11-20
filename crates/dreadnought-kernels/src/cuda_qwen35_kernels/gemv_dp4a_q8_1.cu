// Standalone NVRTC CUDA kernels for Q8_1 activation quantization and __dp4a INT8
// quantized GEMV (IQ3_XXS, IQ3_S, Q8_0, Q4_K), supporting B <= 8 with specialized
// B == 1 and B == 4 register-resident fast paths.
// Relies on common_math.cu helpers (dn_q35_dp4a, DN_Q35_SIGN4_XOR, DN_Q35_SIGN4_ADD, etc.).

// Quantizes FP32 activations x[total_blocks * 32] into split Q8_1 format:
//   out_q8[total_blocks * 8]  : packed int32 (4 x int8 per int32)
//   out_ds[total_blocks]      : float2 { d = amax / 127.0f, s = d * sum(q_i) }
// Launch: grid = (B * (K / 32), 1, 1), block = (32, 1, 1)
extern "C" __global__ void dn_q35_quantize_q8_1_f32(
    const float* __restrict__ x,
    int* __restrict__ out_q8,
    float2* __restrict__ out_ds,
    int total_blocks
) {
    const int blk = (int)blockIdx.x;
    if (blk >= total_blocks) {
        return;
    }
    const int lane = (int)threadIdx.x;
    const float v = __ldg(x + (unsigned long long)blk * 32ULL + (unsigned long long)lane);

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    float sum_q = dn_q35_warp_sum((float)q);
    if (lane == 0) {
        out_ds[blk] = make_float2(d, d * sum_q);
    }

    // Pack 4 consecutive lanes into 1 int32 via warp shuffle
    const unsigned int q_byte = (unsigned int)(q & 0xFF);
    const unsigned int q1 = __shfl_down_sync(0xffffffffu, q_byte, 1);
    const unsigned int q2 = __shfl_down_sync(0xffffffffu, q_byte, 2);
    const unsigned int q3 = __shfl_down_sync(0xffffffffu, q_byte, 3);
    if ((lane & 3) == 0) {
        const unsigned int packed = q_byte | (q1 << 8) | (q2 << 16) | (q3 << 24);
        out_q8[(unsigned long long)blk * 8ULL + (unsigned long long)(lane >> 2)] = (int)packed;
    }
}

// ============================================================================
// IQ3_XXS x Q8_1 (__dp4a) — 98 bytes / 256 elements, 4 warps/block
// ============================================================================
extern "C" __global__ void dn_q35_gemv_iq3_xxs_q8_1_f32(
    const int* __restrict__ act_q8,
    const float2* __restrict__ act_ds,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int K,
    int N,
    const unsigned int* __restrict__ iq3xxs_grid,
    const unsigned char* __restrict__ ksigns_iq2xs,
    int B
) {
    __shared__ unsigned int sh_grid[256];
    __shared__ unsigned char sh_signs[128];
    const int tid = (int)threadIdx.x;
    sh_grid[tid] = iq3xxs_grid[tid];
    sh_grid[tid + 128] = iq3xxs_grid[tid + 128];
    sh_signs[tid] = ksigns_iq2xs[tid];
    __syncthreads();

    const int row = (int)blockIdx.x * 4 + (tid >> 5);
    if (row >= N) {
        return;
    }

    const int lane = tid & 31;
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const int num_blocks = K >> 8;
    const unsigned long long k_q8_stride = (unsigned long long)(K >> 2);
    const unsigned long long k_ds_stride = (unsigned long long)(K >> 5);
    const unsigned char* row_w =
        w + (unsigned long long)row * (unsigned long long)num_blocks * 98ULL;

    #define _IQ3_XXS_DP4A_UNPACK \
        const unsigned char* blk = row_w + (unsigned long long)b * 98ULL; \
        const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk)); \
        const unsigned int aux32 = dn_q35_read_u32_le(blk + 66 + ib32 * 4); \
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f; \
        const unsigned char signs = sh_signs[(aux32 >> (7 * l)) & 127U]; \
        const unsigned char* qs = blk + 2 + ib32 * 8 + 2 * l; \
        const unsigned int g1 = sh_grid[qs[0]]; \
        const unsigned int g2 = sh_grid[qs[1]]; \
        const unsigned int s1 = (unsigned int)(signs & 15u); \
        const unsigned int s2 = (unsigned int)(signs >> 4); \
        const int w1 = dn_q35_neg4_nonzero(g1, s1); \
        const int w2 = dn_q35_neg4_nonzero(g2, s2); \
        const unsigned long long q8_off = (unsigned long long)b * 64ULL + (unsigned long long)(lane * 2); \
        const unsigned long long ds_off = (unsigned long long)b * 8ULL + (unsigned long long)ib32;

    #define _IQ3_XXS_DP4A_ACC(t, acc_var) \
        { \
            const int2 _x2 = __ldg((const int2*)(act_q8 + (unsigned long long)(t) * k_q8_stride + q8_off)); \
            int _dot = dn_q35_dp4a(w1, _x2.x, 0); \
            _dot = dn_q35_dp4a(w2, _x2.y, _dot); \
            const float _xd = __ldg(&act_ds[(unsigned long long)(t) * k_ds_stride + ds_off].x); \
            acc_var = fmaf(db * _xd, (float)_dot, acc_var); \
        }

    if (B == 1) {
        float a0 = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_XXS_DP4A_UNPACK
            _IQ3_XXS_DP4A_ACC(0, a0)
        }
        const float s = dn_q35_warp_sum(a0);
        if (lane == 0) y[row] = s;
    } else if (B == 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_XXS_DP4A_UNPACK
            _IQ3_XXS_DP4A_ACC(0, a0)
            _IQ3_XXS_DP4A_ACC(1, a1)
            _IQ3_XXS_DP4A_ACC(2, a2)
            _IQ3_XXS_DP4A_ACC(3, a3)
        }
        DN_BATCH_STORE_ONE(0, a0, y, N, row, lane)
        DN_BATCH_STORE_ONE(1, a1, y, N, row, lane)
        DN_BATCH_STORE_ONE(2, a2, y, N, row, lane)
        DN_BATCH_STORE_ONE(3, a3, y, N, row, lane)
    } else {
        DN_BATCH_ACC_INIT
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_XXS_DP4A_UNPACK
            _IQ3_XXS_DP4A_ACC(0, a0)
            if (B > 1) { _IQ3_XXS_DP4A_ACC(1, a1) }
            if (B > 2) { _IQ3_XXS_DP4A_ACC(2, a2) }
            if (B > 3) { _IQ3_XXS_DP4A_ACC(3, a3) }
            if (B > 4) { _IQ3_XXS_DP4A_ACC(4, a4) }
            if (B > 5) { _IQ3_XXS_DP4A_ACC(5, a5) }
            if (B > 6) { _IQ3_XXS_DP4A_ACC(6, a6) }
            if (B > 7) { _IQ3_XXS_DP4A_ACC(7, a7) }
        }
        DN_BATCH_STORE_ALL(y, N, row, lane);
    }

    #undef _IQ3_XXS_DP4A_UNPACK
    #undef _IQ3_XXS_DP4A_ACC
}

// ============================================================================
// IQ3_S x Q8_1 (__dp4a) — 110 bytes / 256 elements, 4 warps/block
// ============================================================================
extern "C" __global__ void dn_q35_gemv_iq3_s_q8_1_f32(
    const int* __restrict__ act_q8,
    const float2* __restrict__ act_ds,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int K,
    int N,
    const unsigned int* __restrict__ iq3s_grid,
    int B
) {
    __shared__ unsigned int sh_grid[512];
    const int tid = (int)threadIdx.x;
    sh_grid[tid] = iq3s_grid[tid];
    sh_grid[tid + 128] = iq3s_grid[tid + 128];
    sh_grid[tid + 256] = iq3s_grid[tid + 256];
    sh_grid[tid + 384] = iq3s_grid[tid + 384];
    __syncthreads();

    const int row = (int)blockIdx.x * 4 + (tid >> 5);
    if (row >= N) {
        return;
    }

    const int lane = tid & 31;
    const int ib32 = lane >> 2;
    const int pair = lane >> 3;
    const int half = (lane >> 2) & 1;
    const int l = lane & 3;
    const int num_blocks = K >> 8;
    const unsigned long long k_q8_stride = (unsigned long long)(K >> 2);
    const unsigned long long k_ds_stride = (unsigned long long)(K >> 5);
    const unsigned char* row_w =
        w + (unsigned long long)row * (unsigned long long)num_blocks * 110ULL;

    #define _IQ3_S_DP4A_UNPACK \
        const unsigned char* blk = row_w + (unsigned long long)b * 110ULL; \
        const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk)); \
        const unsigned char sc = blk[106 + pair]; \
        const float db = d * (float)(1 + 2 * (int)(half == 0 ? (sc & 0x0F) : (sc >> 4))); \
        const unsigned int qh = (unsigned int)blk[66 + pair * 2 + half]; \
        const unsigned char* qs = blk + 2 + pair * 16 + half * 8 + 2 * l; \
        const unsigned char sign_byte = blk[74 + pair * 8 + half * 4 + l]; \
        const unsigned int idx1 = (unsigned int)qs[0] | ((qh << (8 - 2 * l)) & 256u); \
        const unsigned int idx2 = (unsigned int)qs[1] | ((qh << (7 - 2 * l)) & 256u); \
        const unsigned int g1 = sh_grid[idx1]; \
        const unsigned int g2 = sh_grid[idx2]; \
        const unsigned int s1 = (unsigned int)(sign_byte & 15u); \
        const unsigned int s2 = (unsigned int)(sign_byte >> 4); \
        const int w1 = dn_q35_neg4_nonzero(g1, s1); \
        const int w2 = dn_q35_neg4_nonzero(g2, s2); \
        const unsigned long long q8_off = (unsigned long long)b * 64ULL + (unsigned long long)(lane * 2); \
        const unsigned long long ds_off = (unsigned long long)b * 8ULL + (unsigned long long)ib32;

    #define _IQ3_S_DP4A_ACC(t, acc_var) \
        { \
            const int2 _x2 = __ldg((const int2*)(act_q8 + (unsigned long long)(t) * k_q8_stride + q8_off)); \
            int _dot = dn_q35_dp4a(w1, _x2.x, 0); \
            _dot = dn_q35_dp4a(w2, _x2.y, _dot); \
            const float _xd = __ldg(&act_ds[(unsigned long long)(t) * k_ds_stride + ds_off].x); \
            acc_var = fmaf(db * _xd, (float)_dot, acc_var); \
        }

    if (B == 1) {
        float a0 = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_S_DP4A_UNPACK
            _IQ3_S_DP4A_ACC(0, a0)
        }
        const float s = dn_q35_warp_sum(a0);
        if (lane == 0) y[row] = s;
    } else if (B == 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_S_DP4A_UNPACK
            _IQ3_S_DP4A_ACC(0, a0)
            _IQ3_S_DP4A_ACC(1, a1)
            _IQ3_S_DP4A_ACC(2, a2)
            _IQ3_S_DP4A_ACC(3, a3)
        }
        DN_BATCH_STORE_ONE(0, a0, y, N, row, lane)
        DN_BATCH_STORE_ONE(1, a1, y, N, row, lane)
        DN_BATCH_STORE_ONE(2, a2, y, N, row, lane)
        DN_BATCH_STORE_ONE(3, a3, y, N, row, lane)
    } else {
        DN_BATCH_ACC_INIT
        for (int b = 0; b < num_blocks; ++b) {
            _IQ3_S_DP4A_UNPACK
            _IQ3_S_DP4A_ACC(0, a0)
            if (B > 1) { _IQ3_S_DP4A_ACC(1, a1) }
            if (B > 2) { _IQ3_S_DP4A_ACC(2, a2) }
            if (B > 3) { _IQ3_S_DP4A_ACC(3, a3) }
            if (B > 4) { _IQ3_S_DP4A_ACC(4, a4) }
            if (B > 5) { _IQ3_S_DP4A_ACC(5, a5) }
            if (B > 6) { _IQ3_S_DP4A_ACC(6, a6) }
            if (B > 7) { _IQ3_S_DP4A_ACC(7, a7) }
        }
        DN_BATCH_STORE_ALL(y, N, row, lane);
    }

    #undef _IQ3_S_DP4A_UNPACK
    #undef _IQ3_S_DP4A_ACC
}

// ============================================================================
// Q8_0 x Q8_1 (__dp4a) — 34 bytes / 32 elements, 4 warps/block
// 4 blocks in parallel per warp (8 lanes per 32-elem block = 1 int32 = 4 int8/lane).
// ============================================================================
extern "C" __global__ void dn_q35_gemv_q8_0_q8_1_f32(
    const int* __restrict__ act_q8,
    const float2* __restrict__ act_ds,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int K,
    int N,
    int B
) {
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= N) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int b_lane = lane >> 3;  // 0..3
    const int q_idx = lane & 7;    // 0..7 (each is 4 int8s)
    const int num_blocks = K >> 5;
    const unsigned long long k_q8_stride = (unsigned long long)(K >> 2);
    const unsigned long long k_ds_stride = (unsigned long long)(K >> 5);
    const unsigned char* row_w =
        w + (unsigned long long)row * (unsigned long long)num_blocks * 34ULL;

    #define _Q8_0_DP4A_ACC(t, acc_var) \
        { \
            const int _x4 = __ldg(act_q8 + (unsigned long long)(t) * k_q8_stride + q8_off); \
            const int _dot = dn_q35_dp4a(w4, _x4, 0); \
            const float _xd = __ldg(&act_ds[(unsigned long long)(t) * k_ds_stride + (unsigned long long)b].x); \
            acc_var = fmaf(d * _xd, (float)_dot, acc_var); \
        }

    if (B == 1) {
        float a0 = 0.0f;
        for (int b = b_lane; b < num_blocks; b += 4) {
            const unsigned char* blk = row_w + (unsigned long long)b * 34ULL;
            const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
            const int w4 = (int)dn_q35_read_u32_le(blk + 2 + q_idx * 4);
            const unsigned long long q8_off = (unsigned long long)b * 8ULL + (unsigned long long)q_idx;
            _Q8_0_DP4A_ACC(0, a0)
        }
        const float s = dn_q35_warp_sum(a0);
        if (lane == 0) y[row] = s;
    } else if (B == 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = b_lane; b < num_blocks; b += 4) {
            const unsigned char* blk = row_w + (unsigned long long)b * 34ULL;
            const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
            const int w4 = (int)dn_q35_read_u32_le(blk + 2 + q_idx * 4);
            const unsigned long long q8_off = (unsigned long long)b * 8ULL + (unsigned long long)q_idx;
            _Q8_0_DP4A_ACC(0, a0)
            _Q8_0_DP4A_ACC(1, a1)
            _Q8_0_DP4A_ACC(2, a2)
            _Q8_0_DP4A_ACC(3, a3)
        }
        DN_BATCH_STORE_ONE(0, a0, y, N, row, lane)
        DN_BATCH_STORE_ONE(1, a1, y, N, row, lane)
        DN_BATCH_STORE_ONE(2, a2, y, N, row, lane)
        DN_BATCH_STORE_ONE(3, a3, y, N, row, lane)
    } else {
        DN_BATCH_ACC_INIT
        for (int b = b_lane; b < num_blocks; b += 4) {
            const unsigned char* blk = row_w + (unsigned long long)b * 34ULL;
            const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
            const int w4 = (int)dn_q35_read_u32_le(blk + 2 + q_idx * 4);
            const unsigned long long q8_off = (unsigned long long)b * 8ULL + (unsigned long long)q_idx;
            _Q8_0_DP4A_ACC(0, a0)
            if (B > 1) { _Q8_0_DP4A_ACC(1, a1) }
            if (B > 2) { _Q8_0_DP4A_ACC(2, a2) }
            if (B > 3) { _Q8_0_DP4A_ACC(3, a3) }
            if (B > 4) { _Q8_0_DP4A_ACC(4, a4) }
            if (B > 5) { _Q8_0_DP4A_ACC(5, a5) }
            if (B > 6) { _Q8_0_DP4A_ACC(6, a6) }
            if (B > 7) { _Q8_0_DP4A_ACC(7, a7) }
        }
        DN_BATCH_STORE_ALL(y, N, row, lane);
    }

    #undef _Q8_0_DP4A_ACC
}

// ============================================================================
// Q4_K x Q8_1 (__dp4a) — 144 bytes / 256 elements, 4 warps/block
// 32 lanes = 8 sub-blocks (ib32 = lane>>2) x 4 lanes (l4 = lane&3, 8 elems/lane).
// ============================================================================
extern "C" __global__ void dn_q35_gemv_q4_k_q8_1_f32(
    const int* __restrict__ act_q8,
    const float2* __restrict__ act_ds,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int K,
    int N,
    int B
) {
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= N) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int ib32 = lane >> 2;    // 0..7
    const int l4 = lane & 3;       // 0..3
    const int chunk = ib32 >> 1;   // 0..3
    const int half = ib32 & 1;     // 0 = low nibble, 1 = high nibble
    const int super_blocks = K >> 8;
    const unsigned long long k_q8_stride = (unsigned long long)(K >> 2);
    const unsigned long long k_ds_stride = (unsigned long long)(K >> 5);
    const unsigned char* row_w =
        w + (unsigned long long)row * (unsigned long long)super_blocks * 144ULL;

    #define _Q4_K_DP4A_UNPACK \
        const unsigned char* blk = row_w + (unsigned long long)sb * 144ULL; \
        const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk)); \
        const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2)); \
        unsigned char sc = 0, m = 0; \
        dn_q35_unpack_k4_scale_min(ib32, blk + 4, &sc, &m); \
        const float d_sc = d * (float)sc; \
        const float dm_m = (l4 == 0) ? (dmin * (float)m) : 0.0f; \
        const unsigned char* qp = blk + 16 + chunk * 32 + l4 * 8; \
        const unsigned int raw0 = dn_q35_read_u32_le(qp); \
        const unsigned int raw1 = dn_q35_read_u32_le(qp + 4); \
        const int w1 = (int)(half == 0 ? (raw0 & 0x0F0F0F0Fu) : ((raw0 >> 4) & 0x0F0F0F0Fu)); \
        const int w2 = (int)(half == 0 ? (raw1 & 0x0F0F0F0Fu) : ((raw1 >> 4) & 0x0F0F0F0Fu)); \
        const unsigned long long q8_off = (unsigned long long)sb * 64ULL + (unsigned long long)(lane * 2); \
        const unsigned long long ds_off = (unsigned long long)sb * 8ULL + (unsigned long long)ib32;

    #define _Q4_K_DP4A_ACC(t, acc_var) \
        { \
            const int2 _x2 = __ldg((const int2*)(act_q8 + (unsigned long long)(t) * k_q8_stride + q8_off)); \
            int _dot = dn_q35_dp4a(w1, _x2.x, 0); \
            _dot = dn_q35_dp4a(w2, _x2.y, _dot); \
            const float2 _ds = __ldg(&act_ds[(unsigned long long)(t) * k_ds_stride + ds_off]); \
            acc_var = fmaf(d_sc * _ds.x, (float)_dot, fmaf(-dm_m, _ds.y, acc_var)); \
        }

    if (B == 1) {
        float a0 = 0.0f;
        for (int sb = 0; sb < super_blocks; ++sb) {
            _Q4_K_DP4A_UNPACK
            _Q4_K_DP4A_ACC(0, a0)
        }
        const float s = dn_q35_warp_sum(a0);
        if (lane == 0) y[row] = s;
    } else if (B == 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int sb = 0; sb < super_blocks; ++sb) {
            _Q4_K_DP4A_UNPACK
            _Q4_K_DP4A_ACC(0, a0)
            _Q4_K_DP4A_ACC(1, a1)
            _Q4_K_DP4A_ACC(2, a2)
            _Q4_K_DP4A_ACC(3, a3)
        }
        DN_BATCH_STORE_ONE(0, a0, y, N, row, lane)
        DN_BATCH_STORE_ONE(1, a1, y, N, row, lane)
        DN_BATCH_STORE_ONE(2, a2, y, N, row, lane)
        DN_BATCH_STORE_ONE(3, a3, y, N, row, lane)
    } else {
        DN_BATCH_ACC_INIT
        for (int sb = 0; sb < super_blocks; ++sb) {
            _Q4_K_DP4A_UNPACK
            _Q4_K_DP4A_ACC(0, a0)
            if (B > 1) { _Q4_K_DP4A_ACC(1, a1) }
            if (B > 2) { _Q4_K_DP4A_ACC(2, a2) }
            if (B > 3) { _Q4_K_DP4A_ACC(3, a3) }
            if (B > 4) { _Q4_K_DP4A_ACC(4, a4) }
            if (B > 5) { _Q4_K_DP4A_ACC(5, a5) }
            if (B > 6) { _Q4_K_DP4A_ACC(6, a6) }
            if (B > 7) { _Q4_K_DP4A_ACC(7, a7) }
        }
        DN_BATCH_STORE_ALL(y, N, row, lane);
    }

    #undef _Q4_K_DP4A_UNPACK
    #undef _Q4_K_DP4A_ACC
}
