// Standalone NVRTC CUDA kernels for standard embedding lookup and
// dense/standard quantized warp-per-row GEMV (F32, F16, Q8_0, Q4_K, Q6_K).
// Assumes helper device functions from common_math.cu are already present in
// the same NVRTC translation unit (no #include directives).

// Token embedding lookup + dequantization.
// dtype_code: 0=F32, 1=F16, 2=BF16, 3=Q8_0 (34B/32), 4=Q4_K (144B/256), 5=Q6_K
// (210B/256). Launched with 1 block of 256 threads (also supports multi-block
// grid-stride).
extern "C" __global__ void
dn_q35_embed_std_f32(const unsigned char *__restrict__ w, int dtype_code,
                     unsigned int token_id, float *__restrict__ out,
                     int hidden_size) {
  const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = (int)(blockDim.x * gridDim.x);

  switch (dtype_code) {
  case 0: { // F32
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)hidden_size * 4ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      out[i] = __uint_as_float(
          dn_q35_read_u32_le(row + (unsigned long long)i * 4ULL));
    }
    break;
  }
  case 1: { // F16
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)hidden_size * 2ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      out[i] = dn_q35_f16_to_f32(
          dn_q35_read_u16_le(row + (unsigned long long)i * 2ULL));
    }
    break;
  }
  case 2: { // BF16
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)hidden_size * 2ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      const unsigned short bits =
          dn_q35_read_u16_le(row + (unsigned long long)i * 2ULL);
      out[i] = __uint_as_float(((unsigned int)bits) << 16);
    }
    break;
  }
  case 3: { // Q8_0 (34 bytes per 32 elements)
    const int num_blocks = hidden_size / 32;
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)num_blocks * 34ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      const int b = i >> 5;
      const int l = i & 31;
      const unsigned char *blk = row + (unsigned long long)b * 34ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const signed char q = (signed char)blk[2 + l];
      out[i] = d * (float)q;
    }
    break;
  }
  case 4: { // Q4_K (144 bytes per 256 elements)
    const int num_blocks = hidden_size / 256;
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)num_blocks * 144ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      const int b = i >> 8;
      const int rem = i & 255;
      const int chunk = rem >> 6;
      const int half = (rem >> 5) & 1;
      const int l = rem & 31;
      const int is = chunk * 2 + half;

      const unsigned char *blk = row + (unsigned long long)b * 144ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2));

      unsigned char sc = 0;
      unsigned char m = 0;
      dn_q35_unpack_k4_scale_min(is, blk + 4, &sc, &m);

      const unsigned char qbyte = blk[16 + chunk * 32 + l];
      const unsigned char q = (half == 0) ? (qbyte & 0x0Fu) : (qbyte >> 4);
      out[i] = (d * (float)sc) * (float)q - (dmin * (float)m);
    }
    break;
  }
  case 5: { // Q6_K (210 bytes per 256 elements)
    const int num_blocks = hidden_size / 256;
    const unsigned char *row = w + (unsigned long long)token_id *
                                       (unsigned long long)num_blocks * 210ULL;
    for (int i = tid; i < hidden_size; i += stride) {
      const int b = i >> 8;
      const int rem = i & 255;
      const int half_idx = rem >> 7;
      const int hrem = rem & 127;
      const int qtr = hrem >> 5;
      const int l = hrem & 31;
      const int is = l >> 4;

      const unsigned char *blk = row + (unsigned long long)b * 210ULL;
      const unsigned char *ql = blk;
      const unsigned char *qh = blk + 128;
      const signed char *scales = (const signed char *)(blk + 192);
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 208));

      const unsigned char ql_byte = ql[half_idx * 64 + (qtr & 1) * 32 + l];
      const unsigned char low_bits =
          (qtr < 2) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
      const unsigned char qh_byte = qh[half_idx * 32 + l];
      const unsigned char high_bits =
          (unsigned char)(((qh_byte >> (qtr * 2)) & 3u) << 4);

      const int q = (int)(low_bits | high_bits) - 32;
      const signed char sc = scales[half_idx * 8 + is + qtr * 2];
      out[i] = d * (float)sc * (float)q;
    }
    break;
  }
  default:
    break;
  }
}

// 4-warp-per-block Batched GEMV: y[t, row] = dot(w[row, :], x[t, :]) for t in
// 0..B (B <= 8) 100% register-resident accumulators (zero .local memory
// spills).

extern "C" __global__ void
dn_q35_gemv_f32_f32(const float *__restrict__ x,
                    const unsigned char *__restrict__ w, float *__restrict__ y,
                    int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)K * 4ULL;

  DN_BATCH_ACC_INIT
  for (int k = lane; k < K; k += 32) {
    const float w_val = __uint_as_float(
        dn_q35_read_u32_le(row_w + (unsigned long long)k * 4ULL));
    const unsigned long long ku = (unsigned long long)k;
    a0 += w_val * x[ku];
    if (B > 1) {
      if (B > 1)
        a1 += w_val * x[1ULL * (unsigned long long)K + ku];
      if (B > 2)
        a2 += w_val * x[2ULL * (unsigned long long)K + ku];
      if (B > 3)
        a3 += w_val * x[3ULL * (unsigned long long)K + ku];
      if (B > 4) {
        if (B > 4)
          a4 += w_val * x[4ULL * (unsigned long long)K + ku];
        if (B > 5)
          a5 += w_val * x[5ULL * (unsigned long long)K + ku];
        if (B > 6)
          a6 += w_val * x[6ULL * (unsigned long long)K + ku];
        if (B > 7)
          a7 += w_val * x[7ULL * (unsigned long long)K + ku];
      }
    }
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}

extern "C" __global__ void
dn_q35_gemv_f16_f32(const float *__restrict__ x,
                    const unsigned char *__restrict__ w, float *__restrict__ y,
                    int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)K * 2ULL;

  DN_BATCH_ACC_INIT
  for (int k = lane; k < K; k += 32) {
    const float w_val = dn_q35_f16_to_f32(
        dn_q35_read_u16_le(row_w + (unsigned long long)k * 2ULL));
    const unsigned long long ku = (unsigned long long)k;
    a0 += w_val * x[ku];
    if (B > 1) {
      if (B > 1)
        a1 += w_val * x[1ULL * (unsigned long long)K + ku];
      if (B > 2)
        a2 += w_val * x[2ULL * (unsigned long long)K + ku];
      if (B > 3)
        a3 += w_val * x[3ULL * (unsigned long long)K + ku];
      if (B > 4) {
        if (B > 4)
          a4 += w_val * x[4ULL * (unsigned long long)K + ku];
        if (B > 5)
          a5 += w_val * x[5ULL * (unsigned long long)K + ku];
        if (B > 6)
          a6 += w_val * x[6ULL * (unsigned long long)K + ku];
        if (B > 7)
          a7 += w_val * x[7ULL * (unsigned long long)K + ku];
      }
    }
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}

extern "C" __global__ void
dn_q35_gemv_q8_0_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int num_blocks = K >> 5;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 34ULL;

  if (B == 1) {
    float a0 = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
      const unsigned char *blk = row_w + (unsigned long long)b * 34ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float w_val = d * (float)((signed char)blk[2 + lane]);
      const unsigned long long x_off =
          (unsigned long long)b * 32ULL + (unsigned long long)lane;
      a0 += w_val * __ldg(x + x_off);
    }
    const float s0 = dn_q35_warp_sum(a0);
    if (lane == 0) {
      y[(unsigned long long)row] = s0;
    }
  } else if (B == 4) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const unsigned long long ku = (unsigned long long)K;
    for (int b = 0; b < num_blocks; ++b) {
      const unsigned char *blk = row_w + (unsigned long long)b * 34ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float w_val = d * (float)((signed char)blk[2 + lane]);
      const unsigned long long x_off =
          (unsigned long long)b * 32ULL + (unsigned long long)lane;
      const float *xb = x + x_off;
      a0 += w_val * __ldg(xb);
      a1 += w_val * __ldg(xb + ku);
      a2 += w_val * __ldg(xb + 2ULL * ku);
      a3 += w_val * __ldg(xb + 3ULL * ku);
    }
    const unsigned long long n_u = (unsigned long long)N;
    const unsigned long long row_u = (unsigned long long)row;
    const float s0 = dn_q35_warp_sum(a0);
    const float s1 = dn_q35_warp_sum(a1);
    const float s2 = dn_q35_warp_sum(a2);
    const float s3 = dn_q35_warp_sum(a3);
    if (lane == 0) {
      y[row_u] = s0;
      y[n_u + row_u] = s1;
      y[2ULL * n_u + row_u] = s2;
      y[3ULL * n_u + row_u] = s3;
    }
  } else {
    DN_BATCH_ACC_INIT
    for (int b = 0; b < num_blocks; ++b) {
      const unsigned char *blk = row_w + (unsigned long long)b * 34ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float w_val = d * (float)((signed char)blk[2 + lane]);
      const unsigned long long x_off =
          (unsigned long long)b * 32ULL + (unsigned long long)lane;
      a0 += w_val * __ldg(x + x_off);
      if (B > 1) {
        if (B > 1)
          a1 += w_val * __ldg(x + 1ULL * (unsigned long long)K + x_off);
        if (B > 2)
          a2 += w_val * __ldg(x + 2ULL * (unsigned long long)K + x_off);
        if (B > 3)
          a3 += w_val * __ldg(x + 3ULL * (unsigned long long)K + x_off);
        if (B > 4) {
          if (B > 4)
            a4 += w_val * __ldg(x + 4ULL * (unsigned long long)K + x_off);
          if (B > 5)
            a5 += w_val * __ldg(x + 5ULL * (unsigned long long)K + x_off);
          if (B > 6)
            a6 += w_val * __ldg(x + 6ULL * (unsigned long long)K + x_off);
          if (B > 7)
            a7 += w_val * __ldg(x + 7ULL * (unsigned long long)K + x_off);
        }
      }
    }

    DN_BATCH_STORE_ALL(y, N, row, lane);
  }
}

extern "C" __global__ void
dn_q35_gemv_q4_k_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int super_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)super_blocks * 144ULL;

  if (B == 1) {
    float a0 = 0.0f;
    for (int sb = 0; sb < super_blocks; ++sb) {
      const unsigned char *blk = row_w + (unsigned long long)sb * 144ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2));
      const unsigned char *scales = blk + 4;
      const unsigned char *qs = blk + 16;
      const unsigned long long sb_off = (unsigned long long)sb * 256ULL;

#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        unsigned char sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        dn_q35_unpack_k4_scale_min(chunk * 2, scales, &sc1, &m1);
        dn_q35_unpack_k4_scale_min(chunk * 2 + 1, scales, &sc2, &m2);

        const unsigned char packed = qs[chunk * 32 + lane];
        const float w_lo =
            (d * (float)sc1) * (float)(packed & 0x0Fu) - (dmin * (float)m1);
        const float w_hi =
            (d * (float)sc2) * (float)(packed >> 4) - (dmin * (float)m2);
        const float *xt =
            x + sb_off + (unsigned long long)(chunk * 64 + lane);
        a0 += w_lo * __ldg(xt) + w_hi * __ldg(xt + 32);
      }
    }
    const float s0 = dn_q35_warp_sum(a0);
    if (lane == 0) {
      y[(unsigned long long)row] = s0;
    }
  } else if (B == 4) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const unsigned long long ku = (unsigned long long)K;
    for (int sb = 0; sb < super_blocks; ++sb) {
      const unsigned char *blk = row_w + (unsigned long long)sb * 144ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2));
      const unsigned char *scales = blk + 4;
      const unsigned char *qs = blk + 16;
      const unsigned long long sb_off = (unsigned long long)sb * 256ULL;

#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        unsigned char sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        dn_q35_unpack_k4_scale_min(chunk * 2, scales, &sc1, &m1);
        dn_q35_unpack_k4_scale_min(chunk * 2 + 1, scales, &sc2, &m2);

        const unsigned char packed = qs[chunk * 32 + lane];
        const float w_lo =
            (d * (float)sc1) * (float)(packed & 0x0Fu) - (dmin * (float)m1);
        const float w_hi =
            (d * (float)sc2) * (float)(packed >> 4) - (dmin * (float)m2);
        const float *xt0 =
            x + sb_off + (unsigned long long)(chunk * 64 + lane);
        const float *xt1 = xt0 + ku;
        const float *xt2 = xt0 + 2ULL * ku;
        const float *xt3 = xt0 + 3ULL * ku;
        a0 += w_lo * __ldg(xt0) + w_hi * __ldg(xt0 + 32);
        a1 += w_lo * __ldg(xt1) + w_hi * __ldg(xt1 + 32);
        a2 += w_lo * __ldg(xt2) + w_hi * __ldg(xt2 + 32);
        a3 += w_lo * __ldg(xt3) + w_hi * __ldg(xt3 + 32);
      }
    }
    const unsigned long long n_u = (unsigned long long)N;
    const unsigned long long row_u = (unsigned long long)row;
    const float s0 = dn_q35_warp_sum(a0);
    const float s1 = dn_q35_warp_sum(a1);
    const float s2 = dn_q35_warp_sum(a2);
    const float s3 = dn_q35_warp_sum(a3);
    if (lane == 0) {
      y[row_u] = s0;
      y[n_u + row_u] = s1;
      y[2ULL * n_u + row_u] = s2;
      y[3ULL * n_u + row_u] = s3;
    }
  } else {
    DN_BATCH_ACC_INIT
    for (int sb = 0; sb < super_blocks; ++sb) {
      const unsigned char *blk = row_w + (unsigned long long)sb * 144ULL;
      const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
      const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2));
      const unsigned char *scales = blk + 4;
      const unsigned char *qs = blk + 16;
      const unsigned long long sb_off = (unsigned long long)sb * 256ULL;

#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        unsigned char sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        dn_q35_unpack_k4_scale_min(chunk * 2, scales, &sc1, &m1);
        dn_q35_unpack_k4_scale_min(chunk * 2 + 1, scales, &sc2, &m2);

        const unsigned char packed = qs[chunk * 32 + lane];
        const float w_lo =
            (d * (float)sc1) * (float)(packed & 0x0Fu) - (dmin * (float)m1);
        const float w_hi =
            (d * (float)sc2) * (float)(packed >> 4) - (dmin * (float)m2);
        const unsigned long long off_lo =
            sb_off + (unsigned long long)(chunk * 64 + lane);
#define _Q4K_ONE(t, av)                                                        \
  if (B > (t)) {                                                               \
    const float *_xt =                                                         \
        x + (unsigned long long)(t) * (unsigned long long)K + off_lo;          \
    av += w_lo * __ldg(_xt) + w_hi * __ldg(_xt + 32);                          \
  }
        _Q4K_ONE(0, a0);
        if (B > 1) {
          _Q4K_ONE(1, a1);
          _Q4K_ONE(2, a2);
          _Q4K_ONE(3, a3);
          if (B > 4) {
            _Q4K_ONE(4, a4);
            _Q4K_ONE(5, a5);
            _Q4K_ONE(6, a6);
            _Q4K_ONE(7, a7);
          }
        }
#undef _Q4K_ONE
      }
    }

    DN_BATCH_STORE_ALL(y, N, row, lane);
  }
}

extern "C" __global__ void
dn_q35_gemv_q6_k_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int super_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)super_blocks * 210ULL;
  const int is = lane >> 4;

  DN_BATCH_ACC_INIT
  for (int sb = 0; sb < super_blocks; ++sb) {
    const unsigned char *blk = row_w + (unsigned long long)sb * 210ULL;
    const unsigned char *ql = blk;
    const unsigned char *qh = blk + 128;
    const signed char *sc = (const signed char *)(blk + 192);
    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 208));
    const unsigned long long sb_off = (unsigned long long)sb * 256ULL;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned char ql0 = ql[h * 64 + lane];
      const unsigned char ql32 = ql[h * 64 + lane + 32];
      const unsigned char qhb = qh[h * 32 + lane];
      const signed char *sch = sc + h * 8;

      const float w1 =
          d * (float)sch[is + 0] *
          (float)((int)((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32);
      const float w2 =
          d * (float)sch[is + 2] *
          (float)((int)((ql32 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
      const float w3 =
          d * (float)sch[is + 4] *
          (float)((int)((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32);
      const float w4 =
          d * (float)sch[is + 6] *
          (float)((int)((ql32 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32);

      const unsigned long long h_off =
          sb_off + (unsigned long long)(h * 128 + lane);
#define _Q6K_ONE(t, av)                                                        \
  if (B > (t)) {                                                               \
    const float *_xt =                                                         \
        x + (unsigned long long)(t) * (unsigned long long)K + h_off;           \
    av += w1 * _xt[0] + w2 * _xt[32] + w3 * _xt[64] + w4 * _xt[96];            \
  }
      _Q6K_ONE(0, a0);
      if (B > 1) {
        _Q6K_ONE(1, a1);
        _Q6K_ONE(2, a2);
        _Q6K_ONE(3, a3);
        if (B > 4) {
          _Q6K_ONE(4, a4);
          _Q6K_ONE(5, a5);
          _Q6K_ONE(6, a6);
          _Q6K_ONE(7, a7);
        }
      }
#undef _Q6K_ONE
    }
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
