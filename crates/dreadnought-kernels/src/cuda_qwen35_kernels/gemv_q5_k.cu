// Standalone NVRTC CUDA kernel for GGML Q5_K Batched GEMV (176 bytes / 256
// elements), 100% register-resident, B <= 8.

extern "C" __global__ void
dn_q35_gemv_q5_k_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 176ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 176ULL;
    const unsigned long long sb_off = (unsigned long long)b * 256ULL;

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const float min = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 2));
    const unsigned char *scales = blk + 4;
    const unsigned char qh_val = blk[16 + lane];
    const unsigned char *qs = blk + 48;

    unsigned int u1 = 1u;
    unsigned int u2 = 2u;
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      unsigned char sc1 = 0, m1_u = 0, sc2 = 0, m2_u = 0;
      dn_q35_unpack_k4_scale_min(chunk * 2, scales, &sc1, &m1_u);
      dn_q35_unpack_k4_scale_min(chunk * 2 + 1, scales, &sc2, &m2_u);

      const unsigned char ql_val = qs[chunk * 32 + lane];
      const int q_lo = (int)(ql_val & 0x0Fu) + ((qh_val & u1) != 0u ? 16 : 0);
      const int q_hi = (int)(ql_val >> 4) + ((qh_val & u2) != 0u ? 16 : 0);
      const float w_lo = (d * (float)sc1) * (float)q_lo - (min * (float)m1_u);
      const float w_hi = (d * (float)sc2) * (float)q_hi - (min * (float)m2_u);
      const unsigned long long off_lo =
          sb_off + (unsigned long long)(chunk * 64 + lane);

#define _Q5K_ONE(t, av)                                                        \
  if (B > (t)) {                                                               \
    const float *_xt =                                                         \
        x + (unsigned long long)(t) * (unsigned long long)K + off_lo;          \
    av += w_lo * _xt[0] + w_hi * _xt[32];                                      \
  }
      _Q5K_ONE(0, a0);
      if (B > 1) {
        _Q5K_ONE(1, a1);
        _Q5K_ONE(2, a2);
        _Q5K_ONE(3, a3);
        if (B > 4) {
          _Q5K_ONE(4, a4);
          _Q5K_ONE(5, a5);
          _Q5K_ONE(6, a6);
          _Q5K_ONE(7, a7);
        }
      }
#undef _Q5K_ONE

      u1 <<= 2;
      u2 <<= 2;
    }
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
