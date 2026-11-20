// Standalone NVRTC-compilable Batched GEMV kernel for GGML IQ4_XS (136 bytes /
// 256 elements). 4 warps/block, 32-lane cooperative, 100% register-resident
// (zero .local spills).

extern "C" __global__ void
dn_q35_gemv_iq4_xs_f32(const float *__restrict__ x,
                       const unsigned char *__restrict__ w,
                       float *__restrict__ y, int K, int N,
                       const signed char *__restrict__ kvalues_iq4nl, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = (int)threadIdx.x & 31;
  const int ib = lane >> 2;
  const int j0 = (lane & 3) * 4;

  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 136ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 136ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(ib * 32 + j0);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned short scales_h = dn_q35_read_u16_le(blk + 2);
    const unsigned char *scales_l = blk + 4;
    const int ls = ((int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)) |
                   (((int)((scales_h >> (2 * ib)) & 3U)) << 4);
    const float dl = d * (float)(ls - 32);

    const unsigned char *qs = blk + 8 + ib * 16 + j0;
    const unsigned char q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
    const float wlo0 = dl * (float)kvalues_iq4nl[q0 & 0x0F];
    const float wlo1 = dl * (float)kvalues_iq4nl[q1 & 0x0F];
    const float wlo2 = dl * (float)kvalues_iq4nl[q2 & 0x0F];
    const float wlo3 = dl * (float)kvalues_iq4nl[q3 & 0x0F];
    const float whi0 = dl * (float)kvalues_iq4nl[q0 >> 4];
    const float whi1 = dl * (float)kvalues_iq4nl[q1 >> 4];
    const float whi2 = dl * (float)kvalues_iq4nl[q2 >> 4];
    const float whi3 = dl * (float)kvalues_iq4nl[q3 >> 4];

#define _IQ4_ONE(t, av)                                                        \
  if (B > (t)) {                                                               \
    const float *_xs =                                                         \
        x + (unsigned long long)(t) * (unsigned long long)K + x_off;           \
    const float4 _lo = *((const float4 *)_xs);                                 \
    const float4 _hi = *((const float4 *)(_xs + 16));                          \
    av += wlo0 * _lo.x + wlo1 * _lo.y + wlo2 * _lo.z + wlo3 * _lo.w +          \
          whi0 * _hi.x + whi1 * _hi.y + whi2 * _hi.z + whi3 * _hi.w;           \
  }
    _IQ4_ONE(0, a0);
    if (B > 1) {
      _IQ4_ONE(1, a1);
      _IQ4_ONE(2, a2);
      _IQ4_ONE(3, a3);
      if (B > 4) {
        _IQ4_ONE(4, a4);
        _IQ4_ONE(5, a5);
        _IQ4_ONE(6, a6);
        _IQ4_ONE(7, a7);
      }
    }
#undef _IQ4_ONE
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
