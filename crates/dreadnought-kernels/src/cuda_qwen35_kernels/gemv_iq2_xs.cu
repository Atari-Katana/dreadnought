// GGML IQ2_XS Batched GEMV kernel (74 bytes / 256 elements), 100%
// register-resident, B <= 8.

extern "C" __global__ void
dn_q35_gemv_iq2_xs_f32(const float *__restrict__ x,
                       const unsigned char *__restrict__ w,
                       float *__restrict__ y, int K, int N,
                       const unsigned long long *__restrict__ iq2xs_grid,
                       const unsigned char *__restrict__ ksigns_iq2xs, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = (int)threadIdx.x & 31;
  const int ib32 = lane >> 2;
  const int l = lane & 3;

  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 74ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 74ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned char sc = blk[66 + ib32];
    const float dl =
        d * (0.5f + (float)(l < 2 ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;

    const unsigned short q = dn_q35_read_u16_le(blk + 2 + lane * 2);
    const unsigned long long grid = iq2xs_grid[q & 511u];
    const unsigned char sb = ksigns_iq2xs[q >> 9];

    const float w0 =
        (float)((unsigned int)((grid >> 0) & 0xFFULL)) * ((sb & 1u) ? -dl : dl);
    const float w1 =
        (float)((unsigned int)((grid >> 8) & 0xFFULL)) * ((sb & 2u) ? -dl : dl);
    const float w2 = (float)((unsigned int)((grid >> 16) & 0xFFULL)) *
                     ((sb & 4u) ? -dl : dl);
    const float w3 = (float)((unsigned int)((grid >> 24) & 0xFFULL)) *
                     ((sb & 8u) ? -dl : dl);
    const float w4 = (float)((unsigned int)((grid >> 32) & 0xFFULL)) *
                     ((sb & 16u) ? -dl : dl);
    const float w5 = (float)((unsigned int)((grid >> 40) & 0xFFULL)) *
                     ((sb & 32u) ? -dl : dl);
    const float w6 = (float)((unsigned int)((grid >> 48) & 0xFFULL)) *
                     ((sb & 64u) ? -dl : dl);
    const float w7 = (float)((unsigned int)((grid >> 56) & 0xFFULL)) *
                     ((sb & 128u) ? -dl : dl);

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
