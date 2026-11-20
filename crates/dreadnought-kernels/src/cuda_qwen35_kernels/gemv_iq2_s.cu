// GGML IQ2_S Batched GEMV kernel (82 bytes / 256 elements), 100%
// register-resident, B <= 8.

extern "C" __global__ void
dn_q35_gemv_iq2_s_f32(const float *__restrict__ x,
                      const unsigned char *__restrict__ w,
                      float *__restrict__ y, int K, int N,
                      const unsigned long long *__restrict__ iq2s_grid, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int ib32 = lane >> 2;
  const int l = lane & 3;
  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 82ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 82ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned char sc = blk[74 + ib32];
    const float dl =
        d * (0.5f + (float)(l < 2 ? (sc & 0x0F) : (sc >> 4))) * 0.25f;

    const unsigned int qh_b = (unsigned int)blk[66 + ib32];
    const unsigned int idx = ((unsigned int)blk[2 + ib32 * 4 + l]) |
                             ((qh_b << (8 - 2 * l)) & 0x300U);
    const unsigned long long grid = iq2s_grid[idx];
    const unsigned char sb = blk[34 + ib32 * 4 + l];

    const float w0 = (float)((unsigned char)((grid >> 0) & 0xFFULL)) *
                     ((sb & 1u) ? -dl : dl);
    const float w1 = (float)((unsigned char)((grid >> 8) & 0xFFULL)) *
                     ((sb & 2u) ? -dl : dl);
    const float w2 = (float)((unsigned char)((grid >> 16) & 0xFFULL)) *
                     ((sb & 4u) ? -dl : dl);
    const float w3 = (float)((unsigned char)((grid >> 24) & 0xFFULL)) *
                     ((sb & 8u) ? -dl : dl);
    const float w4 = (float)((unsigned char)((grid >> 32) & 0xFFULL)) *
                     ((sb & 16u) ? -dl : dl);
    const float w5 = (float)((unsigned char)((grid >> 40) & 0xFFULL)) *
                     ((sb & 32u) ? -dl : dl);
    const float w6 = (float)((unsigned char)((grid >> 48) & 0xFFULL)) *
                     ((sb & 64u) ? -dl : dl);
    const float w7 = (float)((unsigned char)((grid >> 56) & 0xFFULL)) *
                     ((sb & 128u) ? -dl : dl);

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
