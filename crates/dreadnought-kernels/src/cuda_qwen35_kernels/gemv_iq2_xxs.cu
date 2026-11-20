// GGML IQ2_XXS Batched GEMV kernel (66 bytes / 256 elements), 100%
// register-resident, B <= 8.

extern "C" __global__ void
dn_q35_gemv_iq2_xxs_f32(const float *__restrict__ x,
                        const unsigned char *__restrict__ w,
                        float *__restrict__ y, int K, int N,
                        const unsigned long long *__restrict__ iq2xxs_grid,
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
      w + (unsigned long long)row * (unsigned long long)num_blocks * 66ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 66ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned char *grp = blk + 2 + ib32 * 8;
    const unsigned int aux1 = dn_q35_read_u32_le(grp + 4);
    const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;

    const unsigned long long grid = iq2xxs_grid[grp[l]];
    const unsigned char sb = ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];

    const float w0 =
        (float)((unsigned int)((grid >> 0) & 0xFFULL)) * ((sb & 1u) ? -db : db);
    const float w1 =
        (float)((unsigned int)((grid >> 8) & 0xFFULL)) * ((sb & 2u) ? -db : db);
    const float w2 = (float)((unsigned int)((grid >> 16) & 0xFFULL)) *
                     ((sb & 4u) ? -db : db);
    const float w3 = (float)((unsigned int)((grid >> 24) & 0xFFULL)) *
                     ((sb & 8u) ? -db : db);
    const float w4 = (float)((unsigned int)((grid >> 32) & 0xFFULL)) *
                     ((sb & 16u) ? -db : db);
    const float w5 = (float)((unsigned int)((grid >> 40) & 0xFFULL)) *
                     ((sb & 32u) ? -db : db);
    const float w6 = (float)((unsigned int)((grid >> 48) & 0xFFULL)) *
                     ((sb & 64u) ? -db : db);
    const float w7 = (float)((unsigned int)((grid >> 56) & 0xFFULL)) *
                     ((sb & 128u) ? -db : db);

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
