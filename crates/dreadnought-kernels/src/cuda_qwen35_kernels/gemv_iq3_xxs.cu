// NVRTC standalone Batched GEMV kernel for GGML IQ3_XXS (98 bytes / 256
// elements). 4 warps/block, 32-lane cooperative, __shared__ LUT cache, 100%
// register-resident (zero .local spills).

extern "C" __global__ void
dn_q35_gemv_iq3_xxs_f32(const float *__restrict__ x,
                        const unsigned char *__restrict__ w,
                        float *__restrict__ y, int K, int N,
                        const unsigned int *__restrict__ iq3xxs_grid,
                        const unsigned char *__restrict__ ksigns_iq2xs, int B) {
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
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 98ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 98ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned int aux32 = dn_q35_read_u32_le(blk + 66 + ib32 * 4);
    const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;

    const unsigned char signs = sh_signs[(aux32 >> (7 * l)) & 127U];
    const unsigned char *qs = blk + 2 + ib32 * 8 + 2 * l;
    const unsigned int g1 = sh_grid[qs[0]];
    const unsigned int g2 = sh_grid[qs[1]];

    const float w0 = (float)((g1 >> 0) & 0xFFU) * ((signs & 1u) ? -db : db);
    const float w1 = (float)((g1 >> 8) & 0xFFU) * ((signs & 2u) ? -db : db);
    const float w2 = (float)((g1 >> 16) & 0xFFU) * ((signs & 4u) ? -db : db);
    const float w3 = (float)((g1 >> 24) & 0xFFU) * ((signs & 8u) ? -db : db);
    const float w4 = (float)((g2 >> 0) & 0xFFU) * ((signs & 16u) ? -db : db);
    const float w5 = (float)((g2 >> 8) & 0xFFU) * ((signs & 32u) ? -db : db);
    const float w6 = (float)((g2 >> 16) & 0xFFU) * ((signs & 64u) ? -db : db);
    const float w7 = (float)((g2 >> 24) & 0xFFU) * ((signs & 128u) ? -db : db);

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
