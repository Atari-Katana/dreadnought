// NVRTC standalone Batched GEMV kernel for GGML IQ3_S (110 bytes / 256
// elements). 4 warps/block, 32-lane cooperative, __shared__ LUT cache, 100%
// register-resident (zero .local spills).

extern "C" __global__ void
dn_q35_gemv_iq3_s_f32(const float *__restrict__ x,
                      const unsigned char *__restrict__ w,
                      float *__restrict__ y, int K, int N,
                      const unsigned int *__restrict__ iq3s_grid, int B) {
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
  const int pair = lane >> 3;
  const int half = (lane >> 2) & 1;
  const int l = lane & 3;
  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (unsigned long long)row * (unsigned long long)num_blocks * 110ULL;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (unsigned long long)b * 110ULL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
    const unsigned char sc = blk[106 + pair];
    const float db =
        d * (float)(1 + 2 * (int)(half == 0 ? (sc & 0x0F) : (sc >> 4)));

    const unsigned int qh = (unsigned int)blk[66 + pair * 2 + half];
    const unsigned char *qs = blk + 2 + pair * 16 + half * 8 + 2 * l;
    const unsigned char sign_byte = blk[74 + pair * 8 + half * 4 + l];

    const unsigned int idx1 =
        (unsigned int)qs[0] | ((qh << (8 - 2 * l)) & 256u);
    const unsigned int idx2 =
        (unsigned int)qs[1] | ((qh << (7 - 2 * l)) & 256u);
    const unsigned int g1 = sh_grid[idx1];
    const unsigned int g2 = sh_grid[idx2];

    const float w0 = (float)((g1 >> 0) & 0xFFu) * ((sign_byte & 1u) ? -db : db);
    const float w1 = (float)((g1 >> 8) & 0xFFu) * ((sign_byte & 2u) ? -db : db);
    const float w2 =
        (float)((g1 >> 16) & 0xFFu) * ((sign_byte & 4u) ? -db : db);
    const float w3 =
        (float)((g1 >> 24) & 0xFFu) * ((sign_byte & 8u) ? -db : db);
    const float w4 =
        (float)((g2 >> 0) & 0xFFu) * ((sign_byte & 16u) ? -db : db);
    const float w5 =
        (float)((g2 >> 8) & 0xFFu) * ((sign_byte & 32u) ? -db : db);
    const float w6 =
        (float)((g2 >> 16) & 0xFFu) * ((sign_byte & 64u) ? -db : db);
    const float w7 =
        (float)((g2 >> 24) & 0xFFu) * ((sign_byte & 128u) ? -db : db);

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
