// Standalone NVRTC CUDA kernels for GGML Q2_K (84 bytes / 256 elements:
// scales[16], qs[64], d: f16 at +80, dmin: f16 at +82).
// Assumes helper device functions from common_math.cu are prepended in the
// same NVRTC translation unit.

// Batched matrix-vector multiply: y[t, row] = dot(dequant(w[row, :]), x[t, :]),
// B <= 8, zero .local spills.
extern "C" __global__ void
dn_q35_gemv_q2_k_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N)
    return;

  const int lane = (int)threadIdx.x & 31;
  const int is = lane >> 1;
  const int half16 = (lane & 1) * 8;
  const int chunk = is >> 3;
  const int j = (is >> 1) & 3;
  const int sub = is & 1;
  const int shift = j * 2;

  const int num_blocks = K >> 8;
  const unsigned char *row_w = w + (size_t)row * (size_t)num_blocks * 84;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (size_t)b * 84;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);
    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 80));
    const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 82));
    const unsigned char sc = blk[is];
    const float dl = d * (float)(sc & 0x0F);
    const float ml = dmin * (float)(sc >> 4);

    const unsigned char *q_sub = blk + 16 + chunk * 32 + sub * 16 + half16;
    const float w0 = dl * (float)((q_sub[0] >> shift) & 3) - ml;
    const float w1 = dl * (float)((q_sub[1] >> shift) & 3) - ml;
    const float w2 = dl * (float)((q_sub[2] >> shift) & 3) - ml;
    const float w3 = dl * (float)((q_sub[3] >> shift) & 3) - ml;
    const float w4 = dl * (float)((q_sub[4] >> shift) & 3) - ml;
    const float w5 = dl * (float)((q_sub[5] >> shift) & 3) - ml;
    const float w6 = dl * (float)((q_sub[6] >> shift) & 3) - ml;
    const float w7 = dl * (float)((q_sub[7] >> shift) & 3) - ml;

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}

// Token embedding lookup + dequantization for Q2_K weight table.
// Works for both single-block (gridDim.x = 1) and multi-block launches.
extern "C" __global__ void
dn_q35_embed_q2_k_f32(const unsigned char *__restrict__ w_ptr,
                      unsigned int token_id, float *__restrict__ out,
                      int hidden_size) {
  const int nblocks = hidden_size / 256;
  const unsigned char *row = w_ptr + (size_t)token_id * (size_t)nblocks * 84;

  for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < hidden_size;
       i += (int)(blockDim.x * gridDim.x)) {
    const int b = i >> 8;
    const int rem = i & 255;
    const unsigned char *blk = row + (size_t)b * 84;

    const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 80));
    const float dmin = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 82));

    const int chunk = rem >> 7;
    const int crem = rem & 127;
    const int j = crem >> 5;
    const int shift = j << 1;
    const int is = rem >> 4;

    const unsigned char sc = blk[is];
    const float dl = d * (float)(sc & 0x0F);
    const float ml = dmin * (float)(sc >> 4);
    const unsigned char qbyte = blk[16 + (chunk << 5) + (crem & 31)];
    const unsigned char qval = (qbyte >> shift) & 0x03;

    out[i] = dl * (float)qval - ml;
  }
}
