// Q3_K (110 bytes / 256 elements) Batched GEMV kernel: 100% register-resident,
// B <= 8.

extern "C" __global__ void
dn_q35_gemv_q3_k_f32(const float *__restrict__ x,
                     const unsigned char *__restrict__ w, float *__restrict__ y,
                     int K, int N, int B) {
  const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  if (row >= N) {
    return;
  }

  const int lane = (int)threadIdx.x & 31;
  const int is = lane >> 1;
  const int half16 = (lane & 1) * 8;
  const int chunk = is >> 3;
  const int j = (is >> 1) & 3;
  const int sub = is & 1;
  const unsigned int shift = (unsigned int)(j * 2);
  const unsigned char m = (unsigned char)(1u << (chunk * 4 + j));

  const int num_blocks = K >> 8;
  const unsigned char *row_w =
      w + (long long)row * (long long)num_blocks * 110LL;

  const unsigned int KMASK1 = 0x03030303u;
  const unsigned int KMASK2 = 0x0F0F0F0Fu;

  DN_BATCH_ACC_INIT
  for (int b = 0; b < num_blocks; ++b) {
    const unsigned char *blk = row_w + (long long)b * 110LL;
    const unsigned long long x_off =
        (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);
    const unsigned char *hm = blk;
    const unsigned char *qs = blk + 32;
    const unsigned char *raw_scales = blk + 96;
    const float d_all = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk + 108));

    const unsigned int a0_s = dn_q35_read_u32_le(raw_scales);
    const unsigned int a1_s = dn_q35_read_u32_le(raw_scales + 4);
    const unsigned int tmp = dn_q35_read_u32_le(raw_scales + 8);

    const int qtr = is >> 2;
    const unsigned int word =
        (qtr == 0)   ? ((a0_s & KMASK2) | (((tmp >> 0) & KMASK1) << 4))
        : (qtr == 1) ? ((a1_s & KMASK2) | (((tmp >> 2) & KMASK1) << 4))
        : (qtr == 2) ? (((a0_s >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4))
                     : (((a1_s >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4));
    const signed char sc_val = (signed char)((word >> (8 * (is & 3))) & 0xFFu);
    const float dl = d_all * (float)((int)sc_val - 32);

    const unsigned char *q = qs + chunk * 32 + sub * 16 + half16;
    const unsigned char *hmp = hm + sub * 16 + half16;
    const float w0 =
        dl * (float)((int)((q[0] >> shift) & 3u) - ((hmp[0] & m) ? 0 : 4));
    const float w1 =
        dl * (float)((int)((q[1] >> shift) & 3u) - ((hmp[1] & m) ? 0 : 4));
    const float w2 =
        dl * (float)((int)((q[2] >> shift) & 3u) - ((hmp[2] & m) ? 0 : 4));
    const float w3 =
        dl * (float)((int)((q[3] >> shift) & 3u) - ((hmp[3] & m) ? 0 : 4));
    const float w4 =
        dl * (float)((int)((q[4] >> shift) & 3u) - ((hmp[4] & m) ? 0 : 4));
    const float w5 =
        dl * (float)((int)((q[5] >> shift) & 3u) - ((hmp[5] & m) ? 0 : 4));
    const float w6 =
        dl * (float)((int)((q[6] >> shift) & 3u) - ((hmp[6] & m) ? 0 : 4));
    const float w7 =
        dl * (float)((int)((q[7] >> shift) & 3u) - ((hmp[7] & m) ? 0 : 4));

    DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
  }

  DN_BATCH_STORE_ALL(y, N, row, lane);
}
