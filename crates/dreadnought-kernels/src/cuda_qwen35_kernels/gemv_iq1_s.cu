// GGML IQ1_S Batched GEMV kernel (50 bytes / 256 elements), 100% register-resident, B <= 8.

extern "C" __global__ void dn_q35_gemv_iq1_s_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int K,
    int N,
    const unsigned long long* __restrict__ iq1s_grid,
    int B
) {
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= N) {
        return;
    }

    const int lane = (int)threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const int num_blocks = K >> 8;
    const unsigned char* w_row =
        w + (unsigned long long)row * (unsigned long long)num_blocks * 50ull;

    DN_BATCH_ACC_INIT
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = w_row + (unsigned long long)b * 50ull;
        const unsigned long long x_off =
            (unsigned long long)b * 256ull + (unsigned long long)(lane * 8);

        const float d = dn_q35_f16_to_f32(dn_q35_read_u16_le(blk));
        const unsigned short qh = dn_q35_read_u16_le(blk + 34 + ib * 2);
        const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
        const float delta = ((qh & 0x8000u) != 0) ? -0.125f : 0.125f;

        const int idx = (int)blk[2 + ib * 4 + l] | (int)(((qh >> (3 * l)) & 7) << 8);
        const unsigned long long grid = iq1s_grid[idx];

        const float w0 = dl * ((float)(signed char)((grid >>  0) & 0xFFull) + delta);
        const float w1 = dl * ((float)(signed char)((grid >>  8) & 0xFFull) + delta);
        const float w2 = dl * ((float)(signed char)((grid >> 16) & 0xFFull) + delta);
        const float w3 = dl * ((float)(signed char)((grid >> 24) & 0xFFull) + delta);
        const float w4 = dl * ((float)(signed char)((grid >> 32) & 0xFFull) + delta);
        const float w5 = dl * ((float)(signed char)((grid >> 40) & 0xFFull) + delta);
        const float w6 = dl * ((float)(signed char)((grid >> 48) & 0xFFull) + delta);
        const float w7 = dl * ((float)(signed char)((grid >> 56) & 0xFFull) + delta);

        DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
    }

    DN_BATCH_STORE_ALL(y, N, row, lane);
}
