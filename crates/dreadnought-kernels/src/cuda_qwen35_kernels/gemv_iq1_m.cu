// GGML IQ1_M Batched GEMV kernel (56 bytes / 256 elements), 100% register-resident, B <= 8.

extern "C" __global__ void dn_q35_gemv_iq1_m_f32(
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
    const unsigned char* row_w = w + (unsigned long long)row * (unsigned long long)num_blocks * 56ULL;

    DN_BATCH_ACC_INIT
    for (int b = 0; b < num_blocks; ++b) {
        const unsigned char* blk = row_w + (unsigned long long)b * 56ULL;
        const unsigned long long x_off =
            (unsigned long long)b * 256ULL + (unsigned long long)(lane * 8);
        const unsigned char* sc_bytes = blk + 48;

        const unsigned short sc0 = dn_q35_read_u16_le(sc_bytes + 0);
        const unsigned short sc1 = dn_q35_read_u16_le(sc_bytes + 2);
        const unsigned short sc2 = dn_q35_read_u16_le(sc_bytes + 4);
        const unsigned short sc3 = dn_q35_read_u16_le(sc_bytes + 6);
        const unsigned short d_bits = (unsigned short)(
            ((unsigned int)sc0 >> 12) |
            (((unsigned int)sc1 >> 8) & 0x00F0u) |
            (((unsigned int)sc2 >> 4) & 0x0F00u) |
            ((unsigned int)sc3 & 0xF000u)
        );
        const float d = dn_q35_f16_to_f32(d_bits);

        const int half_ib = ib >> 1;
        const unsigned int s_word = (unsigned int)(
            half_ib == 0 ? sc0 : (half_ib == 1 ? sc1 : (half_ib == 2 ? sc2 : sc3))
        );
        const int shift = 6 * (ib & 1) + (l < 2 ? 0 : 3);
        const float dl = d * (float)(2u * ((s_word >> shift) & 7u) + 1u);

        const unsigned int qh_b = (unsigned int)blk[32 + ib * 2 + (l >> 1)];
        const unsigned int idx = (unsigned int)blk[ib * 4 + l]
            | (((l & 1) == 0 ? (qh_b << 8) : (qh_b << 4)) & 0x700u);
        const float d_delta = (qh_b & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;

        const unsigned long long g = iq1s_grid[idx];
        const float w0 = dl * ((float)(signed char)((g >>  0) & 0xFFULL) + d_delta);
        const float w1 = dl * ((float)(signed char)((g >>  8) & 0xFFULL) + d_delta);
        const float w2 = dl * ((float)(signed char)((g >> 16) & 0xFFULL) + d_delta);
        const float w3 = dl * ((float)(signed char)((g >> 24) & 0xFFULL) + d_delta);
        const float w4 = dl * ((float)(signed char)((g >> 32) & 0xFFULL) + d_delta);
        const float w5 = dl * ((float)(signed char)((g >> 40) & 0xFFULL) + d_delta);
        const float w6 = dl * ((float)(signed char)((g >> 48) & 0xFFULL) + d_delta);
        const float w7 = dl * ((float)(signed char)((g >> 56) & 0xFFULL) + d_delta);

        DN_BATCH_DOT8_ALL(x, K, x_off, w0, w1, w2, w3, w4, w5, w6, w7);
    }

    DN_BATCH_STORE_ALL(y, N, row, lane);
}
