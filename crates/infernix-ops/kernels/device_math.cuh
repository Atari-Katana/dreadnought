// Header-free NVRTC sm_120a common scalar conversions and warp reductions.

#ifndef INFERNIX_DEVICE_MATH_CUH
#define INFERNIX_DEVICE_MATH_CUH

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define INFERNIX_POS_INF (__uint_as_float(0x7f800000u))
#define INFERNIX_NEG_INF (__uint_as_float(0xff800000u))

__device__ __forceinline__ float bf16_to_f32(u16 bits) {
    return __uint_as_float(((u32)bits) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16_rn(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fp16_to_f32(u16 bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ u16 f32_to_fp16_rn(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float bf16_lo_to_f32(u32 packed) {
    return __uint_as_float((packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(u32 packed) {
    return __uint_as_float(packed & 0xFFFF0000u);
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Returns 2.0f * e2m1(code) bit-exactly using packed integer nibble LUT and FP32 sign bit.
__device__ __forceinline__ float e2m1_2x_f32(u32 code) {
    u32 d = (0xC8643210u >> ((code & 7u) << 2)) & 0xFu;
    float v = (float)d;
    return __uint_as_float(__float_as_uint(v) | ((code & 8u) << 28));
}

__device__ __forceinline__ float e2m1_to_f32(u32 code) {
    return e2m1_2x_f32(code) * 0.5f;
}

__device__ __forceinline__ float e4m3fn_to_f32(u8 word) {
    u32 sign = ((u32)(word & 0x80u)) << 24;
    u32 exp = (word >> 3) & 0x0Fu;
    u32 frac = word & 0x07u;
    u32 normal_bits = ((exp + 120u) << 23) | (frac << 20);
    u32 sub_bits = __float_as_uint((float)frac * 0.001953125f);
    return __uint_as_float(sign | ((exp == 0u) ? sub_bits : normal_bits));
}

__device__ __forceinline__ float ue8m0_to_f32(u8 word) {
    return (word == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(((u32)word) << 23);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__ int warp_broadcast_i32(int val, int src_lane) {
    return __shfl_sync(0xffffffffu, val, src_lane);
}

__device__ __forceinline__ float warp_broadcast_f32(float val, int src_lane) {
    return __shfl_sync(0xffffffffu, val, src_lane);
}

#endif
