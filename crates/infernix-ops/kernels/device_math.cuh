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

__device__ __forceinline__ float e2m1_to_f32(u32 code) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3fn_to_f32(u8 word) {
    u32 exp = (word >> 3) & 0x0Fu;
    u32 frac = word & 0x07u;
    float sign = (word & 0x80u) ? -1.0f : 1.0f;
    if (exp == 0u) {
        if (frac == 0u) {
            return (word & 0x80u) ? -0.0f : 0.0f;
        }
        return sign * ldexpf((float)frac, -9);
    }
    return sign * (1.0f + (float)frac * 0.125f) * ldexpf(1.0f, (int)exp - 7);
}

__device__ __forceinline__ float ue8m0_to_f32(u8 word) {
    return ldexpf(1.0f, (int)word - 127);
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
