//! CUDA NVRTC kernels and shared GPU attention/launch helpers for neural drafters.

use std::ffi::c_void;

use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::linear::LinearOutDType;
use infernix_ops::norm_rope::RmsEpilogue;

use crate::error::ModelResult;
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::qwen3_5_config::AttentionConfig;
use crate::weights_loader::DeviceWeight;

pub(crate) const DMOD: &str = "drafter_kernels.cu";
pub(crate) const DRAFTER_KERNEL_SRC: &str = r#"
#define BF(x) bf16_to_f32(x)
#define F2B(x) f32_to_bf16_rn(x)

__device__ __forceinline__ bool bsc(float v1, int i1, float v2, int i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

__device__ __forceinline__ float bsum(float ls) {
    __shared__ float sw[8];
    int t = threadIdx.x, l = t & 31, w = t >> 5;
    ls = warp_reduce_sum(ls);
    if (l == 0) sw[w] = ls;
    __syncthreads();
    if (w == 0) {
        float v = warp_reduce_sum(t < 8 ? sw[t] : 0.f);
        if (t == 0) sw[0] = v;
    }
    __syncthreads();
    return sw[0];
}

__device__ __forceinline__ int bmax(float v, int i, float* ovp) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int t = threadIdx.x, l = t & 31, w = t >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int oi = __shfl_down_sync(0xffffffffu, i, o);
        if (bsc(ov, oi, v, i)) { v = ov; i = oi; }
    }
    if (l == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    if (w == 0) {
        v = (t < 8) ? sv[t] : INFERNIX_NEG_INF;
        i = (t < 8) ? si[t] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int oi = __shfl_down_sync(0xffffffffu, i, o);
            if (bsc(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (t == 0) { sv[0] = v; si[0] = i; }
    }
    __syncthreads();
    if (ovp) *ovp = sv[0];
    return si[0];
}

extern "C" __global__ void dflash_conv_op_bf16(
    const u16* x, const u16* b, const u16* d, u16* y, int W, int H, int Kc, int G, int md
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= W * H) return;
    int i = id / H, h = id % H, g = h / (H / G);
    float a = md ? BF(y[id]) : 0.f;
    for (int t = 0; t < Kc && t <= i; ++t) {
        float w = BF(b[(md * Kc + t) * H + h]) + BF(d[i * (2 * Kc * G) + (md * Kc + t) * G + g]);
        a += w * BF(x[(i - t) * H + h]);
    }
    y[id] = F2B(a);
}

extern "C" __global__ void dspark_fill_mask_bf16(const u16* mk, u16* res, int W, int H) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, n = id / H;
    if (n >= 1 && n < W) res[id] = mk[id % H];
}

extern "C" __global__ void paged_block_attend_bf16(
    const u16* q, const u16* kc, const u16* vc, const int* pt,
    const u16* kb, const u16* vb, u16* out,
    u32 cl, u32 W, u32 nh, u32 nkv, u32 hd, float sc, u32 win, int csl
) {
    u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, ln = threadIdx.x & 31u;
    if (wid >= W * nh) return;
    u32 qt = wid / nh, qh = wid % nh, kvh = qh / (nh / nkv);
    u32 be = csl ? (qt + 1u) : W;
    u32 cb = (win > 0u && (cl + qt + 1u) > win) ? (cl + qt + 1u - win) : 0u;
    const u16* qv = q + ((u64)qt * nh + qh) * hd;
    float qr[8], orv[8];
    for (u32 i = 0; i < 8; ++i) {
        u32 d = ln + i * 32u;
        qr[i] = d < hd ? BF(qv[d]) : 0.f;
        orv[i] = 0.f;
    }
    float m = INFERNIX_NEG_INF, l = 0.f;
    for (u32 p = cb; p < cl + be; ++p) {
        const u16 *kp, *vp;
        if (p < cl) {
            u64 o = (((u64)pt[p >> 6] * nkv + kvh) * 64u + (p & 63u)) * hd;
            kp = kc + o; vp = vc + o;
        } else {
            u64 o = ((u64)(p - cl) * nkv + kvh) * hd;
            kp = kb + o; vp = vb + o;
        }
        float qk = 0.f;
        for (u32 i = 0; i < 8; ++i) { u32 d = ln + i * 32u; if (d < hd) qk += qr[i] * BF(kp[d]); }
        qk = warp_reduce_sum(qk) * sc;
        float nm = fmaxf(m, qk);
        float a = (m == INFERNIX_NEG_INF) ? 0.f : expf(m - nm);
        float b = expf(qk - nm);
        l = l * a + b;
        for (u32 i = 0; i < 8; ++i) { u32 d = ln + i * 32u; if (d < hd) orv[i] = orv[i] * a + b * BF(vp[d]); }
        m = nm;
    }
    u16* ov = out + ((u64)qt * nh + qh) * hd;
    for (u32 i = 0; i < 8; ++i) { u32 d = ln + i * 32u; if (d < hd) ov[d] = F2B(l > 0.f ? orv[i] / l : 0.f); }
}

extern "C" __global__ void topk_f32(const float* lg, int* oi, float* ov, int K, int V, int tk) {
    int r = blockIdx.x, t = threadIdx.x;
    if (r >= K || V <= 0) return;
    int lim = tk < V ? tk : V;
    const float* row = lg + (u64)r * V;
    float pv = 0.f; int pi = -1; bool hp = false;
    for (int k = 0; k < tk; ++k) {
        if (k >= lim) { if (t == 0) { oi[r * tk + k] = 0; ov[r * tk + k] = INFERNIX_NEG_INF; } continue; }
        float bv = INFERNIX_NEG_INF; int bi = V;
        for (int c = t; c < V; c += 256) {
            float v = isnan(row[c]) ? INFERNIX_NEG_INF : row[c];
            if ((!hp || bsc(pv, pi, v, c)) && bsc(v, c, bv, bi)) { bv = v; bi = c; }
        }
        float cv = 0.f; int ci = bmax(bv, bi, &cv);
        if (ci < 0 || ci >= V) ci = 0;
        if (t == 0) { oi[r * tk + k] = ci; ov[r * tk + k] = cv; }
        pv = cv; pi = ci; hp = true;
    }
}

extern "C" __global__ void dflash_selector_step_f32(
    const u16* pc, const u16* ph, const u16* scb, const int* ci, const float* cs,
    float* os, int* ot, int pr, int rk, int tk, int V, float cap, int ac
) {
    float bv = INFERNIX_NEG_INF; int bi = tk;
    int sp = (pr >= 0 && pr < V) ? pr : 0;
    for (int c = (int)threadIdx.x; c < tk; c += (int)blockDim.x) {
        int tok = ci[c]; float sc = INFERNIX_NEG_INF;
        if (tok >= 0 && tok < V) {
            float dt = 0.f;
            for (int r = 0; r < rk; ++r) dt += BF(pc[(u64)sp * rk + r]) * BF(ph[r]) * BF(scb[(u64)tok * rk + r]);
            sc = cs[c] + dt;
            if (ac && cap > 0.f) sc = cap * tanhf(sc / cap);
        }
        os[c] = sc;
        if (bsc(sc, c, bv, bi)) { bv = sc; bi = c; }
    }
    int bc = bmax(bv, bi, nullptr);
    if (threadIdx.x == 0) { if (bc < 0 || bc >= tk) bc = 0; ot[0] = ci[bc]; }
}

extern "C" __global__ void dspark_ctx_mix_bf16(
    const u16* ft, const u16* wr, const u16* nm, u16* out, int T, int tp, int H, float eps
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T || tp <= 0 || tp > 32) return;
    __shared__ float a[32];
    if (tid == 0) {
        float mx = INFERNIX_NEG_INF, s = 0.f;
        for (int j = 0; j < tp; ++j) { a[j] = BF(wr[j]); mx = fmaxf(mx, a[j]); }
        for (int j = 0; j < tp; ++j) { a[j] = expf(a[j] - mx); s += a[j]; }
        for (int j = 0; j < tp; ++j) a[j] /= s;
    }
    __syncthreads();
    float ls = 0.f;
    for (int h = tid; h < H; h += 256) {
        float m = 0.f;
        for (int j = 0; j < tp; ++j) m += a[j] * BF(ft[((u64)t * tp + j) * H + h]);
        ls += m * m;
    }
    float iv = rsqrtf(bsum(ls) / (float)H + eps);
    for (int h = tid; h < H; h += 256) {
        float m = 0.f;
        for (int j = 0; j < tp; ++j) m += a[j] * BF(ft[((u64)t * tp + j) * H + h]);
        out[(u64)t * H + h] = F2B(m * iv * BF(nm[h]));
    }
}

extern "C" __global__ void dspark_gru_in_bf16(const u16* s, const u16* em, const u16* fn, const u16* fr, u16* out, int pt, int R, int H, int V) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, sp = (pt >= 0 && pt < V) ? pt : 0;
    if (i < R) out[i] = s[i];
    else if (i < 2 * R) out[i] = em[(u64)sp * R + (i - R)];
    else if (i < 2 * R + H) out[i] = fn[i - 2 * R];
    else if (i < 2 * R + 2 * H) out[i] = fr ? fr[i - 2 * R - H] : 0;
}

extern "C" __global__ void dspark_gru_state_bf16(const u16* u, u16* s, u16* l, int R) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    float g = sigmoid_f32(BF(u[r]));
    s[r] = F2B(g * BF(s[r]) + (1.f - g) * tanhf(BF(u[R + r])));
    l[r] = F2B(tanhf(BF(u[2 * R + r])));
}

extern "C" __global__ void dspark_logits_f32(const float* bs, const float* cr, const u16* bi, float* out, int V, float cap) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    float z = bs[v] + cr[v] + BF(bi[v]);
    out[v] = cap > 0.f ? cap * tanhf(z / cap) : z;
}

extern "C" __global__ void dspine_rms_norm_bn_bf16(const u16* rs, float* ro, u16* bo, int W, int H, float eps, int dm) {
    int n = blockIdx.x, tid = threadIdx.x;
    if (n >= W) return;
    float ls = 0.f;
    for (int h = tid; h < H; h += 256) { float v = BF(rs[(u64)n * H + h]); ls += v * v; }
    float mn = bsum(ls) / (float)H, vl = dm ? sqrtf(mn + eps) : sqrtf(fmaxf(mn, 1.17549435e-38f));
    if (tid == 0) ro[n] = vl;
    if (!dm && bo) {
        float iv = 1.f / (vl + eps);
        for (int h = tid; h < H; h += 256) bo[(u64)n * H + h] = F2B(BF(rs[(u64)n * H + h]) * iv);
    }
}

extern "C" __global__ void dspine_l2_scale_bf16(const u16* p, u16* cd, int W, int C, float eps) {
    int n = blockIdx.x, tid = threadIdx.x;
    if (n >= W) return;
    float ls = 0.f;
    for (int c = tid; c < C; c += 256) { float v = BF(p[(u64)n * C + c]); ls += v * v; }
    float sc = sqrtf((float)C) / (sqrtf(bsum(ls)) + eps);
    for (int c = tid; c < C; c += 256) cd[(u64)n * C + c] = F2B(BF(p[(u64)n * C + c]) * sc);
}

extern "C" __global__ void dspine_gate_msg_bf16(const u16* pk, const u16* gb, const u16* st, u16* msg, int an, int W, int R, int V) {
    int n = blockIdx.x, sa = (an >= 0 && an < V) ? an : 0;
    if (n >= W) return;
    if (n == 0) { for (int r = (int)threadIdx.x; r < R; r += (int)blockDim.x) msg[r] = 0; return; }
    const u16* sp = (n == 1) ? st + (u64)sa * 2 * R : pk + (u64)(n - 1) * 3 * R + R;
    const u16* vp = (n == 1) ? sp + R : pk + (u64)(n - 1) * 3 * R + 2 * R;
    for (int r = (int)threadIdx.x; r < R; r += (int)blockDim.x) {
        msg[(u64)n * R + r] = F2B(sigmoid_f32(BF(pk[(u64)n * 3 * R + r]) + BF(sp[r]) + BF(gb[r])) * BF(vp[r]));
    }
}

extern "C" __global__ void dspine_add_scaled_bf16(u16* res, const float* rms, const u16* d, int W, int H) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, n = id / H;
    if (n >= 1 && n < W) res[id] = F2B(BF(res[id]) + rms[n] * BF(d[id]));
}

extern "C" __global__ void dspine_scale_mul_bf16(const u16* hw, const u16* fn, u16* out, int R, int H) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < R * H) out[id] = F2B(BF(hw[id]) * BF(fn[id % H]));
}

extern "C" __global__ void dspine_refine_step_f32(
    const u16* pr, const u16* mr, const u16* gb, const u16* sta, const u16* tg,
    const int* ci, const float* cs, float rm, float dn, float* os, int* ot, int sn, int R, int V, int tk
) {
    float bv = INFERNIX_NEG_INF; int bi = tk;
    int ss = (sn >= 0 && sn < V) ? sn : 0;
    const u16* st = sta + (u64)ss * 2 * R;
    for (int c = (int)threadIdx.x; c < tk; c += (int)blockDim.x) {
        int cid = ci[c]; float sc = INFERNIX_NEG_INF;
        if (cid >= 0 && cid < V) {
            float df = 0.f;
            for (int r = 0; r < R; ++r) {
                float mt = sigmoid_f32(BF(pr[r]) + BF(st[r]) + BF(gb[r])) * BF(st[R + r]);
                df += (mt - BF(mr[r])) * BF(tg[(u64)r * V + cid]);
            }
            sc = dn * cs[c] + rm * df;
        }
        os[c] = sc;
        if (bsc(sc, c, bv, bi)) { bv = sc; bi = c; }
    }
    int bc = bmax(bv, bi, nullptr);
    if (threadIdx.x == 0) { if (bc < 0 || bc >= tk) bc = 0; ot[0] = ci[bc]; }
}

extern "C" __global__ void stream_mean_bf16(const u16* st, u16* out, int T, int S, int H) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= T * H) return;
    int t = id / H, h = id % H;
    float sm = 0.f;
    for (int s = 0; s < S; ++s) sm += BF(st[((u64)t * S + s) * H + h]);
    out[id] = F2B(sm / (float)S);
}
"#;

pub(crate) fn launch_kernel(
    ex: GpuExec<'_>,
    name: &str,
    grid_x: u32,
    block_x: u32,
    params: &mut [*mut c_void],
) -> ModelResult<()> {
    const B256_KERNELS: [&str; 7] = [
        "topk_f32",
        "dflash_selector_step_f32",
        "dspark_ctx_mix_bf16",
        "dspine_rms_norm_bn_bf16",
        "dspine_l2_scale_bf16",
        "dspine_gate_msg_bf16",
        "dspine_refine_step_f32",
    ];
    if block_x != 256 && B256_KERNELS.contains(&name) {
        return Err(crate::error::ModelError::InvalidInput(format!(
            "{name} requires block_x=256, got {block_x}"
        )));
    }
    let m = ex.cache.get_or_compile(ex.ctx, DMOD, DRAFTER_KERNEL_SRC)?;
    unsafe {
        m.function(name)?
            .launch([grid_x, 1, 1], [block_x, 1, 1], 0, ex.stream, params)
    }?;
    Ok(())
}

pub(crate) fn dl_words<T>(b: &DeviceBuffer, n: usize, f: fn([u8; 4]) -> T) -> ModelResult<Vec<T>> {
    let mut v = vec![0u8; n * 4];
    b.copy_to_host(&mut v)?;
    Ok(v.chunks_exact(4)
        .map(|c| f(c.try_into().unwrap()))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub fn build_dspine_tg_table(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    hw: &DeviceWeight,
    fn_w: &DeviceWeight,
    head: &DeviceWeight,
    rank: usize,
    h: usize,
    v: usize,
) -> ModelResult<DeviceBuffer> {
    let ex = GpuExec { cache, ctx, stream };
    let scaled = ex.alloc_bf16(rank * h)?;
    let (mut p0, mut p1, mut p2, mut ri, mut hi) = (
        hw.direct_ptr()?,
        fn_w.direct_ptr()?,
        scaled.as_device_ptr(),
        rank as i32,
        h as i32,
    );
    let db = infernix_core::tuning::active_tuning()
        .models
        .drafter_block_threads;
    launch_kernel(
        ex,
        "dspine_scale_mul_bf16",
        (rank * h).div_ceil(db as usize) as u32,
        db,
        &mut [
            (&mut p0 as *mut CUdeviceptr).cast(),
            (&mut p1 as *mut CUdeviceptr).cast(),
            (&mut p2 as *mut CUdeviceptr).cast(),
            (&mut ri as *mut i32).cast(),
            (&mut hi as *mut i32).cast(),
        ],
    )?;
    let out = ex.alloc_bf16(rank * v)?;
    head.project(
        cache,
        ctx,
        stream,
        scaled.as_device_ptr(),
        rank,
        out.as_device_ptr(),
        LinearOutDType::Bf16,
    )?;
    stream.synchronize()?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn run_gated_attn(
    ex: GpuExec<'_>,
    w: [&DeviceWeight; 7],
    kv: &mut PagedKvLayer,
    x: &DeviceBuffer,
    pos1: &DeviceBuffer,
    pos3: Option<&DeviceBuffer>,
    past: usize,
    t: usize,
    a: AttentionConfig,
    rd: usize,
    th: f32,
    mr: [u32; 3],
    eps: f32,
    out: &DeviceBuffer,
) -> ModelResult<()> {
    let (nh, nkv, hd) = (
        a.num_attention_heads as usize,
        a.num_key_value_heads as usize,
        a.head_dim as usize,
    );
    let (qw, kw) = (nh * hd, nkv * hd);
    let (q, g, at, k, v) = (
        ex.alloc_bf16(t * qw)?,
        ex.alloc_bf16(t * qw)?,
        ex.alloc_bf16(t * qw)?,
        ex.alloc_bf16(t * kw)?,
        ex.alloc_bf16(t * kw)?,
    );
    ex.project(w[0], x, t, &q)?;
    ex.project(w[1], x, t, &k)?;
    ex.project(w[2], x, t, &g)?;
    ex.project(w[3], x, t, &v)?;
    ex.rmsnorm(
        &q,
        w[4].direct_ptr()?,
        &q,
        t * nh,
        hd,
        eps,
        RmsEpilogue::Offset,
    )?;
    ex.rmsnorm(
        &k,
        w[5].direct_ptr()?,
        &k,
        t * nkv,
        hd,
        eps,
        RmsEpilogue::Offset,
    )?;
    ex.apply_rope(pos1, pos3, &q, &k, t, nh, nkv, hd, rd, th, mr)?;
    kv.append_and_attend(
        ex.cache,
        ex.ctx,
        ex.stream,
        q.as_device_ptr(),
        k.as_device_ptr(),
        v.as_device_ptr(),
        at.as_device_ptr(),
        past,
        t,
        nh,
        1.0 / (hd as f32).sqrt(),
        0,
        None,
    )?;
    ex.sigmoid_mul(&at, &g, &at, t * qw)?;
    ex.project(w[6], &at, t, out)
}

pub(crate) fn kptr<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast()
}

#[macro_export]
#[doc(hidden)]
macro_rules! drafter_krun {
    ($ex:expr, $nm:expr, $gx:expr, $bx:expr; $($id:ident = $v:expr),+ $(,)?) => {{
        $(let mut $id = $v;)+
        let mut args = [$( $crate::drafter_kernels::kptr(&mut $id) ),+];
        $crate::drafter_kernels::launch_kernel($ex, $nm, $gx, $bx, &mut args)?;
    }};
}
pub(crate) use crate::drafter_krun as krun;

pub fn stream_mean(
    ex: GpuExec<'_>,
    streams: &DeviceBuffer,
    out: &DeviceBuffer,
    t: usize,
    s: usize,
    h: usize,
) -> ModelResult<()> {
    let db = infernix_core::tuning::active_tuning()
        .models
        .drafter_block_threads;
    krun!(
        ex,
        "stream_mean_bf16",
        (t * h).div_ceil(db as usize) as u32,
        db;
        ps = streams.as_device_ptr(),
        po = out.as_device_ptr(),
        ti = t as i32,
        si = s as i32,
        hi = h as i32
    );
    Ok(())
}
