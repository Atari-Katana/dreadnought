//! Real RTX 5060 Ti Tensor Core (`mma.sync.aligned.m16n8k16`) BF16 GEMM validation
//! across unaligned and large shapes, plus `M=32, N=4096, K=4096` speedup benchmark.

use std::ffi::c_void;
use std::time::Instant;

use half::bf16;
use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};

const ROW_SRC: &str = include_str!("../kernels/linear_row.cu");

fn make_bf16_matrix(rows: usize, cols: usize, seed_offset: usize) -> (Vec<u8>, Vec<f64>) {
    let total = rows * cols;
    let mut raw = Vec::with_capacity(total * 2);
    let mut vals = Vec::with_capacity(total);
    for idx in 0..total {
        let v = (((idx * 17 + seed_offset * 31) % 29) as f32 - 14.0) * 0.0625;
        let bits = bf16::from_f32(v).to_bits();
        raw.extend_from_slice(&bits.to_le_bytes());
        vals.push(f64::from(bf16::from_bits(bits).to_f32()));
    }
    (raw, vals)
}

#[test]
fn gpu_linear_bf16_tiled_mma_oracle_all_shapes() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let m_list = [1usize, 8, 15, 16, 32, 37, 64];
    let n_list = [8usize, 16, 128, 257, 512];
    let k_list = [16usize, 24, 64, 256, 1024];

    let mut max_abs_err_f32 = 0.0f64;
    let mut max_rel_err_f32 = 0.0f64;
    let mut max_abs_err_bf16 = 0.0f64;
    let mut max_rel_err_bf16 = 0.0f64;

    for &m in &m_list {
        for &n in &n_list {
            for &k in &k_list {
                let (x_raw, x_f64) = make_bf16_matrix(m, k, m + k);
                let (w_raw, w_f64) = make_bf16_matrix(n, k, n + k + 7);
                let geom =
                    weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])
                        .unwrap();

                let mut dx = DeviceBuffer::alloc(&ctx, x_raw.len()).unwrap();
                dx.copy_from_host(&x_raw).unwrap();
                let mut dw = DeviceBuffer::alloc(&ctx, w_raw.len()).unwrap();
                dw.copy_from_host(&w_raw).unwrap();
                ctx.synchronize().unwrap();

                let dy_f32 = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
                linear(
                    &cache,
                    &ctx,
                    &stream,
                    dx.as_device_ptr(),
                    dw.as_device_ptr(),
                    &geom,
                    m,
                    dy_f32.as_device_ptr(),
                    LinearOutDType::F32,
                )
                .unwrap();

                let dy_bf16 = DeviceBuffer::alloc(&ctx, m * n * 2).unwrap();
                linear(
                    &cache,
                    &ctx,
                    &stream,
                    dx.as_device_ptr(),
                    dw.as_device_ptr(),
                    &geom,
                    m,
                    dy_bf16.as_device_ptr(),
                    LinearOutDType::Bf16,
                )
                .unwrap();
                stream.synchronize().unwrap();

                let mut raw_f32 = vec![0u8; m * n * 4];
                let mut raw_bf16 = vec![0u8; m * n * 2];
                dy_f32.copy_to_host(&mut raw_f32).unwrap();
                dy_bf16.copy_to_host(&mut raw_bf16).unwrap();

                for row_m in 0..m {
                    let x_row = &x_f64[row_m * k..(row_m + 1) * k];
                    for row_n in 0..n {
                        let w_row = &w_f64[row_n * k..(row_n + 1) * k];
                        let mut oracle = 0.0f64;
                        for c in 0..k {
                            oracle += x_row[c] * w_row[c];
                        }

                        let idx = row_m * n + row_n;
                        let got_f32 = f64::from(f32::from_le_bytes(
                            raw_f32[idx * 4..idx * 4 + 4].try_into().unwrap(),
                        ));
                        let abs_f32 = (got_f32 - oracle).abs();
                        let rel_f32 = abs_f32 / oracle.abs().max(1.0);
                        max_abs_err_f32 = max_abs_err_f32.max(abs_f32);
                        max_rel_err_f32 = max_rel_err_f32.max(rel_f32);
                        let tol_f32 = 1e-4 * oracle.abs().max(1.0);
                        assert!(
                            abs_f32 <= tol_f32,
                            "F32 mismatch M={m} N={n} K={k} [{row_m},{row_n}]: got={got_f32} oracle={oracle}"
                        );

                        let got_bf16 = f64::from(
                            bf16::from_bits(u16::from_le_bytes([
                                raw_bf16[idx * 2],
                                raw_bf16[idx * 2 + 1],
                            ]))
                            .to_f32(),
                        );
                        let abs_bf16 = (got_bf16 - oracle).abs();
                        let rel_bf16 = abs_bf16 / oracle.abs().max(1.0);
                        max_abs_err_bf16 = max_abs_err_bf16.max(abs_bf16);
                        max_rel_err_bf16 = max_rel_err_bf16.max(rel_bf16);
                        let tol_bf16 = 0.02 * oracle.abs().max(1.0);
                        assert!(
                            abs_bf16 <= tol_bf16,
                            "BF16 mismatch M={m} N={n} K={k} [{row_m},{row_n}]: got={got_bf16} oracle={oracle}"
                        );
                    }
                }
            }
        }
    }

    println!(
        "ops_linear_tiled oracle passed (175 shapes): max_abs_f32={max_abs_err_f32:.3e} \
         max_rel_f32={max_rel_err_f32:.3e} max_abs_bf16={max_abs_err_bf16:.3e} \
         max_rel_bf16={max_rel_err_bf16:.3e}"
    );
}

#[test]
fn gpu_linear_bf16_tiled_speedup_m32_4096() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let (m, n, k) = (32usize, 4096usize, 4096usize);
    let (x_raw, _) = make_bf16_matrix(m, k, 11);
    let (w_raw, _) = make_bf16_matrix(n, k, 23);
    let geom =
        weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64]).unwrap();

    let mut dx = DeviceBuffer::alloc(&ctx, x_raw.len()).unwrap();
    dx.copy_from_host(&x_raw).unwrap();
    let mut dw = DeviceBuffer::alloc(&ctx, w_raw.len()).unwrap();
    dw.copy_from_host(&w_raw).unwrap();
    ctx.synchronize().unwrap();
    let dy_tiled = DeviceBuffer::alloc(&ctx, m * n * 2).unwrap();
    let dy_row = DeviceBuffer::alloc(&ctx, m * n * 2).unwrap();

    // Correctness check between tiled Tensor Core kernel and baseline row kernel
    linear(
        &cache,
        &ctx,
        &stream,
        dx.as_device_ptr(),
        dw.as_device_ptr(),
        &geom,
        m,
        dy_tiled.as_device_ptr(),
        LinearOutDType::Bf16,
    )
    .unwrap();

    let row_mod = cache
        .get_or_compile(&ctx, "linear_row.cu", ROW_SRC)
        .unwrap();
    let row_func = row_mod.function("linear_bf16_kernel").unwrap();
    let (mut px, mut pw, mut po) = (
        dx.as_device_ptr(),
        dw.as_device_ptr(),
        dy_row.as_device_ptr(),
    );
    let (mut m_u32, mut n_u32, mut k_u32) = (m as u32, n as u32, k as u32);
    let mut out_f32 = 0i32;
    let warps = (m * n) as u32;
    let block_threads = 256u32;
    let grid_x = (warps * 32).div_ceil(block_threads);
    let mut launch_row = |stream: &CudaStream| {
        let mut params: [*mut c_void; 7] = [
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut pw as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut out_f32 as *mut i32).cast(),
        ];
        unsafe {
            row_func.launch(
                [grid_x, 1, 1],
                [block_threads, 1, 1],
                0,
                stream,
                &mut params,
            )
        }
        .unwrap();
    };
    launch_row(&stream);
    stream.synchronize().unwrap();

    let mut out_tiled = vec![0u8; m * n * 2];
    let mut out_row = vec![0u8; m * n * 2];
    dy_tiled.copy_to_host(&mut out_tiled).unwrap();
    dy_row.copy_to_host(&mut out_row).unwrap();
    let mut max_diff = 0.0f64;
    for i in 0..(m * n) {
        let a = f64::from(
            bf16::from_bits(u16::from_le_bytes([out_tiled[i * 2], out_tiled[i * 2 + 1]])).to_f32(),
        );
        let b = f64::from(
            bf16::from_bits(u16::from_le_bytes([out_row[i * 2], out_row[i * 2 + 1]])).to_f32(),
        );
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(max_diff <= 0.1, "tiled vs row max_diff={max_diff}");

    // Warmup + timed runs
    for _ in 0..5 {
        linear(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw.as_device_ptr(),
            &geom,
            m,
            dy_tiled.as_device_ptr(),
            LinearOutDType::Bf16,
        )
        .unwrap();
        launch_row(&stream);
    }
    stream.synchronize().unwrap();

    let iters = 30;
    let t0 = Instant::now();
    for _ in 0..iters {
        linear(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw.as_device_ptr(),
            &geom,
            m,
            dy_tiled.as_device_ptr(),
            LinearOutDType::Bf16,
        )
        .unwrap();
    }
    stream.synchronize().unwrap();
    let tiled_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        launch_row(&stream);
    }
    stream.synchronize().unwrap();
    let row_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tiled_tflops = flops / (tiled_us * 1e6);
    let row_tflops = flops / (row_us * 1e6);
    let speedup = row_us / tiled_us;
    println!(
        "M=32 N=4096 K=4096: tiled={tiled_us:.2} us ({tiled_tflops:.2} TFLOPS) vs \
         row={row_us:.2} us ({row_tflops:.2} TFLOPS), speedup={speedup:.2}x, max_diff={max_diff:.3e}"
    );
    assert!(
        speedup > 2.0,
        "expected >2x Tensor Core speedup, got {speedup:.2}x"
    );
}

struct HostMat<'a> {
    ptr: CUdeviceptr,
    vals: &'a [f64],
}

fn check_f32_and_bf16_ptrs(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: HostMat<'_>,
    w: HostMat<'_>,
    dims: [usize; 3],
    label: &str,
) {
    let [m, n, k] = dims;
    let geom =
        weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64]).unwrap();
    let dy_f32 = DeviceBuffer::alloc(ctx, m * n * 4).unwrap();
    linear(
        cache,
        ctx,
        stream,
        x.ptr,
        w.ptr,
        &geom,
        m,
        dy_f32.as_device_ptr(),
        LinearOutDType::F32,
    )
    .unwrap();
    let dy_bf16 = DeviceBuffer::alloc(ctx, m * n * 2).unwrap();
    linear(
        cache,
        ctx,
        stream,
        x.ptr,
        w.ptr,
        &geom,
        m,
        dy_bf16.as_device_ptr(),
        LinearOutDType::Bf16,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let mut raw_f32 = vec![0u8; m * n * 4];
    let mut raw_bf16 = vec![0u8; m * n * 2];
    dy_f32.copy_to_host(&mut raw_f32).unwrap();
    dy_bf16.copy_to_host(&mut raw_bf16).unwrap();

    for row_m in 0..m {
        for row_n in 0..n {
            let mut oracle = 0.0f64;
            for c in 0..k {
                oracle += x.vals[row_m * k + c] * w.vals[row_n * k + c];
            }
            let idx = row_m * n + row_n;
            let got_f32 = f64::from(f32::from_le_bytes(
                raw_f32[idx * 4..idx * 4 + 4].try_into().unwrap(),
            ));
            let tol_f32 = 1e-4 * oracle.abs().max(1.0);
            assert!(
                (got_f32 - oracle).abs() <= tol_f32,
                "{label} F32 M={m} N={n} K={k} [{row_m},{row_n}]: got={got_f32} oracle={oracle}"
            );
            let got_bf16 = f64::from(
                bf16::from_bits(u16::from_le_bytes([
                    raw_bf16[idx * 2],
                    raw_bf16[idx * 2 + 1],
                ]))
                .to_f32(),
            );
            let tol_bf16 = 0.02 * oracle.abs().max(1.0);
            assert!(
                (got_bf16 - oracle).abs() <= tol_bf16,
                "{label} BF16 M={m} N={n} K={k} [{row_m},{row_n}]: got={got_bf16} oracle={oracle}"
            );
        }
    }
}

#[test]
fn gpu_linear_bf16_tiled_unaligned_and_tiny_edge_cases() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    // Small N < 8 (1, 3, 7), small K < 16 (1, 7, 15), and odd K with both F32 & Bf16 outputs
    let edge_shapes = [
        (8, 1, 1),
        (8, 3, 7),
        (17, 7, 15),
        (9, 19, 21),
        (17, 67, 85),
        (16, 7, 65),
    ];
    for &(m, n, k) in &edge_shapes {
        let (x_raw, x_f64) = make_bf16_matrix(m, k, m + k + 3);
        let (w_raw, w_f64) = make_bf16_matrix(n, k, n + k + 13);
        let mut dx = DeviceBuffer::alloc(&ctx, x_raw.len()).unwrap();
        dx.copy_from_host(&x_raw).unwrap();
        let mut dw = DeviceBuffer::alloc(&ctx, w_raw.len()).unwrap();
        dw.copy_from_host(&w_raw).unwrap();
        ctx.synchronize().unwrap();
        check_f32_and_bf16_ptrs(
            &cache,
            &ctx,
            &stream,
            HostMat {
                ptr: dx.as_device_ptr(),
                vals: &x_f64,
            },
            HostMat {
                ptr: dw.as_device_ptr(),
                vals: &w_f64,
            },
            [m, n, k],
            "edge",
        );
    }

    // Non-16B-aligned device pointers (+2B and +4B offsets) with K % 64 == 0
    for &(m, n, k, x_off, w_off) in &[
        (16usize, 64usize, 64usize, 2usize, 4usize),
        (17, 67, 128, 4, 2),
    ] {
        let (x_raw, x_f64) = make_bf16_matrix(m, k, m + 19);
        let (w_raw, w_f64) = make_bf16_matrix(n, k, n + 29);
        let mut x_padded = vec![0u8; x_off + x_raw.len()];
        x_padded[x_off..].copy_from_slice(&x_raw);
        let mut w_padded = vec![0u8; w_off + w_raw.len()];
        w_padded[w_off..].copy_from_slice(&w_raw);

        let mut dx = DeviceBuffer::alloc(&ctx, x_padded.len()).unwrap();
        dx.copy_from_host(&x_padded).unwrap();
        let mut dw = DeviceBuffer::alloc(&ctx, w_padded.len()).unwrap();
        dw.copy_from_host(&w_padded).unwrap();
        ctx.synchronize().unwrap();

        check_f32_and_bf16_ptrs(
            &cache,
            &ctx,
            &stream,
            HostMat {
                ptr: dx.as_device_ptr() + x_off as u64,
                vals: &x_f64,
            },
            HostMat {
                ptr: dw.as_device_ptr() + w_off as u64,
                vals: &w_f64,
            },
            [m, n, k],
            "unaligned-ptr",
        );
    }

    // Zero-dimension shape guard
    let mut empty_geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[8, 16]).unwrap();
    empty_geom.shape[0] = 0;
    assert!(
        linear(
            &cache,
            &ctx,
            &stream,
            0,
            0,
            &empty_geom,
            8,
            0,
            LinearOutDType::F32
        )
        .is_err()
    );
    empty_geom.shape = vec![8, 0];
    assert!(
        linear(
            &cache,
            &ctx,
            &stream,
            0,
            0,
            &empty_geom,
            8,
            0,
            LinearOutDType::F32
        )
        .is_err()
    );
}
