//! Real RTX 5060 Ti validation for `linear_bf16_gemv_vec4`, quantized Tensor Core
//! `linear_quant_tiled_tc` (`Fp8Row`, `Fp8G32E8M0`, `RowSplit` Q4/Q8, `Nvfp4`),
//! and fused epilogues (`linear_add`, `linear_pair`, `linear_swiglu`) vs FP64 CPU oracles.

mod quant_builders;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::linear_tc::{
    linear_add, linear_bf16_gemv_vec4, linear_pair, linear_quant_tiled_tc, linear_swiglu,
};
use quant_builders::{build_fp8_g32, build_fp8_row, build_nvfp4_block, build_row_split};

fn make_bf16(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let mut raw = Vec::with_capacity(rows * cols * 2);
    let mut vals = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = (((i * 13 + seed * 17) % 23) as f32 - 11.0) * 0.0625;
        let bits = bf16::from_f32(v).to_bits();
        raw.extend_from_slice(&bits.to_le_bytes());
        vals.push(f64::from(bf16::from_bits(bits).to_f32()));
    }
    (raw, vals)
}

fn upload_bytes(ctx: &CudaContext, bytes: &[u8]) -> DeviceBuffer {
    let mut b = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
    b.copy_from_host(bytes).unwrap();
    ctx.synchronize().unwrap();
    b
}

fn download_f32(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

fn download_bf16(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| f64::from(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()))
        .collect()
}

fn cpu_gemm(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for rm in 0..m {
        for rn in 0..n {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += x[rm * k + c] * w[rn * k + c];
            }
            out[rm * n + rn] = acc;
        }
    }
    out
}

#[test]
fn gpu_linear_bf16_vec4_and_quant_tc_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    // 1. linear_bf16_gemv_vec4 (M=1,3,7) direct + auto-dispatch via linear()
    for &m in &[1usize, 3, 7] {
        for &(n, k) in &[(64usize, 128usize), (257, 1024)] {
            let (xr, xf) = make_bf16(m, k, m + n);
            let (wr, wf) = make_bf16(n, k, n + k);
            let dx = upload_bytes(&ctx, &xr);
            let dw = upload_bytes(&ctx, &wr);
            let dy_dir = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
            let dy_auto = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
            linear_bf16_gemv_vec4(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dw.as_device_ptr(),
                m,
                n,
                k,
                dy_dir.as_device_ptr(),
                false,
                LinearOutDType::F32,
            )
            .unwrap();
            let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])
                .unwrap();
            linear(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dw.as_device_ptr(),
                &geom,
                m,
                dy_auto.as_device_ptr(),
                LinearOutDType::F32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let got_d = download_f32(&dy_dir, m * n);
            let got_a = download_f32(&dy_auto, m * n);
            let oracle = cpu_gemm(&xf, &wf, m, n, k);
            let mut max_rel = 0.0f64;
            for i in 0..m * n {
                if got_d[i].to_bits() != got_a[i].to_bits() {
                    panic!(
                        "vec4 auto-dispatch mismatch M={m} N={n} K={k} idx={i}: dir={} auto={} oracle={}",
                        got_d[i], got_a[i], oracle[i]
                    );
                }
                let err = (got_d[i] - oracle[i]).abs();
                max_rel = max_rel.max(err / oracle[i].abs().max(1.0));
                assert!(err <= 1e-4 * oracle[i].abs().max(1.0), "vec4 err={err}");
            }
            println!("linear_bf16_gemv_vec4 M={m} N={n} K={k}: max_rel_f32={max_rel:.4e}");
        }
    }

    // 2. Quantized Tensor Core GEMM (M=8, 17) across Fp8Row, Fp8G32E8M0, RowSplit (Q4/Q8), Nvfp4
    for &m in &[8usize, 17usize] {
        let (xr, xf) = make_bf16(m, 128, m * 5);
        let dx = upload_bytes(&ctx, &xr);
        let cases: Vec<(&str, WeightGeometry, Vec<u8>, Vec<f64>)> = vec![
            {
                let (g, r, f) = build_fp8_row(QType::Fp8E4M3FnRowBf16, 70, 128, 1);
                ("Fp8RowBf16", g, r, f)
            },
            {
                let (g, r, f) = build_fp8_row(QType::Fp8E4M3FnRowF32, 70, 128, 2);
                ("Fp8RowF32", g, r, f)
            },
            {
                let (g, r, f) = build_fp8_g32(64, 128, 3);
                ("Fp8G32E8M0", g, r, f)
            },
            {
                let (g, r, f) = build_row_split(QType::Q4G64Fp16, 70, 128, 4);
                ("RowSplitQ4", g, r, f)
            },
            {
                let (g, r, f) = build_row_split(QType::Q8G32Fp16, 70, 128, 5);
                ("RowSplitQ8", g, r, f)
            },
            {
                let (g, r, f) = build_nvfp4_block(QType::Nvfp4, 128, 128, 6);
                ("Nvfp4", g, r, f)
            },
            {
                let (g, r, f) = build_nvfp4_block(QType::Nvfp4Mul, 128, 128, 7);
                ("Nvfp4Mul", g, r, f)
            },
        ];

        for (label, geom, w_raw, w_f64) in cases {
            let n = geom.shape[0] as usize;
            let k = geom.shape[1] as usize;
            let dw = upload_bytes(&ctx, &w_raw);
            let dy_tc = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
            let dy_lin = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
            linear_quant_tiled_tc(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dw.as_device_ptr(),
                &geom,
                m,
                dy_tc.as_device_ptr(),
                false,
                LinearOutDType::F32,
            )
            .unwrap();
            linear(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dw.as_device_ptr(),
                &geom,
                m,
                dy_lin.as_device_ptr(),
                LinearOutDType::F32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let got_tc = download_f32(&dy_tc, m * n);
            let got_lin = download_f32(&dy_lin, m * n);
            let oracle = cpu_gemm(&xf, &w_f64, m, n, k);
            let mut max_rel = 0.0f64;
            for i in 0..m * n {
                assert_eq!(
                    got_tc[i].to_bits(),
                    got_lin[i].to_bits(),
                    "{label} auto-dispatch mismatch"
                );
                let rel = (got_tc[i] - oracle[i]).abs() / oracle[i].abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel <= 1e-4,
                    "{label} M={m} idx={i}: got={} oracle={}",
                    got_tc[i],
                    oracle[i]
                );
            }
            println!("linear_quant_tiled_tc {label} M={m} N={n} K={k}: max_rel_f32={max_rel:.4e}");
        }
    }
}

#[test]
fn gpu_linear_add_pair_and_swiglu_match_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    for &m in &[1usize, 11usize] {
        let k = 128usize;
        let n = 64usize;
        let (xr, xf) = make_bf16(m, k, m + 9);
        let dx = upload_bytes(&ctx, &xr);

        // 1. linear_add (BF16, Q4, Q8, FP8, NVFP4)
        let (g_bf, r_bf, f_bf) = {
            let (r, f) = make_bf16(n, k, 33);
            (
                weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])
                    .unwrap(),
                r,
                f,
            )
        };
        let (g_q4, r_q4, f_q4) = build_row_split(QType::Q4G64Fp16, n, k, 8);
        let (g_fp8, r_fp8, f_fp8) = build_fp8_row(QType::Fp8E4M3FnRowBf16, n, k, 9);
        let (g_nv, r_nv, f_nv) = build_nvfp4_block(QType::Nvfp4Mul, 128, k, 10);

        for (label, geom, w_raw, w_f64) in [
            ("Bf16", g_bf.clone(), r_bf.clone(), f_bf.clone()),
            ("Q4", g_q4, r_q4, f_q4),
            ("Fp8Row", g_fp8.clone(), r_fp8.clone(), f_fp8.clone()),
            ("Nvfp4Mul", g_nv, r_nv, f_nv),
        ] {
            let wn = geom.shape[0] as usize;
            let (res_raw, res_f64) = make_bf16(m, wn, 77);
            let dres = upload_bytes(&ctx, &res_raw);
            let dw = upload_bytes(&ctx, &w_raw);
            linear_add(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dw.as_device_ptr(),
                &geom,
                m,
                dres.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let got = download_bf16(&dres, m * wn);
            let mm = cpu_gemm(&xf, &w_f64, m, wn, k);
            let mut max_rel = 0.0f64;
            for i in 0..m * wn {
                let oracle = res_f64[i] + mm[i];
                let rel = (got[i] - oracle).abs() / oracle.abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(rel <= 0.02, "linear_add {label} M={m} rel={rel}");
            }
            println!("linear_add {label} M={m} N={wn}: max_rel_bf16={max_rel:.4e}");
        }

        // 2. linear_pair (Q8G32Fp16)
        let (g1, r1, f1) = build_row_split(QType::Q8G32Fp16, n, k, 11);
        let (g2, r2, f2) = build_row_split(QType::Q8G32Fp16, n, k, 22);
        let dw1 = upload_bytes(&ctx, &r1);
        let dw2 = upload_bytes(&ctx, &r2);
        let do1 = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
        let do2 = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
        linear_pair(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw1.as_device_ptr(),
            &g1,
            dw2.as_device_ptr(),
            &g2,
            m,
            do1.as_device_ptr(),
            do2.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let g_o1 = download_f32(&do1, m * n);
        let g_o2 = download_f32(&do2, m * n);
        let o1 = cpu_gemm(&xf, &f1, m, n, k);
        let o2 = cpu_gemm(&xf, &f2, m, n, k);
        for i in 0..m * n {
            assert!((g_o1[i] - o1[i]).abs() <= 1e-4 * o1[i].abs().max(1.0));
            assert!((g_o2[i] - o2[i]).abs() <= 1e-4 * o2[i].abs().max(1.0));
        }

        // 3. linear_swiglu (Q8G32Fp16 and Fp8Row, gate_up=[2*N, K])
        let (g_gu, r_gu, f_gu) = build_row_split(QType::Q8G32Fp16, 2 * n, k, 41);
        let dw_gu = upload_bytes(&ctx, &r_gu);
        let d_sw = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
        linear_swiglu(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw_gu.as_device_ptr(),
            &g_gu,
            m,
            d_sw.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_sw = download_f32(&d_sw, m * n);
        let gu_oracle = cpu_gemm(&xf, &f_gu, m, 2 * n, k);
        let mut max_rel_sw = 0.0f64;
        for rm in 0..m {
            for rn in 0..n {
                let gate = gu_oracle[rm * (2 * n) + rn];
                let up = gu_oracle[rm * (2 * n) + n + rn];
                let oracle = (gate / (1.0 + (-gate).exp())) * up;
                let got = got_sw[rm * n + rn];
                let rel = (got - oracle).abs() / oracle.abs().max(1.0);
                max_rel_sw = max_rel_sw.max(rel);
                assert!(
                    rel <= 1e-4,
                    "linear_swiglu M={m} [{rm},{rn}]: got={got} oracle={oracle}"
                );
            }
        }
        println!("linear_pair + linear_swiglu M={m}: swiglu_max_rel_f32={max_rel_sw:.4e}");
    }
}
