//! Real RTX 5060 Ti numerical oracle validation for ALL 6 `linear` weight
//! formats (`Bf16`, `RowSplit` Q2..Q8, `RowScale` FP8 BF16/F32, `BlockScaleK16M128x4`
//! NVFP4/NVFP4_MUL, `G32ScaleRows16` MXFP8, and `Rg16` NVFP4) across `M=1` and `M=5`.

use half::{bf16, f16};
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::{decode_e2m1_f64, decode_e4m3fn_f64, decode_ue8m0_f64};
use infernix_core::weight::{
    QType, QuantLayout, WeightGeometry, weight_geometry, weight_scale_offset,
};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};

fn upload_bf16_matrix(ctx: &CudaContext, m: usize, k: usize) -> (DeviceBuffer, Vec<f64>) {
    let mut raw = Vec::with_capacity(m * k * 2);
    let mut vals = Vec::with_capacity(m * k);
    for i in 0..(m * k) {
        let f = ((i % 17) as f32 - 8.0) * 0.125;
        let bits = bf16::from_f32(f).to_bits();
        raw.extend_from_slice(&bits.to_le_bytes());
        vals.push(f64::from(bf16::from_bits(bits).to_f32()));
    }
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    (buf, vals)
}

#[allow(clippy::too_many_arguments)]
fn run_and_check_oracle(
    cache: &KernelCache,
    ctx: &CudaContext,
    stream: &CudaStream,
    x: &[f64],
    dx: &DeviceBuffer,
    w_raw: &[u8],
    w_f64: &[f64],
    geom: &WeightGeometry,
    m: usize,
    label: &str,
) {
    let n = geom.shape[0] as usize;
    let k = geom.shape[1] as usize;
    let mut dw = DeviceBuffer::alloc(ctx, w_raw.len()).unwrap();
    dw.copy_from_host(w_raw).unwrap();

    // Test both FP32 output (exact float check) and BF16 output
    let dy_f32 = DeviceBuffer::alloc(ctx, m * n * 4).unwrap();
    linear(
        cache,
        ctx,
        stream,
        dx.as_device_ptr(),
        dw.as_device_ptr(),
        geom,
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
        dx.as_device_ptr(),
        dw.as_device_ptr(),
        geom,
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
                oracle += x[row_m * k + c] * w_f64[row_n * k + c];
            }
            let idx = row_m * n + row_n;
            let got_f32 = f64::from(f32::from_le_bytes(
                raw_f32[idx * 4..idx * 4 + 4].try_into().unwrap(),
            ));
            let tol_f32 = 1e-4 * oracle.abs().max(1.0);
            assert!(
                (got_f32 - oracle).abs() <= tol_f32,
                "{label} M={m} F32 [{row_m},{row_n}]: got={got_f32} oracle={oracle}"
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
                "{label} M={m} BF16 [{row_m},{row_n}]: got={got_bf16} oracle={oracle}"
            );
        }
    }
}

#[test]
fn gpu_linear_dense_row_split_and_fp8_row() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    for &m in &[1usize, 5usize] {
        // 1. Dense BF16 [4, 64]
        let (dx64, x64) = upload_bf16_matrix(&ctx, m, 64);
        let geom_bf = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[4, 64]).unwrap();
        let mut w_raw = Vec::with_capacity(4 * 64 * 2);
        let mut w_f64 = Vec::with_capacity(4 * 64);
        for i in 0..(4 * 64) {
            let bits = bf16::from_f32(((i % 13) as f32 - 6.0) * 0.25).to_bits();
            w_raw.extend_from_slice(&bits.to_le_bytes());
            w_f64.push(f64::from(bf16::from_bits(bits).to_f32()));
        }
        run_and_check_oracle(
            &cache, &ctx, &stream, &x64, &dx64, &w_raw, &w_f64, &geom_bf, m, "bf16",
        );

        // 2. RowSplit Q2/Q4/Q5/Q6/Q8 [4, 128]
        let (dx128, x128) = upload_bf16_matrix(&ctx, m, 128);
        for qtype in [
            QType::Q2G64Fp16,
            QType::Q4G64Fp16,
            QType::Q5G64Fp16,
            QType::Q6G64Fp16,
            QType::Q8G32Fp16,
        ] {
            let geom = weight_geometry(qtype, QuantLayout::RowSplit, &[4, 128]).unwrap();
            let mut buf = vec![0u8; geom.bytes as usize];
            let gs = geom.group_size as usize;
            let groups = 128 / gs;
            let mut w_ref = vec![0.0f64; 4 * 128];

            for r in 0..4usize {
                for g in 0..groups {
                    let s_bits = f16::from_f32(0.5 + (r + g) as f32 * 0.25).to_bits();
                    let soff =
                        geom.scale_offset as usize + r * geom.scale_bytes_per_row as usize + g * 2;
                    buf[soff..soff + 2].copy_from_slice(&s_bits.to_le_bytes());
                    let scale = f64::from(f16::from_bits(s_bits).to_f32());
                    for elem in 0..gs {
                        let c = g * gs + elem;
                        let signed_code: i32 = match qtype {
                            QType::Q2G64Fp16 => ((c % 4) as i32) - 2,
                            QType::Q4G64Fp16 => ((c % 15) as i32) - 7,
                            QType::Q5G64Fp16 => ((c % 31) as i32) - 15,
                            QType::Q6G64Fp16 => ((c % 61) as i32) - 30,
                            QType::Q8G32Fp16 => ((c % 25) as i32) - 12,
                            _ => unreachable!(),
                        };
                        w_ref[r * 128 + c] = f64::from(signed_code) * scale;
                        let crow = r * geom.code_bytes_per_row as usize;
                        let hrow = geom.high_offset as usize + r * geom.high_bytes_per_row as usize;
                        match qtype {
                            QType::Q8G32Fp16 => {
                                buf[crow + c] = (signed_code as i8) as u8;
                            }
                            QType::Q2G64Fp16 => {
                                let u = (signed_code & 0x03) as u8;
                                buf[crow + g * 16 + elem / 4] |= u << ((elem % 4) * 2);
                            }
                            QType::Q4G64Fp16 => {
                                let u = (signed_code & 0x0F) as u8;
                                buf[crow + g * 32 + elem / 2] |= u << ((elem % 2) * 4);
                            }
                            QType::Q5G64Fp16 => {
                                let u = (signed_code & 0x1F) as u8;
                                buf[crow + g * 32 + elem / 2] |= (u & 0x0F) << ((elem % 2) * 4);
                                buf[hrow + g * 8 + elem / 8] |= ((u >> 4) & 1) << (elem % 8);
                            }
                            QType::Q6G64Fp16 => {
                                let u = (signed_code & 0x3F) as u8;
                                buf[crow + g * 32 + elem / 2] |= (u & 0x0F) << ((elem % 2) * 4);
                                let bp = elem * 2;
                                buf[hrow + g * 16 + bp / 8] |= ((u >> 4) & 0x03) << (bp % 8);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            run_and_check_oracle(
                &cache,
                &ctx,
                &stream,
                &x128,
                &dx128,
                &buf,
                &w_ref,
                &geom,
                m,
                &format!("{qtype:?}"),
            );
        }

        // 3. FP8 RowScale (BF16 and F32)
        for qtype in [QType::Fp8E4M3FnRowBf16, QType::Fp8E4M3FnRowF32] {
            let geom = weight_geometry(qtype, QuantLayout::RowScale, &[4, 64]).unwrap();
            let mut buf = vec![0u8; geom.bytes as usize];
            let mut w_ref = vec![0.0f64; 4 * 64];
            let code_pool = [0x38u8, 0x3C, 0xB8, 0x40, 0x00, 0x30]; // 1.0, 1.5, -1.0, 2.0, 0.0, 0.5
            for r in 0..4usize {
                let sc_f32 = 0.75 + (r as f32) * 0.5;
                let sc = if qtype == QType::Fp8E4M3FnRowF32 {
                    let p = geom.scale_offset as usize + r * 4;
                    buf[p..p + 4].copy_from_slice(&sc_f32.to_le_bytes());
                    f64::from(sc_f32)
                } else {
                    let bits = bf16::from_f32(sc_f32).to_bits();
                    let p = geom.scale_offset as usize + r * 2;
                    buf[p..p + 2].copy_from_slice(&bits.to_le_bytes());
                    f64::from(bf16::from_bits(bits).to_f32())
                };
                for c in 0..64usize {
                    let code = code_pool[(r * 13 + c) % code_pool.len()];
                    buf[r * 64 + c] = code;
                    w_ref[r * 64 + c] = decode_e4m3fn_f64(code).unwrap() * sc;
                }
            }
            run_and_check_oracle(
                &cache,
                &ctx,
                &stream,
                &x64,
                &dx64,
                &buf,
                &w_ref,
                &geom,
                m,
                &format!("{qtype:?}"),
            );
        }
    }
}

#[test]
fn gpu_linear_nvfp4_block_mxfp8_and_rg16() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    for &m in &[1usize, 5usize] {
        // 4. BlockScaleK16M128x4 (`Nvfp4` and `Nvfp4Mul`) [128, 64]
        let (dx64, x64) = upload_bf16_matrix(&ctx, m, 64);
        for qtype in [QType::Nvfp4, QType::Nvfp4Mul] {
            let geom =
                weight_geometry(qtype, QuantLayout::BlockScaleK16M128x4, &[128, 64]).unwrap();
            let mut buf = vec![0u8; geom.bytes as usize];
            let coeff = 2.5f32;
            buf[geom.divisor_offset as usize..geom.divisor_offset as usize + 4]
                .copy_from_slice(&coeff.to_le_bytes());
            let mut w_ref = vec![0.0f64; 128 * 64];
            let scale_codes = [0x38u8, 0x3C, 0x30, 0x40];
            for r in 0..128usize {
                for g in 0..4usize {
                    let sw = scale_codes[(r + g) % scale_codes.len()];
                    let soff = weight_scale_offset(&geom, r as u64, g as u64).unwrap() as usize;
                    buf[soff] = sw;
                    let s_val = decode_e4m3fn_f64(sw).unwrap();
                    for elem in 0..16usize {
                        let c = g * 16 + elem;
                        let nib = ((r + c) % 16) as u8;
                        buf[r * 32 + c / 2] |= nib << ((c % 2) * 4);
                        let raw = decode_e2m1_f64(nib) * s_val;
                        w_ref[r * 64 + c] = if qtype == QType::Nvfp4Mul {
                            raw * f64::from(coeff)
                        } else {
                            raw / f64::from(coeff)
                        };
                    }
                }
            }
            run_and_check_oracle(
                &cache,
                &ctx,
                &stream,
                &x64,
                &dx64,
                &buf,
                &w_ref,
                &geom,
                m,
                &format!("block_{qtype:?}"),
            );
        }

        // 5. G32ScaleRows16 (MXFP8) [16, 64]
        let geom_mx = weight_geometry(
            QType::Fp8E4M3FnG32E8M0,
            QuantLayout::G32ScaleRows16,
            &[16, 64],
        )
        .unwrap();
        let mut mx_buf = vec![0u8; geom_mx.bytes as usize];
        let mut mx_ref = vec![0.0f64; 16 * 64];
        let code_pool = [0x38u8, 0x3C, 0xB8, 0x30];
        for r in 0..16usize {
            for g in 0..2usize {
                let s_word = (126 + (r + g) % 4) as u8;
                let soff = geom_mx.scale_offset as usize + (r / 16) * 2 * 16 + g * 16 + (r % 16);
                mx_buf[soff] = s_word;
                let sc = decode_ue8m0_f64(s_word).unwrap();
                for elem in 0..32usize {
                    let c = g * 32 + elem;
                    let code = code_pool[(r + c) % code_pool.len()];
                    mx_buf[r * 64 + c] = code;
                    mx_ref[r * 64 + c] = decode_e4m3fn_f64(code).unwrap() * sc;
                }
            }
        }
        run_and_check_oracle(
            &cache,
            &ctx,
            &stream,
            &x64,
            &dx64,
            &mx_buf,
            &mx_ref,
            &geom_mx,
            m,
            "mxfp8_g32_rows16",
        );

        // 6. Rg16 (NVFP4_MUL 144-byte units) [16, 32]
        let (dx32, x32) = upload_bf16_matrix(&ctx, m, 32);
        let geom_rg = weight_geometry(QType::Nvfp4Mul, QuantLayout::Rg16, &[16, 32]).unwrap();
        let mut rg_buf = vec![0u8; geom_rg.bytes as usize];
        let mut rg_ref = vec![0.0f64; 16 * 32];
        let mult = 1.5f32;
        rg_buf[geom_rg.divisor_offset as usize..geom_rg.divisor_offset as usize + 4]
            .copy_from_slice(&mult.to_le_bytes());
        for blk in 0..2usize {
            let uoff = blk * 144;
            for r_in in 0..16usize {
                let sw = if (r_in + blk).is_multiple_of(2) {
                    0x38
                } else {
                    0x3C
                };
                rg_buf[uoff + 128 + r_in] = sw;
            }
            for q in 0..4usize {
                for j in 0..32usize {
                    let row_half = j / 4;
                    let kk = j % 4;
                    let c = blk * 16 + q * 4 + kk;
                    let nib_lo = ((row_half + c) % 8) as u8;
                    let nib_hi = ((row_half + 8 + c) % 16) as u8;
                    rg_buf[uoff + q * 32 + j] = nib_lo | (nib_hi << 4);
                    let s_lo = decode_e4m3fn_f64(rg_buf[uoff + 128 + row_half]).unwrap();
                    let s_hi = decode_e4m3fn_f64(rg_buf[uoff + 128 + 8 + row_half]).unwrap();
                    rg_ref[row_half * 32 + c] = decode_e2m1_f64(nib_lo) * s_lo * f64::from(mult);
                    rg_ref[(8 + row_half) * 32 + c] =
                        decode_e2m1_f64(nib_hi) * s_hi * f64::from(mult);
                }
            }
        }
        run_and_check_oracle(
            &cache,
            &ctx,
            &stream,
            &x32,
            &dx32,
            &rg_buf,
            &rg_ref,
            &geom_rg,
            m,
            "nvfp4_rg16",
        );
    }
}
