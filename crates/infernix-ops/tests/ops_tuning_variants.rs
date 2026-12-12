//! Real RTX 5060 Ti validation of parameterized CUDA kernel tiles, shared-memory
//! block sizes up to 1024 threads, and sampling search iterations.

mod quant_builders;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_core::tuning::{TuningConfig, install_tuning, reset_tuning};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::adapters::direction_cut_bf16;
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::kv_quant::{PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::lossless::lossless_attention;
use infernix_ops::moe_sampling::{argmax_f32, sample_logits_f32};
use infernix_ops::stream_mix::block_residual_mix_bf16;
use quant_builders::{build_fp8_g32, build_fp8_row, build_nvfp4_block, build_row_split};

struct ResetGuard;
impl Drop for ResetGuard {
    fn drop(&mut self) {
        reset_tuning();
    }
}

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

fn upload(ctx: &CudaContext, bytes: &[u8]) -> DeviceBuffer {
    let mut b = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
    b.copy_from_host(bytes).unwrap();
    b
}

fn download_f32(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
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
fn alternate_tc_tiles_and_crossover_match_oracle() {
    let _guard = ResetGuard;
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let (m, n, k) = (70usize, 130usize, 128usize);
    let (xb, xf) = make_bf16(m, k, 1);
    let (wb, wf) = make_bf16(n, k, 2);
    let x_dev = upload(&ctx, &xb);
    let w_dev = upload(&ctx, &wb);
    let y_dev = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
    let geom =
        weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64]).unwrap();
    let oracle = cpu_gemm(&xf, &wf, m, n, k);

    for &(bm, bn, bk, wm, wn) in &[
        (32, 64, 64, 2, 2),
        (64, 64, 64, 4, 2),
        (64, 128, 64, 4, 2),
        (32, 64, 32, 2, 2),
    ] {
        let mut cfg = TuningConfig::default();
        cfg.ops.bf16_tc_bm = bm;
        cfg.ops.bf16_tc_bn = bn;
        cfg.ops.bf16_tc_bk = bk;
        cfg.ops.bf16_tc_warps_m = wm;
        cfg.ops.bf16_tc_warps_n = wn;
        install_tuning(cfg).unwrap();

        linear(
            &cache,
            &ctx,
            &stream,
            x_dev.as_device_ptr(),
            w_dev.as_device_ptr(),
            &geom,
            m,
            y_dev.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got = download_f32(&y_dev, m * n);
        let max_err = got
            .iter()
            .zip(&oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-4,
            "BF16 tile {bm}x{bn}x{bk} ({wm}x{wn}) max_err={max_err}"
        );
    }

    // Quantized TC with tiled_min_m = 2 at M = 3
    let (qm, qn, qk) = (3usize, 72usize, 128usize);
    let (qxb, qxf) = make_bf16(qm, qk, 5);
    let qx_dev = upload(&ctx, &qxb);
    let qy_dev = DeviceBuffer::alloc(&ctx, qm * qn * 4).unwrap();

    let (q4_geom, q4_bytes, q4_f) = build_row_split(QType::Q4G64Fp16, qn, qk, 7);
    let q4_dev = upload(&ctx, &q4_bytes);
    let q4_oracle = cpu_gemm(&qxf, &q4_f, qm, qn, qk);

    let (fp8_geom, fp8_bytes, fp8_f) = build_fp8_row(QType::Fp8E4M3FnRowBf16, qn, qk, 9);
    let fp8_dev = upload(&ctx, &fp8_bytes);
    let fp8_oracle = cpu_gemm(&qxf, &fp8_f, qm, qn, qk);

    let (g32_geom, g32_bytes, g32_f) = build_fp8_g32(64, qk, 11);
    let g32_dev = upload(&ctx, &g32_bytes);
    let g32_oracle = cpu_gemm(&qxf, &g32_f, qm, 64, qk);

    let (nv_geom, nv_bytes, nv_f) = build_nvfp4_block(QType::Nvfp4Mul, 128, qk, 13);
    let nv_dev = upload(&ctx, &nv_bytes);
    let nv_oracle = cpu_gemm(&qxf, &nv_f, qm, 128, qk);
    let nv_y_dev = DeviceBuffer::alloc(&ctx, qm * 128 * 4).unwrap();

    for &(bm, bn, bk, wm, wn) in &[(64, 64, 64, 4, 2), (64, 128, 64, 4, 2)] {
        let mut cfg = TuningConfig::default();
        cfg.ops.tiled_min_m = 2;
        cfg.ops.quant_tc_bm = bm;
        cfg.ops.quant_tc_bn = bn;
        cfg.ops.quant_tc_bk = bk;
        cfg.ops.quant_tc_warps_m = wm;
        cfg.ops.quant_tc_warps_n = wn;
        install_tuning(cfg).unwrap();

        linear(
            &cache,
            &ctx,
            &stream,
            qx_dev.as_device_ptr(),
            q4_dev.as_device_ptr(),
            &q4_geom,
            qm,
            qy_dev.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_q4 = download_f32(&qy_dev, qm * qn);
        let err_q4 = got_q4
            .iter()
            .zip(&q4_oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_q4 < 5e-2, "Q4 tile {bm}x{bn}x{bk} err={err_q4}");

        linear(
            &cache,
            &ctx,
            &stream,
            qx_dev.as_device_ptr(),
            fp8_dev.as_device_ptr(),
            &fp8_geom,
            qm,
            qy_dev.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_fp8 = download_f32(&qy_dev, qm * qn);
        let err_fp8 = got_fp8
            .iter()
            .zip(&fp8_oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_fp8 < 5e-2, "FP8 tile {bm}x{bn}x{bk} err={err_fp8}");

        linear(
            &cache,
            &ctx,
            &stream,
            qx_dev.as_device_ptr(),
            g32_dev.as_device_ptr(),
            &g32_geom,
            qm,
            qy_dev.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_g32 = download_f32(&qy_dev, qm * 64);
        let err_g32 = got_g32
            .iter()
            .zip(&g32_oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_g32 < 5e-2, "FP8G32 tile {bm}x{bn}x{bk} err={err_g32}");

        linear(
            &cache,
            &ctx,
            &stream,
            qx_dev.as_device_ptr(),
            nv_dev.as_device_ptr(),
            &nv_geom,
            qm,
            nv_y_dev.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_nv = download_f32(&nv_y_dev, qm * 128);
        let err_nv = got_nv
            .iter()
            .zip(&nv_oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_nv < 5e-2, "NVFP4 tile {bm}x{bn}x{bk} err={err_nv}");
    }
}

#[test]
fn widened_1024_blocks_kv_quant_and_sampling_iters_work_on_gpu() {
    let _guard = ResetGuard;
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let mut cfg = TuningConfig::default();
    cfg.ops.adapters_block_threads = 1024;
    cfg.ops.stream_mix_block_threads = 1024;
    cfg.ops.lossless_block_threads = 1024;
    cfg.ops.kv_quant_block_threads = 512;
    cfg.ops.argmax_block_threads = 1024;
    cfg.ops.sample_block_threads = 1024;
    cfg.ops.sample_topk_iters = 24;
    cfg.ops.sample_topp_iters = 24;
    install_tuning(cfg).unwrap();

    // 1. direction_cut_bf16 (previously capped at 256 due to warp_sums[8])
    let (xb, _) = make_bf16(4, 1024, 3);
    let x_dev = upload(&ctx, &xb);
    let mut u_host = vec![0.0f32; 1024];
    u_host[0] = 1.0;
    let u_bytes: Vec<u8> = u_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let u_dev = upload(&ctx, &u_bytes);
    direction_cut_bf16(
        &cache,
        &ctx,
        &stream,
        x_dev.as_device_ptr(),
        u_dev.as_device_ptr(),
        4,
        1024,
        1.0,
    )
    .unwrap();

    // 2. block_residual_mix_bf16 (previously capped at 256 due to warp_a/b[8])
    let (blkb, _) = make_bf16(8, 512, 4);
    let blk_dev = upload(&ctx, &blkb);
    let q_bytes = vec![0u8; 512 * 4];
    let q_dev = upload(&ctx, &q_bytes);
    let out_dev = DeviceBuffer::alloc(&ctx, 2 * 512 * 2).unwrap();
    block_residual_mix_bf16(
        &cache,
        &ctx,
        &stream,
        blk_dev.as_device_ptr(),
        q_dev.as_device_ptr(),
        out_dev.as_device_ptr(),
        2,
        4,
        512,
        1e-6,
    )
    .unwrap();

    // 3. lossless_attention (previously capped at 256 due to smem_partial[8][32])
    let (qkb, _) = make_bf16(4, 2 * 256, 6);
    let q_att = upload(&ctx, &qkb);
    let k_att = upload(&ctx, &qkb);
    let v_att = upload(&ctx, &qkb);
    let o_att = DeviceBuffer::alloc(&ctx, 4 * 2 * 256 * 4).unwrap();
    lossless_attention(
        &cache,
        &ctx,
        &stream,
        q_att.as_device_ptr(),
        k_att.as_device_ptr(),
        v_att.as_device_ptr(),
        None,
        o_att.as_device_ptr(),
        4,
        0,
        2,
        2,
        256,
        0.0625,
        0,
        LinearOutDType::F32,
    )
    .unwrap();

    // 4. kv_quant at 512 threads (16 warps)
    let layout = paged_kv_storage_layout(KvCacheStorage::Fp8E4M3Row256, 256).unwrap();
    let kd_bytes =
        2 * 64 * (layout.key.data_leading_extent as usize) * dtype_size(layout.key.data_dtype);
    let vd_bytes =
        2 * 64 * (layout.value.data_leading_extent as usize) * dtype_size(layout.value.data_dtype);
    let ks_bytes =
        2 * 64 * (layout.key.scale_leading_extent as usize) * dtype_size(layout.key.scale_dtype);
    let vs_bytes = 2
        * 64
        * (layout.value.scale_leading_extent as usize)
        * dtype_size(layout.value.scale_dtype);
    let kd = DeviceBuffer::alloc(&ctx, kd_bytes).unwrap();
    let vd = DeviceBuffer::alloc(&ctx, vd_bytes).unwrap();
    let ks = DeviceBuffer::alloc(&ctx, ks_bytes.max(16)).unwrap();
    let vs = DeviceBuffer::alloc(&ctx, vs_bytes.max(16)).unwrap();
    let pt_bytes: Vec<u8> = 0i32.to_le_bytes().to_vec();
    let pt_dev = upload(&ctx, &pt_bytes);
    let planes = PagedKvPlanes {
        k_data: kd.as_device_ptr(),
        v_data: vd.as_device_ptr(),
        k_scale: ks.as_device_ptr(),
        v_scale: vs.as_device_ptr(),
    };
    kv_cache_append_quant(
        &cache,
        &ctx,
        &stream,
        KvCacheStorage::Fp8E4M3Row256,
        k_att.as_device_ptr(),
        v_att.as_device_ptr(),
        planes,
        pt_dev.as_device_ptr(),
        0,
        4,
        2,
        256,
    )
    .unwrap();
    paged_softmax_attention_quant(
        &cache,
        &ctx,
        &stream,
        KvCacheStorage::Fp8E4M3Row256,
        q_att.as_device_ptr(),
        planes,
        pt_dev.as_device_ptr(),
        o_att.as_device_ptr(),
        4,
        0,
        2,
        2,
        256,
        0.0625,
        0,
        None,
    )
    .unwrap();

    // 5. argmax & sampling at 1024 threads and 24 search iterations
    let mut logits = vec![-5.0f32; 4096];
    logits[1337] = 10.0;
    let l_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let l_dev = upload(&ctx, &l_bytes);
    let tok_dev = DeviceBuffer::alloc(&ctx, 4).unwrap();
    argmax_f32(
        &cache,
        &ctx,
        &stream,
        l_dev.as_device_ptr(),
        tok_dev.as_device_ptr(),
        4096,
    )
    .unwrap();
    sample_logits_f32(
        &cache,
        &ctx,
        &stream,
        l_dev.as_device_ptr(),
        tok_dev.as_device_ptr(),
        4096,
        0.7,
        1,
        0.9,
        0.0,
        42,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut tok_raw = [0u8; 4];
    tok_dev.copy_to_host(&mut tok_raw).unwrap();
    assert_eq!(i32::from_le_bytes(tok_raw), 1337);
}
