//! Reproducible GPU kernel microbenchmarks (`bench-kernels`) covering NVFP4 GEMV/TC/add,
//! BF16 GEMV/TC, GDN dk128 recurrence, FP8 Split-K paged KV, and vocab-248k argmax/sample.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer, inspect_device};
use infernix_core::kv_format::{KvCacheStorage, PAGED_KV_PAGE_SIZE, paged_kv_storage_layout};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::kv_quant::{
    PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant_splitk,
};
use infernix_ops::linear::{LinearOutDType, linear};
use infernix_ops::linear_attention::gated_delta_rule_f32;
use infernix_ops::linear_tc::linear_add;
use infernix_ops::moe_sampling::{argmax_with_logprob_f32, sample_logits_with_logprob_f32};
use serde_json::{Value, json};

use crate::bench_kernels_helpers::{
    alloc_nvfp4_weights, alloc_pattern_bf16, alloc_pattern_f32, bench_elementwise_metrics,
    record_metric, time_gpu_op,
};

pub fn parse_and_run_bench_kernels(args: &[String]) -> Result<(), String> {
    let (mut device, mut iters, mut warmup, mut json_out) = (0i32, 40usize, 8usize, false);
    let mut i = 0usize;
    while i < args.len() {
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx).cloned().ok_or("missing option value".into())
        };
        match args[i].as_str() {
            "--device" => device = next(&mut i)?.parse().map_err(|_| "invalid --device")?,
            "--iters" => iters = next(&mut i)?.parse().map_err(|_| "invalid --iters")?,
            "--warmup" => warmup = next(&mut i)?.parse().map_err(|_| "invalid --warmup")?,
            "--json" => json_out = true,
            other => return Err(format!("unknown bench-kernels option '{other}'")),
        }
        i += 1;
    }
    if iters == 0 {
        return Err("--iters must be >= 1".into());
    }

    let info = inspect_device(device).map_err(|e| e.to_string())?;
    let ctx = CudaContext::new(device).map_err(|e| e.to_string())?;
    let stream = CudaStream::new(&ctx).map_err(|e| e.to_string())?;
    let cache = KernelCache::new();
    let mut metrics = Vec::<Value>::new();

    // 1. NVFP4 decode GEMV M=1 (1x5120 @ 17408x5120^T), M=1 linear_add (1x17408 @ 5120x17408^T), prefill TC M=128
    {
        let (k, n) = (5120usize, 17408usize);
        let (geom_up, d_w_up) = alloc_nvfp4_weights(&ctx, n, k)?;
        let d_x = alloc_pattern_bf16(&ctx, 128 * k, 0.02)?;
        let d_y = DeviceBuffer::alloc(&ctx, 128 * n * 2).map_err(|e| e.to_string())?;

        let ms_m1 = time_gpu_op(&ctx, &stream, warmup, iters, || {
            linear(
                &cache,
                &ctx,
                &stream,
                d_x.as_device_ptr(),
                d_w_up.as_device_ptr(),
                &geom_up,
                1,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "nvfp4_gemv_1x5120x17408",
            ms_m1,
            geom_up.bytes as f64,
            "GB/s",
        ));

        let ms_m128 = time_gpu_op(&ctx, &stream, warmup, iters / 2, || {
            linear(
                &cache,
                &ctx,
                &stream,
                d_x.as_device_ptr(),
                d_w_up.as_device_ptr(),
                &geom_up,
                128,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "nvfp4_tc_128x5120x17408",
            ms_m128,
            (2.0 * 128.0 * (n as f64) * (k as f64)) / 1e3,
            "TFLOP/s",
        ));
        drop(d_w_up);

        let (geom_dn, d_w_dn) = alloc_nvfp4_weights(&ctx, k, n)?;
        let d_res = alloc_pattern_bf16(&ctx, k, 0.01)?;
        let ms_add = time_gpu_op(&ctx, &stream, warmup, iters, || {
            linear_add(
                &cache,
                &ctx,
                &stream,
                d_y.as_device_ptr(),
                d_w_dn.as_device_ptr(),
                &geom_dn,
                1,
                d_res.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "nvfp4_add_1x17408x5120",
            ms_add,
            geom_dn.bytes as f64,
            "GB/s",
        ));
    }

    // 2. BF16 GEMV M=1 & TC GEMM M=128 (5120x5120)
    {
        let (n, k) = (5120usize, 5120usize);
        let geom = weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64])
            .map_err(|e| e.to_string())?;
        let d_w = alloc_pattern_bf16(&ctx, n * k, 0.01)?;
        let d_x = alloc_pattern_bf16(&ctx, 128 * k, 0.02)?;
        let d_y = DeviceBuffer::alloc(&ctx, 128 * n * 2).map_err(|e| e.to_string())?;
        let ms_m1 = time_gpu_op(&ctx, &stream, warmup, iters, || {
            linear(
                &cache,
                &ctx,
                &stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                1,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "bf16_gemv_1x5120x5120",
            ms_m1,
            geom.bytes as f64,
            "GB/s",
        ));

        let ms_m128 = time_gpu_op(&ctx, &stream, warmup, iters / 2, || {
            linear(
                &cache,
                &ctx,
                &stream,
                d_x.as_device_ptr(),
                d_w.as_device_ptr(),
                &geom,
                128,
                d_y.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "bf16_tc_128x5120x5120",
            ms_m128,
            (2.0 * 128.0 * (n as f64) * (k as f64)) / 1e3,
            "TFLOP/s",
        ));
    }

    // 3. GDN dk128 recurrence (heads=48, dk=128, dv=128) T=1 & T=128
    {
        let (heads, dk, dv) = (48usize, 128usize, 128usize);
        let d_q = alloc_pattern_f32(&ctx, 128 * heads * dk, 0.005)?;
        let d_k = alloc_pattern_f32(&ctx, 128 * heads * dk, 0.005)?;
        let d_v = alloc_pattern_f32(&ctx, 128 * heads * dv, 0.01)?;
        let d_g = alloc_pattern_f32(&ctx, 128 * heads, -0.01)?;
        let d_beta = alloc_pattern_f32(&ctx, 128 * heads, 0.02)?;
        let mut d_state =
            DeviceBuffer::alloc(&ctx, heads * dk * dv * 4).map_err(|e| e.to_string())?;
        d_state.memset_zero().map_err(|e| e.to_string())?;
        let d_out = DeviceBuffer::alloc(&ctx, 128 * heads * dv * 4).map_err(|e| e.to_string())?;
        let state_bytes = (heads * dk * dv * 4 * 2) as f64;

        let ms_t1 = time_gpu_op(&ctx, &stream, warmup, iters, || {
            gated_delta_rule_f32(
                &cache,
                &ctx,
                &stream,
                d_q.as_device_ptr(),
                d_k.as_device_ptr(),
                d_v.as_device_ptr(),
                d_g.as_device_ptr(),
                d_beta.as_device_ptr(),
                d_state.as_device_ptr(),
                d_out.as_device_ptr(),
                heads,
                1,
                dk,
                dv,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric("gdn_dk128_t1", ms_t1, state_bytes, "GB/s"));

        let ms_t128 = time_gpu_op(&ctx, &stream, warmup, iters / 4, || {
            gated_delta_rule_f32(
                &cache,
                &ctx,
                &stream,
                d_q.as_device_ptr(),
                d_k.as_device_ptr(),
                d_v.as_device_ptr(),
                d_g.as_device_ptr(),
                d_beta.as_device_ptr(),
                d_state.as_device_ptr(),
                d_out.as_device_ptr(),
                heads,
                128,
                dk,
                dv,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "gdn_dk128_t128",
            ms_t128,
            state_bytes,
            "GB/s",
        ));
    }

    // 4. Quantized FP8 paged KV Split-K attention (past=512, nh=24, nkv=4, hd=256, splits=8)
    {
        let (past, nh, nkv, hd, splits) = (512usize, 24usize, 4usize, 256usize, 8usize);
        let st = KvCacheStorage::Fp8E4M3Row256;
        let layout = paged_kv_storage_layout(st, hd as i32).map_err(|e| e.to_string())?;
        let pages = (past + 1).div_ceil(PAGED_KV_PAGE_SIZE as usize);
        let slots = pages * nkv * (PAGED_KV_PAGE_SIZE as usize);
        let mut kd = DeviceBuffer::alloc(&ctx, slots * (layout.key.data_leading_extent as usize))
            .map_err(|e| e.to_string())?;
        let mut vd = DeviceBuffer::alloc(&ctx, slots * (layout.value.data_leading_extent as usize))
            .map_err(|e| e.to_string())?;
        let mut ks =
            DeviceBuffer::alloc(&ctx, slots * (layout.key.scale_leading_extent as usize) * 2)
                .map_err(|e| e.to_string())?;
        let mut vs = DeviceBuffer::alloc(
            &ctx,
            slots * (layout.value.scale_leading_extent as usize) * 2,
        )
        .map_err(|e| e.to_string())?;
        kd.memset_zero().map_err(|e| e.to_string())?;
        vd.memset_zero().map_err(|e| e.to_string())?;
        ks.memset_zero().map_err(|e| e.to_string())?;
        vs.memset_zero().map_err(|e| e.to_string())?;
        let pt_bytes: Vec<u8> = (0..pages as i32).flat_map(|p| p.to_le_bytes()).collect();
        let mut d_pt = DeviceBuffer::alloc(&ctx, pt_bytes.len()).map_err(|e| e.to_string())?;
        d_pt.copy_from_host(&pt_bytes).map_err(|e| e.to_string())?;
        let d_q = alloc_pattern_bf16(&ctx, nh * hd, 0.02)?;
        let d_k1 = alloc_pattern_bf16(&ctx, nkv * hd, 0.02)?;
        let d_v1 = alloc_pattern_bf16(&ctx, nkv * hd, 0.02)?;
        let d_part =
            DeviceBuffer::alloc(&ctx, nh * splits * (hd + 2) * 4).map_err(|e| e.to_string())?;
        let d_out = DeviceBuffer::alloc(&ctx, nh * hd * 2).map_err(|e| e.to_string())?;
        let planes = PagedKvPlanes {
            k_data: kd.as_device_ptr(),
            v_data: vd.as_device_ptr(),
            k_scale: ks.as_device_ptr(),
            v_scale: vs.as_device_ptr(),
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let ms_kv = time_gpu_op(&ctx, &stream, warmup, iters, || {
            kv_cache_append_quant(
                &cache,
                &ctx,
                &stream,
                st,
                d_k1.as_device_ptr(),
                d_v1.as_device_ptr(),
                planes,
                d_pt.as_device_ptr(),
                past,
                1,
                nkv,
                hd,
            )
            .map_err(|e| e.to_string())?;
            paged_softmax_attention_quant_splitk(
                &cache,
                &ctx,
                &stream,
                st,
                d_q.as_device_ptr(),
                planes,
                d_pt.as_device_ptr(),
                d_part.as_device_ptr(),
                d_out.as_device_ptr(),
                1,
                past,
                nh,
                nkv,
                hd,
                scale,
                0,
                None,
                splits,
            )
            .map_err(|e| e.to_string())
        })?;
        let kv_bytes = (past * nkv * hd * 2) as f64;
        metrics.push(record_metric("kv_fp8_splitk_512", ms_kv, kv_bytes, "GB/s"));
    }

    // 5. Argmax + categorical sampling at Qwen3.6 vocab size (V=248320)
    {
        let vocab = 248_320usize;
        let d_logits = alloc_pattern_f32(&ctx, vocab, 0.05)?;
        let d_tok = DeviceBuffer::alloc(&ctx, 4).map_err(|e| e.to_string())?;
        let d_lp = DeviceBuffer::alloc(&ctx, 4).map_err(|e| e.to_string())?;
        let ms_arg = time_gpu_op(&ctx, &stream, warmup, iters, || {
            argmax_with_logprob_f32(
                &cache,
                &ctx,
                &stream,
                d_logits.as_device_ptr(),
                d_tok.as_device_ptr(),
                d_lp.as_device_ptr(),
                vocab,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "argmax_v248320",
            ms_arg,
            (vocab * 4) as f64,
            "GB/s",
        ));

        let ms_samp = time_gpu_op(&ctx, &stream, warmup, iters, || {
            sample_logits_with_logprob_f32(
                &cache,
                &ctx,
                &stream,
                d_logits.as_device_ptr(),
                d_tok.as_device_ptr(),
                d_lp.as_device_ptr(),
                vocab,
                1.0,
                40,
                0.95,
                0.0,
                0x1234_5678_9abc_def0,
            )
            .map_err(|e| e.to_string())
        })?;
        metrics.push(record_metric(
            "sample_v248320",
            ms_samp,
            (vocab * 4) as f64,
            "GB/s",
        ));
    }

    // 6. Elementwise BF16 kernels at Qwen3.6 prefill shapes (M=128)
    bench_elementwise_metrics(&cache, &ctx, &stream, warmup, iters, &mut metrics)?;

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "gpu": info.name,
                "sm": format!("{}.{}", info.cc_major, info.cc_minor),
                "iters": iters,
                "warmup": warmup,
                "metrics": metrics,
            }))
            .map_err(|e| e.to_string())?
        );
    } else {
        println!("bench-kernels gpu={} iters={iters}", info.name);
        for m in &metrics {
            println!(
                "  {:<24} {:>8.4} ms  ({:>7.2} {})",
                m["name"].as_str().unwrap_or(""),
                m["per_iter_ms"].as_f64().unwrap_or(0.0),
                m["rate"].as_f64().unwrap_or(0.0),
                m["rate_unit"].as_str().unwrap_or("")
            );
        }
    }
    Ok(())
}
