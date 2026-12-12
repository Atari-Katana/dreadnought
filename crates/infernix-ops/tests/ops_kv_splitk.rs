//! Real GPU verification of Split-K paged attention (`paged_softmax_attention_bf16_splitk`
//! and `paged_softmax_attention_quant_splitk` across all 8 `KvCacheStorage` profiles).

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::kv_format::{KvCacheStorage, paged_kv_storage_layout};
use infernix_ops::KernelCache;
use infernix_ops::attention_kv::{
    kv_cache_append_bf16, paged_softmax_attention_bf16, paged_softmax_attention_bf16_splitk,
};
use infernix_ops::kv_quant::{
    PagedKvPlanes, kv_cache_append_quant, paged_softmax_attention_quant,
    paged_softmax_attention_quant_splitk,
};

fn upload_bf16(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let bits: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let raw: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f64s: Vec<f64> = bits
        .iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    (buf, f64s)
}

fn upload_f32(ctx: &CudaContext, vals: &[f32]) -> DeviceBuffer {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    buf
}

fn upload_i32(ctx: &CudaContext, vals: &[i32]) -> DeviceBuffer {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    buf
}

fn download_bf16_f64(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| f64::from(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn check_bf16_splitk_case(
    ctx: &CudaContext,
    stream: &CudaStream,
    cache: &KernelCache,
    head_dim: usize,
    q_tokens: usize,
    past_len: usize,
    sliding_window: usize,
    with_sink: bool,
    num_splits: usize,
) {
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let total_kv = past_len + q_tokens;
    let page_order: Vec<i32> = (0..total_kv.div_ceil(64) as i32).rev().collect();
    let num_phys_pages = page_order.len();

    let kv_elems = total_kv * n_kv_heads * head_dim;
    let k_src: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.037).sin()).collect();
    let v_src: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.053).cos()).collect();
    let (dk_in, _) = upload_bf16(ctx, &k_src);
    let (dv_in, _) = upload_bf16(ctx, &v_src);

    let cache_bytes = num_phys_pages * n_kv_heads * 64 * head_dim * 2;
    let mut dk_cache = DeviceBuffer::alloc(ctx, cache_bytes).unwrap();
    let mut dv_cache = DeviceBuffer::alloc(ctx, cache_bytes).unwrap();
    dk_cache.memset_zero().unwrap();
    dv_cache.memset_zero().unwrap();
    let dpt = upload_i32(ctx, &page_order);

    kv_cache_append_bf16(
        cache,
        ctx,
        stream,
        dk_in.as_device_ptr(),
        dv_in.as_device_ptr(),
        dk_cache.as_device_ptr(),
        dv_cache.as_device_ptr(),
        dpt.as_device_ptr(),
        0,
        total_kv,
        n_kv_heads,
        head_dim,
    )
    .unwrap();

    let q_src: Vec<f32> = (0..q_tokens * n_heads * head_dim)
        .map(|i| ((i as f32) * 0.071).cos())
        .collect();
    let (dq, _) = upload_bf16(ctx, &q_src);
    let dsink = if with_sink {
        Some(upload_f32(ctx, &[0.5, -0.2, 0.9, 0.0, -0.4, 0.3, 0.7, 0.1]))
    } else {
        None
    };
    let sink_ptr = dsink.as_ref().map(DeviceBuffer::as_device_ptr);

    let out_bytes = q_tokens * n_heads * head_dim * 2;
    let dout_ref = DeviceBuffer::alloc(ctx, out_bytes).unwrap();
    let dout_split = DeviceBuffer::alloc(ctx, out_bytes).unwrap();
    let dpartial =
        DeviceBuffer::alloc(ctx, q_tokens * n_heads * num_splits * (head_dim + 2) * 4).unwrap();
    let scale = 1.0 / (head_dim as f32).sqrt();

    paged_softmax_attention_bf16(
        cache,
        ctx,
        stream,
        dq.as_device_ptr(),
        dk_cache.as_device_ptr(),
        dv_cache.as_device_ptr(),
        dpt.as_device_ptr(),
        dout_ref.as_device_ptr(),
        q_tokens,
        past_len,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_ptr,
    )
    .unwrap();

    paged_softmax_attention_bf16_splitk(
        cache,
        ctx,
        stream,
        dq.as_device_ptr(),
        dk_cache.as_device_ptr(),
        dv_cache.as_device_ptr(),
        dpt.as_device_ptr(),
        dpartial.as_device_ptr(),
        dout_split.as_device_ptr(),
        q_tokens,
        past_len,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        sink_ptr,
        num_splits,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let got_ref = download_bf16_f64(&dout_ref, q_tokens * n_heads * head_dim);
    let got_split = download_bf16_f64(&dout_split, q_tokens * n_heads * head_dim);
    let max_err = got_ref
        .iter()
        .zip(got_split.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_err <= 2e-3,
        "bf16 splitk mismatch hd={head_dim} qt={q_tokens} past={past_len} sw={sliding_window} sink={with_sink} splits={num_splits}: max_err={max_err}"
    );
}

#[test]
fn bf16_splitk_matches_single_pass_across_shapes() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    check_bf16_splitk_case(&ctx, &stream, &cache, 256, 2, 195, 0, false, 8);
    check_bf16_splitk_case(&ctx, &stream, &cache, 256, 1, 195, 96, true, 4);
    check_bf16_splitk_case(&ctx, &stream, &cache, 128, 2, 140, 0, true, 8);
    // Test empty trailing splits when num_splits > kv_len
    check_bf16_splitk_case(&ctx, &stream, &cache, 256, 1, 1, 0, true, 8);
}

#[test]
fn quant_splitk_matches_single_pass_all_8_storages() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let storages = [
        KvCacheStorage::BFloat16,
        KvCacheStorage::Int8Group64,
        KvCacheStorage::Fp8E4M3Row256,
        KvCacheStorage::Nvfp4Group16,
        KvCacheStorage::Fp8KeyNvfp4Value,
        KvCacheStorage::Vq2,
        KvCacheStorage::Q4KeyVq2Value,
        KvCacheStorage::Bf16Packed,
    ];

    let q_tokens = 2usize;
    let past_len = 138usize;
    let total_kv = past_len + q_tokens;
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 256usize;
    let num_splits = 8usize;
    let page_table_vals = [2i32, 0i32, 1i32];
    let pages = 3usize;
    let slots = pages * n_kv_heads * 64usize;

    let k_src: Vec<f32> = (0..total_kv * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.041).sin() * 1.3)
        .collect();
    let v_src: Vec<f32> = (0..total_kv * n_kv_heads * head_dim)
        .map(|i| ((i as f32) * 0.067).cos() * 1.1)
        .collect();
    let q_src: Vec<f32> = (0..q_tokens * n_heads * head_dim)
        .map(|i| ((i as f32) * 0.029).sin() * 0.9)
        .collect();

    let (dk, _) = upload_bf16(&ctx, &k_src);
    let (dv, _) = upload_bf16(&ctx, &v_src);
    let (dq, _) = upload_bf16(&ctx, &q_src);
    let dsink = upload_f32(&ctx, &[0.3, -0.1, 0.5, 0.0, 0.2, -0.4, 0.6, 0.1]);
    let dpt = upload_i32(&ctx, &page_table_vals);
    let dpartial =
        DeviceBuffer::alloc(&ctx, q_tokens * n_heads * num_splits * (head_dim + 2) * 4).unwrap();
    let out_bytes = q_tokens * n_heads * head_dim * 2;
    let dout_ref = DeviceBuffer::alloc(&ctx, out_bytes).unwrap();
    let dout_split = DeviceBuffer::alloc(&ctx, out_bytes).unwrap();
    let scale = 1.0 / (head_dim as f32).sqrt();

    for &storage in &storages {
        let layout = paged_kv_storage_layout(storage, head_dim as i32).unwrap();
        let kd = DeviceBuffer::alloc(
            &ctx,
            slots * (layout.key.data_leading_extent as usize) * dtype_size(layout.key.data_dtype),
        )
        .unwrap();
        let vd = DeviceBuffer::alloc(
            &ctx,
            slots
                * (layout.value.data_leading_extent as usize)
                * dtype_size(layout.value.data_dtype),
        )
        .unwrap();
        let ks = if layout.key.has_scale() {
            Some(
                DeviceBuffer::alloc(
                    &ctx,
                    slots
                        * (layout.key.scale_leading_extent as usize)
                        * dtype_size(layout.key.scale_dtype),
                )
                .unwrap(),
            )
        } else {
            None
        };
        let vs = if layout.value.has_scale() {
            Some(
                DeviceBuffer::alloc(
                    &ctx,
                    slots
                        * (layout.value.scale_leading_extent as usize)
                        * dtype_size(layout.value.scale_dtype),
                )
                .unwrap(),
            )
        } else {
            None
        };
        let planes = PagedKvPlanes {
            k_data: kd.as_device_ptr(),
            v_data: vd.as_device_ptr(),
            k_scale: ks.as_ref().map_or(0, DeviceBuffer::as_device_ptr),
            v_scale: vs.as_ref().map_or(0, DeviceBuffer::as_device_ptr),
        };
        kv_cache_append_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dk.as_device_ptr(),
            dv.as_device_ptr(),
            planes,
            dpt.as_device_ptr(),
            0,
            total_kv,
            n_kv_heads,
            head_dim,
        )
        .unwrap();

        paged_softmax_attention_quant(
            &cache,
            &ctx,
            &stream,
            storage,
            dq.as_device_ptr(),
            planes,
            dpt.as_device_ptr(),
            dout_ref.as_device_ptr(),
            q_tokens,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            100,
            Some(dsink.as_device_ptr()),
        )
        .unwrap();

        paged_softmax_attention_quant_splitk(
            &cache,
            &ctx,
            &stream,
            storage,
            dq.as_device_ptr(),
            planes,
            dpt.as_device_ptr(),
            dpartial.as_device_ptr(),
            dout_split.as_device_ptr(),
            q_tokens,
            past_len,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
            100,
            Some(dsink.as_device_ptr()),
            num_splits,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let got_ref = download_bf16_f64(&dout_ref, q_tokens * n_heads * head_dim);
        let got_split = download_bf16_f64(&dout_split, q_tokens * n_heads * head_dim);
        let max_err = got_ref
            .iter()
            .zip(got_split.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err <= 2e-3,
            "quant splitk mismatch for {storage:?}: max_err={max_err}"
        );
    }
}
