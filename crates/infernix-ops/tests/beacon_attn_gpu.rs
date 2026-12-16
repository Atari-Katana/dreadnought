//! Real RTX 5060 Ti verification of Activation Beacon kernels:
//! 1) `rope_1d_q_only_bf16` (rotates Q only, keys remain RoPE-free),
//! 2) `beacon_stepwise_attention_bf16` (matches FP64 oracle across paged spans, blocks future leakage),
//! 3) Two-pass staged KV compaction across overlapping slots and non-identity page tables.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::attention_kv::kv_cache_append_bf16;
use infernix_ops::beacon_attn::{
    beacon_stepwise_attention_bf16, kv_cache_stage_read_bytes, kv_cache_stage_write_bytes,
    rope_1d_q_only_bf16,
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

fn upload_i32(ctx: &CudaContext, vals: &[i32]) -> DeviceBuffer {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    ctx.synchronize().unwrap();
    buf
}

fn download_bf16(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f64::from(bf16::from_bits(u16::from_le_bytes(*c)).to_f32()))
        .collect()
}

fn assert_close_bf16(got: &[f64], oracle: &[f64], label: &str) {
    assert_eq!(got.len(), oracle.len(), "{label}: length mismatch");
    for (i, (&g, &o)) in got.iter().zip(oracle.iter()).enumerate() {
        let tol = 0.025 * o.abs().max(1.0);
        assert!(
            (g - o).abs() <= tol,
            "{label}[{i}]: got={g}, oracle={o}, diff={}, tol={tol}",
            (g - o).abs()
        );
    }
}

#[test]
fn gpu_rope_1d_q_only_matches_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let (tokens, q_heads, head_dim, rotary_dim) = (3usize, 4usize, 64usize, 32usize);
    let theta = 10000.0_f32;
    let positions = [5i32, 19, 102];
    let q_host: Vec<f32> = (0..tokens * q_heads * head_dim)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
        .collect();

    let (q_dev, mut q_oracle) = upload_bf16(&ctx, &q_host);
    let pos_dev = upload_i32(&ctx, &positions);
    rope_1d_q_only_bf16(
        &cache,
        &ctx,
        &stream,
        pos_dev.as_device_ptr(),
        q_dev.as_device_ptr(),
        tokens,
        q_heads,
        head_dim,
        rotary_dim,
        theta,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got = download_bf16(&q_dev, tokens * q_heads * head_dim);

    let half = rotary_dim / 2;
    for (t, &pos) in positions.iter().enumerate() {
        for p in 0..half {
            let inv = (theta as f64).powf(-(2.0 * p as f64) / (rotary_dim as f64));
            let angle = (pos as f64) * inv;
            let (s, c) = (angle.sin(), angle.cos());
            for h in 0..q_heads {
                let base = (t * q_heads + h) * head_dim + p;
                let x0 = q_oracle[base];
                let x1 = q_oracle[base + half];
                q_oracle[base] = x0 * c - x1 * s;
                q_oracle[base + half] = x1 * c + x0 * s;
            }
        }
    }
    assert_close_bf16(&got, &q_oracle, "rope_1d_q_only");
}

#[test]
fn gpu_beacon_stepwise_attention_matches_oracle_and_masks_future_raw() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let prev_beacons = 60usize;
    let raw_len = 10usize;
    let ratio = 4usize;
    let beacon_count = raw_len.div_ceil(ratio);
    let total_kv = prev_beacons + raw_len + beacon_count;
    let (n_heads, n_kv_heads, head_dim) = (4usize, 2usize, 128usize);
    let scale = 1.0 / (head_dim as f32).sqrt();

    let pages = total_kv.div_ceil(64);
    let page_order: Vec<i32> = (0..pages as i32).rev().collect();
    let pt_dev = upload_i32(&ctx, &page_order);

    let slot_elems = pages * n_kv_heads * 64 * head_dim;
    let mut k_cache = DeviceBuffer::alloc(&ctx, slot_elems * 2).unwrap();
    let mut v_cache = DeviceBuffer::alloc(&ctx, slot_elems * 2).unwrap();
    k_cache.memset_zero().unwrap();
    v_cache.memset_zero().unwrap();

    let kv_elems = total_kv * n_kv_heads * head_dim;
    let k_host: Vec<f32> = (0..kv_elems)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
        .collect();
    let v_host: Vec<f32> = (0..kv_elems)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.06)
        .collect();
    let (k_in, k_f64) = upload_bf16(&ctx, &k_host);
    let (v_in, v_f64) = upload_bf16(&ctx, &v_host);

    kv_cache_append_bf16(
        &cache,
        &ctx,
        &stream,
        k_in.as_device_ptr(),
        v_in.as_device_ptr(),
        k_cache.as_device_ptr(),
        v_cache.as_device_ptr(),
        pt_dev.as_device_ptr(),
        0,
        total_kv,
        n_kv_heads,
        head_dim,
    )
    .unwrap();

    let q_host: Vec<f32> = (0..beacon_count * n_heads * head_dim)
        .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.08)
        .collect();
    let (q_dev, q_f64) = upload_bf16(&ctx, &q_host);
    let out_dev = DeviceBuffer::alloc(&ctx, beacon_count * n_heads * head_dim * 2).unwrap();

    beacon_stepwise_attention_bf16(
        &cache,
        &ctx,
        &stream,
        q_dev.as_device_ptr(),
        k_cache.as_device_ptr(),
        v_cache.as_device_ptr(),
        pt_dev.as_device_ptr(),
        out_dev.as_device_ptr(),
        prev_beacons,
        raw_len,
        beacon_count,
        ratio,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got = download_bf16(&out_dev, beacon_count * n_heads * head_dim);

    let mut oracle = vec![0.0f64; beacon_count * n_heads * head_dim];
    for qt in 0..beacon_count {
        let raw_end = if qt + 1 == beacon_count {
            raw_len
        } else {
            ((qt + 1) * ratio).min(raw_len)
        };
        let mut allowed: Vec<usize> = (0..prev_beacons + raw_end).collect();
        allowed.extend(prev_beacons + raw_len..=prev_beacons + raw_len + qt);
        for qh in 0..n_heads {
            let kvh = qh / (n_heads / n_kv_heads);
            let qb = (qt * n_heads + qh) * head_dim;
            let mut scores = Vec::with_capacity(allowed.len());
            let mut max_s = f64::NEG_INFINITY;
            for &pos in &allowed {
                let kb = (pos * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += q_f64[qb + d] * k_f64[kb + d];
                }
                dot *= f64::from(scale);
                max_s = max_s.max(dot);
                scores.push(dot);
            }
            let sum_e: f64 = scores.iter().map(|s| (s - max_s).exp()).sum();
            for (idx, &pos) in allowed.iter().enumerate() {
                let w = (scores[idx] - max_s).exp() / sum_e;
                let vb = (pos * n_kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    oracle[qb + d] += w * v_f64[vb + d];
                }
            }
        }
    }
    assert_close_bf16(&got, &oracle, "stepwise_attention");

    // Mutate raw tokens beyond `ratio` (`prev_beacons + ratio .. prev_beacons + raw_len`):
    // beacon qt=0 MUST produce identical output (zero future-raw leakage).
    let mut k_mut = k_host;
    for pos in prev_beacons + ratio..prev_beacons + raw_len {
        for h in 0..n_kv_heads {
            for d in 0..head_dim {
                k_mut[(pos * n_kv_heads + h) * head_dim + d] = 4.5;
            }
        }
    }
    let (k_in2, _) = upload_bf16(&ctx, &k_mut);
    kv_cache_append_bf16(
        &cache,
        &ctx,
        &stream,
        k_in2.as_device_ptr(),
        v_in.as_device_ptr(),
        k_cache.as_device_ptr(),
        v_cache.as_device_ptr(),
        pt_dev.as_device_ptr(),
        0,
        total_kv,
        n_kv_heads,
        head_dim,
    )
    .unwrap();
    let out_dev2 = DeviceBuffer::alloc(&ctx, beacon_count * n_heads * head_dim * 2).unwrap();
    beacon_stepwise_attention_bf16(
        &cache,
        &ctx,
        &stream,
        q_dev.as_device_ptr(),
        k_cache.as_device_ptr(),
        v_cache.as_device_ptr(),
        pt_dev.as_device_ptr(),
        out_dev2.as_device_ptr(),
        prev_beacons,
        raw_len,
        beacon_count,
        ratio,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got2 = download_bf16(&out_dev2, beacon_count * n_heads * head_dim);
    assert_eq!(got[..n_heads * head_dim], got2[..n_heads * head_dim]);
}

#[test]
fn gpu_staged_kv_compaction_preserves_overlapping_slots_across_pages() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let (pages, n_kv_heads, slot_bytes) = (3usize, 2usize, 65usize);
    let page_table = [2i32, 0, 1];
    let pt_dev = upload_i32(&ctx, &page_table);

    let plane_bytes = pages * n_kv_heads * 64 * slot_bytes;
    let mut host_plane = vec![0u8; plane_bytes];
    for pos in 0..140usize {
        let phys = page_table[pos >> 6] as usize;
        for h in 0..n_kv_heads {
            let base = ((phys * n_kv_heads + h) * 64 + (pos & 63)) * slot_bytes;
            for b in 0..slot_bytes {
                host_plane[base + b] = ((pos * 13 + h * 7 + b) & 0xFF) as u8;
            }
        }
    }
    let mut plane_dev = DeviceBuffer::alloc(&ctx, plane_bytes).unwrap();
    plane_dev.copy_from_host(&host_plane).unwrap();

    // Overlapping sink shift: move [src=20..20+68=88) -> [dst=4..4+68=72).
    let (src_start, dst_start, count) = (20usize, 4usize, 68usize);
    let stage = DeviceBuffer::alloc(&ctx, count * n_kv_heads * slot_bytes).unwrap();
    kv_cache_stage_read_bytes(
        &cache,
        &ctx,
        &stream,
        plane_dev.as_device_ptr(),
        pt_dev.as_device_ptr(),
        stage.as_device_ptr(),
        src_start,
        count,
        n_kv_heads,
        slot_bytes,
    )
    .unwrap();
    kv_cache_stage_write_bytes(
        &cache,
        &ctx,
        &stream,
        stage.as_device_ptr(),
        pt_dev.as_device_ptr(),
        plane_dev.as_device_ptr(),
        dst_start,
        count,
        n_kv_heads,
        slot_bytes,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let mut out_plane = vec![0u8; plane_bytes];
    plane_dev.copy_to_host(&mut out_plane).unwrap();

    for h in 0..n_kv_heads {
        // Sink positions [0..4) untouched, moved window [4..72) == old [20..88).
        for pos in 0..4usize {
            let phys = page_table[pos >> 6] as usize;
            let base = ((phys * n_kv_heads + h) * 64 + (pos & 63)) * slot_bytes;
            assert_eq!(
                out_plane[base..base + slot_bytes],
                host_plane[base..base + slot_bytes]
            );
        }
        for s in 0..count {
            let dst_p = dst_start + s;
            let src_p = src_start + s;
            let d_phys = page_table[dst_p >> 6] as usize;
            let s_phys = page_table[src_p >> 6] as usize;
            let d_base = ((d_phys * n_kv_heads + h) * 64 + (dst_p & 63)) * slot_bytes;
            let s_base = ((s_phys * n_kv_heads + h) * 64 + (src_p & 63)) * slot_bytes;
            assert_eq!(
                out_plane[d_base..d_base + slot_bytes],
                host_plane[s_base..s_base + slot_bytes]
            );
        }
    }
}
