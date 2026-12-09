//! Real RTX 5060 Ti numerical validation for causal conv1d+SiLU (stateful prefill+decode),
//! GDN gating + Gated DeltaNet recurrence, P=64 paged KV cache append + online-softmax GQA
//! attention (with sliding window and attention sinks), sparse MoE router/combine, and GPU sampler.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::attention_kv::{kv_cache_append_bf16, paged_softmax_attention_bf16};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear_attention::{
    causal_conv1d_silu_bf16, gated_delta_rule_f32, gdn_gating_f32,
};
use infernix_ops::moe_sampling::{
    apply_token_mask_f32, argmax_f32, moe_router_topk_f32, moe_weighted_combine_bf16,
    sample_logits_f32,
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
    (buf, f64s)
}

fn upload_f32(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64s: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    (buf, f64s)
}

fn upload_i32(ctx: &CudaContext, vals: &[i32]) -> DeviceBuffer {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    buf
}

fn download_bf16(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| f64::from(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()))
        .collect()
}

fn download_f32(buf: &DeviceBuffer, n: usize) -> Vec<f64> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

fn download_i32(buf: &DeviceBuffer, n: usize) -> Vec<i32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn gpu_causal_conv1d_stateful_split_and_gdn_recurrence() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    // 1. Causal conv1d + SiLU: 5-token prefill + 1-token state-carried decode == 6-token prefill
    let ch = 16usize;
    let t_full = 6usize;
    let x_src: Vec<f32> = (0..t_full * ch)
        .map(|i| ((i as f32) * 0.21).sin())
        .collect();
    let w_src: Vec<f32> = (0..4 * ch).map(|i| 0.25 + ((i % 7) as f32) * 0.1).collect();
    let (dx_full, _) = upload_bf16(&ctx, &x_src);
    let (dw_conv, _) = upload_bf16(&ctx, &w_src);
    let mut dstate_zero = DeviceBuffer::alloc(&ctx, 3 * ch * 2).unwrap();
    dstate_zero.memset_zero().unwrap();
    let dstate_end = DeviceBuffer::alloc(&ctx, 3 * ch * 2).unwrap();
    let dout_full = DeviceBuffer::alloc(&ctx, t_full * ch * 2).unwrap();

    causal_conv1d_silu_bf16(
        &cache,
        &ctx,
        &stream,
        dx_full.as_device_ptr(),
        dw_conv.as_device_ptr(),
        dstate_zero.as_device_ptr(),
        dstate_end.as_device_ptr(),
        dout_full.as_device_ptr(),
        ch,
        t_full,
    )
    .unwrap();

    let (dx_prefill, _) = upload_bf16(&ctx, &x_src[..5 * ch]);
    let (dx_decode, _) = upload_bf16(&ctx, &x_src[5 * ch..]);
    let dstate_mid = DeviceBuffer::alloc(&ctx, 3 * ch * 2).unwrap();
    let dstate_after = DeviceBuffer::alloc(&ctx, 3 * ch * 2).unwrap();
    let dout_pre = DeviceBuffer::alloc(&ctx, 5 * ch * 2).unwrap();
    let dout_dec = DeviceBuffer::alloc(&ctx, ch * 2).unwrap();

    causal_conv1d_silu_bf16(
        &cache,
        &ctx,
        &stream,
        dx_prefill.as_device_ptr(),
        dw_conv.as_device_ptr(),
        dstate_zero.as_device_ptr(),
        dstate_mid.as_device_ptr(),
        dout_pre.as_device_ptr(),
        ch,
        5,
    )
    .unwrap();
    causal_conv1d_silu_bf16(
        &cache,
        &ctx,
        &stream,
        dx_decode.as_device_ptr(),
        dw_conv.as_device_ptr(),
        dstate_mid.as_device_ptr(),
        dstate_after.as_device_ptr(),
        dout_dec.as_device_ptr(),
        ch,
        1,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let full_vals = download_bf16(&dout_full, t_full * ch);
    let dec_val = download_bf16(&dout_dec, ch);
    assert_eq!(dec_val, &full_vals[5 * ch..6 * ch]);
    assert_eq!(
        download_bf16(&dstate_end, 3 * ch),
        download_bf16(&dstate_after, 3 * ch)
    );

    // 2. GDN gating + Gated DeltaNet FP32 recurrence vs CPU f64 oracle
    let heads = 4usize;
    let tokens = 4usize;
    let d_k = 16usize;
    let d_v = 16usize;

    let (da_bf, a64) = upload_bf16(&ctx, &vec![0.3f32; tokens * heads]);
    let (db_bf, b64) = upload_bf16(&ctx, &vec![-0.4f32; tokens * heads]);
    let (dalog, alog64) = upload_f32(&ctx, &[0.1, -0.2, 0.0, 0.3]);
    let (ddtb, dtb64) = upload_f32(&ctx, &[0.5, -0.1, 0.2, 0.0]);
    let dg = DeviceBuffer::alloc(&ctx, tokens * heads * 4).unwrap();
    let dbeta = DeviceBuffer::alloc(&ctx, tokens * heads * 4).unwrap();

    gdn_gating_f32(
        &cache,
        &ctx,
        &stream,
        da_bf.as_device_ptr(),
        db_bf.as_device_ptr(),
        dalog.as_device_ptr(),
        ddtb.as_device_ptr(),
        dg.as_device_ptr(),
        dbeta.as_device_ptr(),
        heads,
        tokens,
        false,
    )
    .unwrap();

    let q_src: Vec<f32> = (0..tokens * heads * d_k)
        .map(|i| ((i as f32) * 0.11).sin() * 0.5)
        .collect();
    let k_src: Vec<f32> = (0..tokens * heads * d_k)
        .map(|i| ((i as f32) * 0.17).cos() * 0.5)
        .collect();
    let v_src: Vec<f32> = (0..tokens * heads * d_v)
        .map(|i| ((i as f32) * 0.23).sin())
        .collect();
    let (dq, q64) = upload_f32(&ctx, &q_src);
    let (dk, k64) = upload_f32(&ctx, &k_src);
    let (dv, v64) = upload_f32(&ctx, &v_src);
    let mut dst = DeviceBuffer::alloc(&ctx, heads * d_k * d_v * 4).unwrap();
    dst.memset_zero().unwrap();
    let dout_gdn = DeviceBuffer::alloc(&ctx, tokens * heads * d_v * 4).unwrap();

    gated_delta_rule_f32(
        &cache,
        &ctx,
        &stream,
        dq.as_device_ptr(),
        dk.as_device_ptr(),
        dv.as_device_ptr(),
        dg.as_device_ptr(),
        dbeta.as_device_ptr(),
        dst.as_device_ptr(),
        dout_gdn.as_device_ptr(),
        heads,
        tokens,
        d_k,
        d_v,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let got_out = download_f32(&dout_gdn, tokens * heads * d_v);
    let mut state_ref = vec![0.0f64; heads * d_k * d_v];
    let mut ora_out = vec![0.0f64; tokens * heads * d_v];
    for t in 0..tokens {
        for h in 0..heads {
            let a = a64[t * heads + h] + dtb64[h];
            let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
            let g = -alog64[h].exp() * sp;
            let beta = 1.0 / (1.0 + (-b64[t * heads + h]).exp());
            let decay = g.exp();
            let th_k = (t * heads + h) * d_k;
            let th_v = (t * heads + h) * d_v;
            let st_base = h * d_k * d_v;
            for j in 0..d_v {
                let mut v_hat = 0.0f64;
                for i in 0..d_k {
                    state_ref[st_base + i * d_v + j] *= decay;
                    v_hat += state_ref[st_base + i * d_v + j] * k64[th_k + i];
                }
                let delta = beta * (v64[th_v + j] - v_hat);
                let mut ov = 0.0f64;
                for i in 0..d_k {
                    state_ref[st_base + i * d_v + j] += k64[th_k + i] * delta;
                    ov += state_ref[st_base + i * d_v + j] * q64[th_k + i];
                }
                ora_out[th_v + j] = ov;
            }
        }
    }
    for (idx, (&g, &o)) in got_out.iter().zip(&ora_out).enumerate() {
        assert!((g - o).abs() <= 1e-4, "gdn[{idx}]: got={g} oracle={o}");
    }
}

#[test]
fn gpu_paged_attention_multi_page_gqa_sink_and_moe_sampling() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    // Paged KV cache spanning 2 non-contiguous physical pages ([3, 1]) -> past_len = 70 (> 64)
    let total_seq = 71usize;
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let num_phys_pages = 4usize;

    let kv_elems = total_seq * n_kv_heads * head_dim;
    let k_src: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.09).sin()).collect();
    let v_src: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.13).cos()).collect();
    let (dk_in, k64) = upload_bf16(&ctx, &k_src);
    let (dv_in, v64) = upload_bf16(&ctx, &v_src);

    let cache_bytes = num_phys_pages * n_kv_heads * 64 * head_dim * 2;
    let mut dk_cache = DeviceBuffer::alloc(&ctx, cache_bytes).unwrap();
    let mut dv_cache = DeviceBuffer::alloc(&ctx, cache_bytes).unwrap();
    dk_cache.memset_zero().unwrap();
    dv_cache.memset_zero().unwrap();
    let dpt = upload_i32(&ctx, &[3, 1]);

    // Append all 71 tokens (70 past + 1 decode) into paged KV pool
    kv_cache_append_bf16(
        &cache,
        &ctx,
        &stream,
        dk_in.as_device_ptr(),
        dv_in.as_device_ptr(),
        dk_cache.as_device_ptr(),
        dv_cache.as_device_ptr(),
        dpt.as_device_ptr(),
        0,
        total_seq,
        n_kv_heads,
        head_dim,
    )
    .unwrap();

    let q_src: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i as f32) * 0.15).cos())
        .collect();
    let (dq, q64) = upload_bf16(&ctx, &q_src);
    let (dsink, sink64) = upload_f32(&ctx, &[0.5, 0.2, 1.0, 0.0, -0.5, 0.3, 0.7, 0.1]);
    let dout_att = DeviceBuffer::alloc(&ctx, n_heads * head_dim * 2).unwrap();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let sliding_window = 32usize;

    paged_softmax_attention_bf16(
        &cache,
        &ctx,
        &stream,
        dq.as_device_ptr(),
        dk_cache.as_device_ptr(),
        dv_cache.as_device_ptr(),
        dpt.as_device_ptr(),
        dout_att.as_device_ptr(),
        1,
        70,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        sliding_window,
        Some(dsink.as_device_ptr()),
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got_att = download_bf16(&dout_att, n_heads * head_dim);

    let kv_begin = 71 - sliding_window;
    for qh in 0..n_heads {
        let kvh = qh / (n_heads / n_kv_heads);
        let mut logits = Vec::new();
        let mut max_l = sink64[qh];
        for kp in kv_begin..total_seq {
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += q64[qh * head_dim + d] * k64[(kp * n_kv_heads + kvh) * head_dim + d];
            }
            let l = dot * f64::from(scale);
            max_l = max_l.max(l);
            logits.push(l);
        }
        let mut denom = (sink64[qh] - max_l).exp();
        let mut acc = vec![0.0f64; head_dim];
        for (idx, kp) in (kv_begin..total_seq).enumerate() {
            let w = (logits[idx] - max_l).exp();
            denom += w;
            for d in 0..head_dim {
                acc[d] += w * v64[(kp * n_kv_heads + kvh) * head_dim + d];
            }
        }
        for d in 0..head_dim {
            let ora = acc[d] / denom;
            let got = got_att[qh * head_dim + d];
            assert!(
                (got - ora).abs() <= 0.02 * ora.abs().max(1.0),
                "paged_att[h={qh},d={d}]: got={got} ora={ora}"
            );
        }
    }

    // MoE Router + Combine + Constraint Bitmask + Argmax + Sample
    let (dgate_l, _) = upload_f32(&ctx, &[0.1, 2.5, 1.0, 4.0]);
    let dids = DeviceBuffer::alloc(&ctx, 2 * 4).unwrap();
    let dwts = DeviceBuffer::alloc(&ctx, 2 * 4).unwrap();
    moe_router_topk_f32(
        &cache,
        &ctx,
        &stream,
        dgate_l.as_device_ptr(),
        None,
        dids.as_device_ptr(),
        dwts.as_device_ptr(),
        1,
        4,
        2,
        false,
        true,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(download_i32(&dids, 2), vec![3, 1]);
    let wts = download_f32(&dwts, 2);
    assert!((wts[0] + wts[1] - 1.0).abs() < 1e-5);

    let (dexp_out, _) = upload_bf16(&ctx, &[2.0; 16]);
    let dcomb = DeviceBuffer::alloc(&ctx, 8 * 2).unwrap();
    moe_weighted_combine_bf16(
        &cache,
        &ctx,
        &stream,
        dexp_out.as_device_ptr(),
        dwts.as_device_ptr(),
        dcomb.as_device_ptr(),
        1,
        2,
        8,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert!((download_bf16(&dcomb, 8)[0] - 2.0).abs() <= 0.02);

    // Constrained bitmask forces only token 5 allowed among 64 tokens
    let mut vocab = vec![0.0f32; 64];
    vocab[10] = 99.0; // masked out
    vocab[5] = 1.5; // allowed
    let (dlogits, _) = upload_f32(&ctx, &vocab);
    let mask_bytes: Vec<u8> = [1u32 << 5, 0u32]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut dmask = DeviceBuffer::alloc(&ctx, mask_bytes.len()).unwrap();
    dmask.copy_from_host(&mask_bytes).unwrap();
    let dtok = DeviceBuffer::alloc(&ctx, 4).unwrap();

    apply_token_mask_f32(
        &cache,
        &ctx,
        &stream,
        dlogits.as_device_ptr(),
        dmask.as_device_ptr(),
        64,
    )
    .unwrap();
    argmax_f32(
        &cache,
        &ctx,
        &stream,
        dlogits.as_device_ptr(),
        dtok.as_device_ptr(),
        64,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(download_i32(&dtok, 1), vec![5]);

    // Seeded sample over top_k=2, top_p=0.95 stays inside unmasked valid token set {5}
    sample_logits_f32(
        &cache,
        &ctx,
        &stream,
        dlogits.as_device_ptr(),
        dtok.as_device_ptr(),
        64,
        0.8,
        2,
        0.95,
        0.05,
        42,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(download_i32(&dtok, 1), vec![5]);
}
