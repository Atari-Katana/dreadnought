//! GPU vs CPU FP64 oracle tests for `infernix_ops::adapters_and_mix` on `sm_120a`.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::adapters::{
    direction_cut_bf16, lora_add_bf16, repeat_heads_scale_bf16, scatter_2d_bf16, slice_2d_bf16,
    tanh_softcap_bf16, tanh_softcap_f32,
};
use infernix_ops::attention_kv::bidirectional_softmax_attention_bf16;
use infernix_ops::stream_mix::{
    block_residual_mix_bf16, broadcast_streams_bf16, gated_blend_bf16, hc_gates_bf16,
    hc_mix_collapse_bf16, init_streams_bf16, sigmoid_scalar_scale_add_bf16,
    weighted_sum_streams_bf16,
};

fn upload_bf16(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let bf: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let raw: Vec<u8> = bf.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f64s: Vec<f64> = bf
        .iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect();
    let mut buf = DeviceBuffer::alloc(ctx, raw.len()).unwrap();
    buf.copy_from_host(&raw).unwrap();
    (buf, f64s)
}

fn upload_f32(ctx: &CudaContext, vals: &[f32]) -> DeviceBuffer {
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

#[test]
fn gpu_adapters_softcap_slice_blend_and_hc_match_f64_oracle() {
    let ctx = CudaContext::new(0).expect("open CUDA context 0");
    let stream = CudaStream::new(&ctx).expect("create CUDA stream");
    let cache = KernelCache::new();

    // 1. direction_cut_bf16
    let (tokens, hidden) = (3usize, 16usize);
    let x_raw: Vec<f32> = (0..tokens * hidden)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let (x_dev, x_f64) = upload_bf16(&ctx, &x_raw);
    let norm = (hidden as f32).sqrt();
    let u_host: Vec<f32> = (0..hidden)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) / norm)
        .collect();
    let u_dev = upload_f32(&ctx, &u_host);
    let alpha = 0.8f32;
    direction_cut_bf16(
        &cache,
        &ctx,
        &stream,
        x_dev.as_device_ptr(),
        u_dev.as_device_ptr(),
        tokens,
        hidden,
        alpha,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let cut_gpu = download_bf16(&x_dev, tokens * hidden);
    for t in 0..tokens {
        let mut dot = 0.0f64;
        for h in 0..hidden {
            dot += x_f64[t * hidden + h] * f64::from(u_host[h]);
        }
        for h in 0..hidden {
            let exp = x_f64[t * hidden + h] - f64::from(alpha) * dot * f64::from(u_host[h]);
            assert!((cut_gpu[t * hidden + h] - exp).abs() < 0.02);
        }
    }

    // 2. lora_add_bf16
    let rank = 4usize;
    let out_dim = 8usize;
    let (du, u_f64) = upload_bf16(
        &ctx,
        &(0..tokens * rank)
            .map(|i| (i as f32) * 0.1 - 0.5)
            .collect::<Vec<_>>(),
    );
    let (db, b_f64) = upload_bf16(
        &ctx,
        &(0..out_dim * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
            .collect::<Vec<_>>(),
    );
    let (dout, _) = upload_bf16(&ctx, &vec![1.5f32; tokens * out_dim]);
    lora_add_bf16(
        &cache,
        &ctx,
        &stream,
        du.as_device_ptr(),
        db.as_device_ptr(),
        dout.as_device_ptr(),
        tokens,
        out_dim,
        rank,
        2.0,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let lora_gpu = download_bf16(&dout, tokens * out_dim);
    for t in 0..tokens {
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for r in 0..rank {
                acc += u_f64[t * rank + r] * b_f64[o * rank + r];
            }
            let exp = 1.5 + 2.0 * acc;
            assert!((lora_gpu[t * out_dim + o] - exp).abs() < 0.03);
        }
    }

    // 3. tanh_softcap_bf16 + tanh_softcap_f32 + slice_2d/scatter_2d
    let vals_f32 = vec![-25.0f32, -2.0, 0.0, 3.5, 40.0, 12.0];
    let df32 = upload_f32(&ctx, &vals_f32);
    let (dbf16, dbf16_f64) = upload_bf16(&ctx, &vals_f32);
    tanh_softcap_f32(
        &cache,
        &ctx,
        &stream,
        df32.as_device_ptr(),
        df32.as_device_ptr(),
        vals_f32.len(),
        15.0,
    )
    .unwrap();
    tanh_softcap_bf16(
        &cache,
        &ctx,
        &stream,
        dbf16.as_device_ptr(),
        dbf16.as_device_ptr(),
        vals_f32.len(),
        15.0,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let out_f32 = download_f32(&df32, vals_f32.len());
    let out_bf16 = download_bf16(&dbf16, vals_f32.len());
    for (i, &v) in vals_f32.iter().enumerate() {
        let exp = 15.0 * (f64::from(v) / 15.0).tanh();
        assert!((out_f32[i] - exp).abs() < 1e-5);
        let exp_b = 15.0 * (dbf16_f64[i] / 15.0).tanh();
        assert!((out_bf16[i] - exp_b).abs() < 0.15);
    }

    let dwide = DeviceBuffer::alloc(&ctx, 2 * 6 * 2).unwrap();
    let (dsub, sub_f64) = upload_bf16(&ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let dout_sub = DeviceBuffer::alloc(&ctx, 2 * 3 * 2).unwrap();
    scatter_2d_bf16(
        &cache,
        &ctx,
        &stream,
        dsub.as_device_ptr(),
        dwide.as_device_ptr(),
        2,
        3,
        6,
        2,
    )
    .unwrap();
    slice_2d_bf16(
        &cache,
        &ctx,
        &stream,
        dwide.as_device_ptr(),
        dout_sub.as_device_ptr(),
        2,
        6,
        3,
        2,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(download_bf16(&dout_sub, 6), sub_f64);

    // 4. gated_blend_bf16
    let (bx, _) = upload_bf16(&ctx, &[2.0f32; 8]);
    let (bm, _) = upload_bf16(&ctx, &[4.0f32; 8]);
    let (bf, _) = upload_bf16(&ctx, &[0.0f32; 8]);
    let (bg, _) = upload_bf16(&ctx, &[1.0f32; 8]);
    let bo = DeviceBuffer::alloc(&ctx, 16).unwrap();
    gated_blend_bf16(
        &cache,
        &ctx,
        &stream,
        bx.as_device_ptr(),
        bm.as_device_ptr(),
        bf.as_device_ptr(),
        bg.as_device_ptr(),
        bo.as_device_ptr(),
        8,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let exp_blend = 2.0f64 + 1.0f64.tanh() * 4.0f64;
    for v in download_bf16(&bo, 8) {
        assert!((v - exp_blend).abs() < 0.05);
    }

    // 5. Stream ops + HC gates + HC collapse + sigmoid_scalar_scale_add
    let dstr = DeviceBuffer::alloc(&ctx, 2 * 2 * 4 * 2).unwrap();
    let (dsrc, _) = upload_bf16(&ctx, &[1.0; 8]);
    let dw = upload_f32(&ctx, &[0.25f32, 0.75, 0.5, 0.5]);
    let dsum = DeviceBuffer::alloc(&ctx, 2 * 4 * 2).unwrap();
    init_streams_bf16(
        &cache,
        &ctx,
        &stream,
        dsrc.as_device_ptr(),
        dstr.as_device_ptr(),
        2,
        2,
        4,
    )
    .unwrap();
    broadcast_streams_bf16(
        &cache,
        &ctx,
        &stream,
        dsrc.as_device_ptr(),
        dw.as_device_ptr(),
        dstr.as_device_ptr(),
        2,
        2,
        4,
    )
    .unwrap();
    weighted_sum_streams_bf16(
        &cache,
        &ctx,
        &stream,
        dstr.as_device_ptr(),
        dw.as_device_ptr(),
        dsum.as_device_ptr(),
        2,
        2,
        4,
    )
    .unwrap();
    stream.synchronize().unwrap();
    // Row 0: stream0 = 1.25, stream1 = 1.75 -> w=[0.25, 0.75] => 0.25*1.25 + 0.75*1.75 = 1.625
    let wsum_got = download_bf16(&dsum, 8);
    assert!((wsum_got[0] - 1.625).abs() < 0.02);
    assert!((wsum_got[4] - 1.5).abs() < 0.02);

    let (z_hc, _) = upload_bf16(&ctx, &[0.0; 8]);
    let mix_hc = DeviceBuffer::alloc(&ctx, 2 * 2 * 2).unwrap();
    let inj_hc = DeviceBuffer::alloc(&ctx, 2 * 2 * 4).unwrap();
    hc_gates_bf16(
        &cache,
        &ctx,
        &stream,
        z_hc.as_device_ptr(),
        mix_hc.as_device_ptr(),
        Some(inj_hc.as_device_ptr()),
        2,
        2,
        2,
    )
    .unwrap();
    hc_mix_collapse_bf16(
        &cache,
        &ctx,
        &stream,
        z_hc.as_device_ptr(),
        dstr.as_device_ptr(),
        dsum.as_device_ptr(),
        2,
        2,
        4,
    )
    .unwrap();
    // sigmoid(0)=0.5 * (1.25 + 1.75) / 2 = 0.75
    stream.synchronize().unwrap();
    assert!((download_bf16(&dsum, 8)[0] - 0.75).abs() < 0.02);

    let (dscore, _) = upload_bf16(&ctx, &[0.0, 0.0]);
    sigmoid_scalar_scale_add_bf16(
        &cache,
        &ctx,
        &stream,
        dsrc.as_device_ptr(),
        dscore.as_device_ptr(),
        dsum.as_device_ptr(),
        2,
        4,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert!((download_bf16(&dsum, 8)[0] - 1.25).abs() < 0.02);

    // 6. repeat_heads_scale_bf16 (grouped GDN key expansion + 1/sqrt(d_k) scaling)
    let (d_kh, _) = upload_bf16(&ctx, &[2.0, -4.0, 6.0, 8.0]); // 1 token, 2 heads, dim 2
    let d_vh = DeviceBuffer::alloc(&ctx, 16).unwrap();
    repeat_heads_scale_bf16(
        &cache,
        &ctx,
        &stream,
        d_kh.as_device_ptr(),
        d_vh.as_device_ptr(),
        1,
        2,
        4,
        2,
        0.5,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        download_bf16(&d_vh, 8),
        vec![1.0, -2.0, 1.0, -2.0, 3.0, 4.0, 3.0, 4.0]
    );

    // 7. block_residual_mix_bf16 (Inkling 2 Block Attention Residual depth softmax)
    let (b_dev, b_f64) = upload_bf16(&ctx, &[1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0]); // [n_blocks=2, tokens=1, hidden=4]
    let q_mix_host = [0.5f32, 0.0, 0.0, -0.5];
    let q_mix_dev = upload_f32(&ctx, &q_mix_host);
    let mix_out = DeviceBuffer::alloc(&ctx, 8).unwrap();
    block_residual_mix_bf16(
        &cache,
        &ctx,
        &stream,
        b_dev.as_device_ptr(),
        q_mix_dev.as_device_ptr(),
        mix_out.as_device_ptr(),
        1,
        2,
        4,
        1e-6,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mix_got = download_bf16(&mix_out, 4);
    let mut scores = [0.0f64; 2];
    for blk in 0..2 {
        let sl = &b_f64[blk * 4..(blk + 1) * 4];
        let inv_rms = 1.0 / (sl.iter().map(|v| v * v).sum::<f64>() / 4.0 + 1e-6).sqrt();
        scores[blk] = sl
            .iter()
            .zip(q_mix_host)
            .map(|(&x, q)| x * f64::from(q))
            .sum::<f64>()
            * inv_rms;
    }
    let m = scores[0].max(scores[1]);
    let (e0, e1) = ((scores[0] - m).exp(), (scores[1] - m).exp());
    let (w0, w1) = (e0 / (e0 + e1), e1 / (e0 + e1));
    for d in 0..4 {
        let exp = w0 * b_f64[d] + w1 * b_f64[4 + d];
        assert!((mix_got[d] - exp).abs() < 0.02);
    }

    // 8. bidirectional_softmax_attention_bf16 (ViT unmasked attention)
    let (nq, nh, hd) = (3usize, 2usize, 4usize);
    let q_h: Vec<f32> = (0..nq * nh * hd)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
        .collect();
    let k_h: Vec<f32> = (0..nq * nh * hd)
        .map(|i| (((i + 2) % 7) as f32 - 3.0) * 0.15)
        .collect();
    let v_h: Vec<f32> = (0..nq * nh * hd)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
        .collect();
    let (dq, q_f) = upload_bf16(&ctx, &q_h);
    let (dk, k_f) = upload_bf16(&ctx, &k_h);
    let (dv, v_f) = upload_bf16(&ctx, &v_h);
    let dvit_o = DeviceBuffer::alloc(&ctx, nq * nh * hd * 2).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    bidirectional_softmax_attention_bf16(
        &cache,
        &ctx,
        &stream,
        dq.as_device_ptr(),
        dk.as_device_ptr(),
        dv.as_device_ptr(),
        dvit_o.as_device_ptr(),
        nq,
        nh,
        hd,
        scale,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let vit_got = download_bf16(&dvit_o, nq * nh * hd);
    for qt in 0..nq {
        for qh in 0..nh {
            let mut scs = Vec::with_capacity(nq);
            for kt in 0..nq {
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += q_f[(qt * nh + qh) * hd + d] * k_f[(kt * nh + qh) * hd + d];
                }
                scs.push(dot * f64::from(scale));
            }
            let mx = scs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scs.iter().map(|&s| (s - mx).exp()).collect();
            let inv = 1.0 / exps.iter().sum::<f64>();
            for d in 0..hd {
                let exp: f64 = exps
                    .iter()
                    .enumerate()
                    .map(|(kt, &e)| e * inv * v_f[(kt * nh + qh) * hd + d])
                    .sum();
                assert!((vit_got[(qt * nh + qh) * hd + d] - exp).abs() < 0.02);
            }
        }
    }
}
