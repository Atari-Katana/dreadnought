//! Real RTX 5060 Ti numerical oracle validation for elementwise, cast, embed,
//! l2norm, rmsnorm (all 4 epilogues), layer_norm, rope_1d, and mrope_3d kernels.

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::elementwise::{
    add_bias_bf16, cast_bf16_to_f32, cast_f32_to_bf16, embed_gather_bf16, gelu_bf16, l2norm_bf16,
    residual_add_bf16, sigmoid_gate_mul_bf16, silu_and_mul_bf16,
};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::norm_rope::{
    RmsEpilogue, layer_norm_bf16, mrope_3d_bf16, rmsnorm_bf16, rope_1d_bf16,
};

fn upload_bf16(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let bf_bits: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let raw: Vec<u8> = bf_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f64s: Vec<f64> = bf_bits
        .iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect();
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

fn assert_close_bf16(got: &[f64], oracle: &[f64], label: &str) {
    assert_eq!(got.len(), oracle.len(), "{label} length mismatch");
    for (i, (&g, &o)) in got.iter().zip(oracle.iter()).enumerate() {
        let tol = 0.02 * o.abs().max(1.0);
        assert!(
            (g - o).abs() <= tol,
            "{label}[{i}]: got={g}, oracle={o}, diff={}, tol={tol}",
            (g - o).abs()
        );
    }
}

#[test]
fn gpu_elementwise_embed_and_l2norm_match_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let rows = 3usize;
    let cols = 72usize;
    let n = rows * cols;
    let a_src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 2.0).collect();
    let b_src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 1.5).collect();
    let bias_src: Vec<f32> = (0..cols).map(|c| (c as f32 - 36.0) * 0.05).collect();

    let (da, a64) = upload_bf16(&ctx, &a_src);
    let (db, b64) = upload_bf16(&ctx, &b_src);
    let (dbias, bias64) = upload_bf16(&ctx, &bias_src);
    let dout = DeviceBuffer::alloc(&ctx, n * 2).unwrap();
    let df32 = DeviceBuffer::alloc(&ctx, n * 4).unwrap();

    residual_add_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        db.as_device_ptr(),
        dout.as_device_ptr(),
        n,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let add_oracle: Vec<f64> = a64.iter().zip(&b64).map(|(x, y)| x + y).collect();
    assert_close_bf16(&download_bf16(&dout, n), &add_oracle, "residual_add");

    add_bias_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        dbias.as_device_ptr(),
        dout.as_device_ptr(),
        rows,
        cols,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let bias_oracle: Vec<f64> = (0..n).map(|i| a64[i] + bias64[i % cols]).collect();
    assert_close_bf16(&download_bf16(&dout, n), &bias_oracle, "add_bias");

    silu_and_mul_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        db.as_device_ptr(),
        dout.as_device_ptr(),
        n,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let silu_oracle: Vec<f64> = a64
        .iter()
        .zip(&b64)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert_close_bf16(&download_bf16(&dout, n), &silu_oracle, "silu_and_mul");

    sigmoid_gate_mul_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        db.as_device_ptr(),
        dout.as_device_ptr(),
        n,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let sig_oracle: Vec<f64> = a64
        .iter()
        .zip(&b64)
        .map(|(&x, &z)| x / (1.0 + (-z).exp()))
        .collect();
    assert_close_bf16(&download_bf16(&dout, n), &sig_oracle, "sigmoid_gate_mul");

    gelu_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        dout.as_device_ptr(),
        n,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    let gelu_oracle: Vec<f64> = a64
        .iter()
        .map(|&x| 0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh()))
        .collect();
    assert_close_bf16(&download_bf16(&dout, n), &gelu_oracle, "gelu");

    // Cast roundtrip
    cast_bf16_to_f32(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        df32.as_device_ptr(),
        n,
    )
    .unwrap();
    cast_f32_to_bf16(
        &cache,
        &ctx,
        &stream,
        df32.as_device_ptr(),
        dout.as_device_ptr(),
        n,
    )
    .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(download_f32(&df32, n), a64);
    assert_eq!(download_bf16(&dout, n), a64);

    // Embed gather including out-of-range sentinel handling (-1 -> 0)
    let ids = upload_i32(&ctx, &[2, 0, -1]);
    let dout_emb = DeviceBuffer::alloc(&ctx, 3 * cols * 2).unwrap();
    embed_gather_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        ids.as_device_ptr(),
        dout_emb.as_device_ptr(),
        3,
        cols,
        rows,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let got_emb = download_bf16(&dout_emb, 3 * cols);
    assert_eq!(&got_emb[..cols], &a64[2 * cols..3 * cols]);
    assert_eq!(&got_emb[cols..2 * cols], &a64[..cols]);
    assert!(got_emb[2 * cols..].iter().all(|&v| v == 0.0));

    // L2Norm
    let eps = 1e-6f32;
    l2norm_bf16(
        &cache,
        &ctx,
        &stream,
        da.as_device_ptr(),
        dout.as_device_ptr(),
        rows,
        cols,
        eps,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut l2_oracle = vec![0.0f64; n];
    for r in 0..rows {
        let sum_sq: f64 = a64[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
        let inv = 1.0 / (sum_sq + f64::from(eps)).sqrt();
        for c in 0..cols {
            l2_oracle[r * cols + c] = a64[r * cols + c] * inv;
        }
    }
    assert_close_bf16(&download_bf16(&dout, n), &l2_oracle, "l2norm");
}

#[test]
fn gpu_rmsnorm_layernorm_and_rope_match_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let rows = 4usize;
    let dim = 128usize;
    let n = rows * dim;
    let eps = 1e-6f32;

    let x_src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 1.7).collect();
    let w_src: Vec<f32> = (0..dim).map(|c| 0.8 + ((c % 11) as f32) * 0.05).collect();
    let z_src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 1.3).collect();
    let b_src: Vec<f32> = (0..dim).map(|c| ((c as f32) - 64.0) * 0.01).collect();

    let (dx, x64) = upload_bf16(&ctx, &x_src);
    let (dw, w64) = upload_bf16(&ctx, &w_src);
    let (dz, z64) = upload_bf16(&ctx, &z_src);
    let (dbias, bias64) = upload_bf16(&ctx, &b_src);
    let dout = DeviceBuffer::alloc(&ctx, n * 2).unwrap();

    for epilogue in [
        RmsEpilogue::Plain,
        RmsEpilogue::Offset,
        RmsEpilogue::Gated,
        RmsEpilogue::SigmoidGated,
    ] {
        rmsnorm_bf16(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw.as_device_ptr(),
            Some(dz.as_device_ptr()),
            dout.as_device_ptr(),
            rows,
            dim,
            eps,
            epilogue,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut oracle = vec![0.0f64; n];
        for r in 0..rows {
            let sq: f64 = x64[r * dim..(r + 1) * dim].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / (dim as f64) + f64::from(eps)).sqrt();
            for c in 0..dim {
                let w = match epilogue {
                    RmsEpilogue::Offset => w64[c] + 1.0,
                    _ => w64[c],
                };
                let mut v = x64[r * dim + c] * inv * w;
                let z = z64[r * dim + c];
                if epilogue == RmsEpilogue::Gated {
                    v *= z / (1.0 + (-z).exp());
                } else if epilogue == RmsEpilogue::SigmoidGated {
                    v *= 1.0 / (1.0 + (-z).exp());
                }
                oracle[r * dim + c] = v;
            }
        }
        assert_close_bf16(
            &download_bf16(&dout, n),
            &oracle,
            &format!("rms_{epilogue:?}"),
        );
    }

    layer_norm_bf16(
        &cache,
        &ctx,
        &stream,
        dx.as_device_ptr(),
        dw.as_device_ptr(),
        Some(dbias.as_device_ptr()),
        dout.as_device_ptr(),
        rows,
        dim,
        eps,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut ln_oracle = vec![0.0f64; n];
    for r in 0..rows {
        let row = &x64[r * dim..(r + 1) * dim];
        let mean: f64 = row.iter().sum::<f64>() / (dim as f64);
        let var: f64 = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (dim as f64);
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for c in 0..dim {
            ln_oracle[r * dim + c] = (row[c] - mean) * inv * w64[c] + bias64[c];
        }
    }
    assert_close_bf16(&download_bf16(&dout, n), &ln_oracle, "layer_norm");

    // 1D Partial RoPE (head_dim=64, rotary_dim=32)
    let tokens = 3usize;
    let qh = 4usize;
    let kh = 2usize;
    let hd = 64usize;
    let rd = 32usize;
    let theta = 1_000_000.0f32;
    let q_src: Vec<f32> = (0..tokens * qh * hd)
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    let k_src: Vec<f32> = (0..tokens * kh * hd)
        .map(|i| ((i as f32) * 0.19).cos())
        .collect();
    let (dq, mut q_ora) = upload_bf16(&ctx, &q_src);
    let (dk, mut k_ora) = upload_bf16(&ctx, &k_src);
    let dpos = upload_i32(&ctx, &[0, 5, 19]);

    rope_1d_bf16(
        &cache,
        &ctx,
        &stream,
        dpos.as_device_ptr(),
        dq.as_device_ptr(),
        Some(dk.as_device_ptr()),
        tokens,
        qh,
        kh,
        hd,
        rd,
        theta,
    )
    .unwrap();
    stream.synchronize().unwrap();
    for (t, &pos) in [0i32, 5, 19].iter().enumerate() {
        for p in 0..(rd / 2) {
            let freq = f64::from(theta).powf(-(2.0 * p as f64) / (rd as f64));
            let angle = f64::from(pos) * freq;
            let (s, c) = angle.sin_cos();
            for h in 0..qh {
                let base = (t * qh + h) * hd;
                let x0 = q_ora[base + p];
                let x1 = q_ora[base + p + rd / 2];
                q_ora[base + p] = x0 * c - x1 * s;
                q_ora[base + p + rd / 2] = x1 * c + x0 * s;
            }
            for h in 0..kh {
                let base = (t * kh + h) * hd;
                let x0 = k_ora[base + p];
                let x1 = k_ora[base + p + rd / 2];
                k_ora[base + p] = x0 * c - x1 * s;
                k_ora[base + p + rd / 2] = x1 * c + x0 * s;
            }
        }
    }
    assert_close_bf16(&download_bf16(&dq, q_src.len()), &q_ora, "rope_1d_q");
    assert_close_bf16(&download_bf16(&dk, k_src.len()), &k_ora, "rope_1d_k");

    // 3D Interleaved MRoPE (sections=[6, 5, 5], rd=32 -> half=16)
    let pos_3d = [
        1, 2, 3, // T
        4, 5, 6, // H
        7, 8, 9, // W
    ];
    let dpos3 = upload_i32(&ctx, &pos_3d);
    let (dq3, mut q3_ora) = upload_bf16(&ctx, &q_src);
    mrope_3d_bf16(
        &cache,
        &ctx,
        &stream,
        dpos3.as_device_ptr(),
        dq3.as_device_ptr(),
        None,
        tokens,
        qh,
        0,
        hd,
        rd,
        theta,
        true,
        [6, 5, 5],
    )
    .unwrap();
    stream.synchronize().unwrap();
    for t in 0..tokens {
        for p in 0..(rd / 2) {
            let axis = if p % 3 == 1 && p < 15 {
                1
            } else if p % 3 == 2 && p < 15 {
                2
            } else {
                0
            };
            let pos = pos_3d[axis * tokens + t];
            let freq = f64::from(theta).powf(-(2.0 * p as f64) / (rd as f64));
            let (s, c) = (f64::from(pos) * freq).sin_cos();
            for h in 0..qh {
                let base = (t * qh + h) * hd;
                let x0 = q3_ora[base + p];
                let x1 = q3_ora[base + p + rd / 2];
                q3_ora[base + p] = x0 * c - x1 * s;
                q3_ora[base + p + rd / 2] = x1 * c + x0 * s;
            }
        }
    }
    assert_close_bf16(&download_bf16(&dq3, q_src.len()), &q3_ora, "mrope_3d_q");
}
