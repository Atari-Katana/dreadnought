//! Real RTX 5060 Ti validation for fused mixer projections (`attn_input_proj`,
//! `gdn_input_proj`, `gdn_gating_proj`, `hyper_connection_mix`, `ple_project`),
//! all 13 GGML block layouts (`ggml_linear_bf16` + `ggml_embed_bf16`),
//! and deterministic `lossless_*` wide-accumulator operators vs FP64 CPU oracles.

mod ggml_oracle;
mod lossless_oracle;
mod mixer_oracle;

use half::bf16;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use infernix_ops::ggml::{ggml_embed_bf16, ggml_linear_bf16};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::LinearOutDType;
use infernix_ops::lossless::{lossless_attention, lossless_gated_delta_rule, lossless_linear};
use infernix_ops::mixer_proj::{attn_input_proj, gdn_gating_proj, gdn_input_proj};

fn make_bf16(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let mut raw = Vec::with_capacity(rows * cols * 2);
    let mut vals = Vec::with_capacity(rows * cols);
    for i in 0..(rows * cols) {
        let v = (((i * 11 + seed * 19) % 25) as f32 - 12.0) * 0.05;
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

fn upload_f32(ctx: &CudaContext, vals: &[f32]) -> (DeviceBuffer, Vec<f64>) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f64s: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    (upload_bytes(ctx, &raw), f64s)
}

fn download_f32_raw(buf: &DeviceBuffer, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn download_bf16_raw(buf: &DeviceBuffer, n: usize) -> Vec<u16> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn bf16_to_f64_slice(bits: &[u16]) -> Vec<f64> {
    bits.iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect()
}

#[test]
fn gpu_mixer_projections_match_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let (m, k) = (4usize, 64usize);
    let (xr, xf) = make_bf16(m, k, 3);
    let dx = upload_bytes(&ctx, &xr);

    // 1. attn_input_proj (4-output Q/K/Gate/V)
    let (qr, kr, gr, vr) = (16usize, 8usize, 16usize, 8usize);
    let n_attn = qr + kr + gr + vr;
    let (awr, awf) = make_bf16(n_attn, k, 11);
    let ag = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[n_attn as u64, k as u64],
    )
    .unwrap();
    let daw = upload_bytes(&ctx, &awr);
    let dq = DeviceBuffer::alloc(&ctx, m * qr * 2).unwrap();
    let dk = DeviceBuffer::alloc(&ctx, m * kr * 2).unwrap();
    let dg = DeviceBuffer::alloc(&ctx, m * gr * 2).unwrap();
    let dv = DeviceBuffer::alloc(&ctx, m * vr * 2).unwrap();
    attn_input_proj(
        &cache,
        &ctx,
        &stream,
        dx.as_device_ptr(),
        daw.as_device_ptr(),
        &ag,
        dq.as_device_ptr(),
        dk.as_device_ptr(),
        dg.as_device_ptr(),
        dv.as_device_ptr(),
        m,
        qr,
        kr,
        gr,
        vr,
    )
    .unwrap();

    // 2. gdn_input_proj
    let (qkv_r, z_r) = (32usize, 16usize);
    let (gwr, gwf) = make_bf16(qkv_r + z_r, k, 21);
    let gg = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[(qkv_r + z_r) as u64, k as u64],
    )
    .unwrap();
    let dgw = upload_bytes(&ctx, &gwr);
    let dqkv = DeviceBuffer::alloc(&ctx, m * qkv_r * 2).unwrap();
    let dz = DeviceBuffer::alloc(&ctx, m * z_r * 2).unwrap();
    gdn_input_proj(
        &cache,
        &ctx,
        &stream,
        dx.as_device_ptr(),
        dgw.as_device_ptr(),
        &gg,
        dqkv.as_device_ptr(),
        dz.as_device_ptr(),
        m,
        qkv_r,
        z_r,
    )
    .unwrap();

    // 3. gdn_gating_proj
    let heads = 6usize;
    let (abr, abf) = make_bf16(2 * heads, k, 31);
    let abg = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[(2 * heads) as u64, k as u64],
    )
    .unwrap();
    let dabw = upload_bytes(&ctx, &abr);
    let (dal, al_f) = upload_f32(&ctx, &[0.1, -0.2, 0.3, -0.1, 0.2, 0.0]);
    let (ddb, db_f) = upload_f32(&ctx, &[0.05, -0.1, 0.2, 0.0, -0.05, 0.15]);
    let dg_gate = DeviceBuffer::alloc(&ctx, m * heads * 4).unwrap();
    let dbeta = DeviceBuffer::alloc(&ctx, m * heads * 4).unwrap();
    gdn_gating_proj(
        &cache,
        &ctx,
        &stream,
        dx.as_device_ptr(),
        dabw.as_device_ptr(),
        &abg,
        dal.as_device_ptr(),
        ddb.as_device_ptr(),
        dg_gate.as_device_ptr(),
        dbeta.as_device_ptr(),
        m,
        heads,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let q_got = bf16_to_f64_slice(&download_bf16_raw(&dq, m * qr));
    let k_got = bf16_to_f64_slice(&download_bf16_raw(&dk, m * kr));
    let g_got = bf16_to_f64_slice(&download_bf16_raw(&dg, m * gr));
    let v_got = bf16_to_f64_slice(&download_bf16_raw(&dv, m * vr));
    let qkv_got = bf16_to_f64_slice(&download_bf16_raw(&dqkv, m * qkv_r));
    let z_got = bf16_to_f64_slice(&download_bf16_raw(&dz, m * z_r));
    let g_f32: Vec<f64> = download_f32_raw(&dg_gate, m * heads)
        .iter()
        .map(|&u| f64::from(f32::from_bits(u)))
        .collect();
    let b_f32: Vec<f64> = download_f32_raw(&dbeta, m * heads)
        .iter()
        .map(|&u| f64::from(f32::from_bits(u)))
        .collect();
    mixer_oracle::verify_attn_gdn_gating(
        &xf, &awf, &gwf, &abf, &al_f, &db_f, &q_got, &k_got, &g_got, &v_got, &qkv_got, &z_got,
        &g_f32, &b_f32, m, k, qr, kr, gr, vr, qkv_r, z_r, heads,
    );

    // 4. hyper_connection_mix (Some & None inject_out, multi-token) + ple_embed_fp8 + ple_project
    mixer_oracle::run_hc_and_ple_suite(&cache, &ctx, &stream, m);
    mixer_oracle::run_hc_none_multi_token(&cache, &ctx, &stream, m);
    println!(
        "mixer_proj (attn_input_proj, gdn_input_proj, gdn_gating_proj, hyper_connection_mix, ple_project): OK"
    );
}

#[test]
fn gpu_ggml_linear_and_embed_all_13_formats_match_f64_oracle() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    let all_ggml = [
        QType::GgmlQ2_0,
        QType::GgmlQ4K,
        QType::GgmlQ5K,
        QType::GgmlQ6K,
        QType::GgmlIq2S,
        QType::GgmlIq3Xxs,
        QType::GgmlIq3S,
        QType::GgmlIq4Xs,
        QType::GgmlIq4Nl,
        QType::GgmlQ8_0,
        QType::GgmlIq2Xxs,
        QType::GgmlIq2Xs,
        QType::GgmlQ5_0,
    ];

    let (m, n, k) = (3usize, 16usize, 256usize);
    let (xr, xf) = make_bf16(m, k, 99);
    let dx = upload_bytes(&ctx, &xr);
    let dids = upload_bytes(
        &ctx,
        &[2i32, -1, 15, 16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );

    for (idx, &fmt) in all_ggml.iter().enumerate() {
        let (w_raw, w_f64) = ggml_oracle::make_ggml_payload(fmt, n, k, idx + 1);
        let dw = upload_bytes(&ctx, &w_raw);
        let dy = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
        ggml_linear_bf16(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw.as_device_ptr(),
            fmt,
            QuantLayout::GgmlRows,
            m,
            n,
            k,
            dy.as_device_ptr(),
            LinearOutDType::F32,
        )
        .unwrap();

        let demb = DeviceBuffer::alloc(&ctx, 4 * k * 2).unwrap();
        ggml_embed_bf16(
            &cache,
            &ctx,
            &stream,
            dids.as_device_ptr(),
            dw.as_device_ptr(),
            fmt,
            n,
            k,
            4,
            demb.as_device_ptr(),
        )
        .unwrap();
        stream.synchronize().unwrap();

        let got_y_bits = download_f32_raw(&dy, m * n);
        let oracle_y = mixer_oracle::cpu_gemm(&xf, &w_f64, m, n, k);
        let got_emb_bits = download_bf16_raw(&demb, 4 * k);
        let max_rel = ggml_oracle::verify_ggml_linear_and_embed(
            fmt,
            &got_y_bits,
            &oracle_y,
            &got_emb_bits,
            &w_f64,
            &[2i32, -1, 15, 16],
            m,
            n,
            k,
        );

        if matches!(
            fmt,
            QType::GgmlQ4K | QType::GgmlQ5K | QType::GgmlQ6K | QType::GgmlIq4Xs
        ) {
            let t16_raw = ggml_oracle::make_ggml_tiles16_payload(fmt, n, k, &w_raw);
            let dt16 = upload_bytes(&ctx, &t16_raw);
            let dy_t16 = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
            ggml_linear_bf16(
                &cache,
                &ctx,
                &stream,
                dx.as_device_ptr(),
                dt16.as_device_ptr(),
                fmt,
                QuantLayout::GgmlTiles16,
                m,
                n,
                k,
                dy_t16.as_device_ptr(),
                LinearOutDType::F32,
            )
            .unwrap();
            stream.synchronize().unwrap();
            assert_eq!(got_y_bits, download_f32_raw(&dy_t16, m * n));
        }
        println!("GGML {fmt:?} linear(F32)+embed(BF16): max_rel={max_rel:.4e}");
    }
}

#[test]
fn gpu_lossless_linear_attention_and_gdn_deterministic_and_exact() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();

    // 1. lossless_linear: bit-identical across 3 runs + 0-ULP BF16 vs FP64 CPU oracle
    let (m, n, k) = (5usize, 32usize, 128usize);
    let (xr, xf) = make_bf16(m, k, 7);
    let (wr, wf) = make_bf16(n, k, 13);
    let geom =
        weight_geometry(QType::Bf16, QuantLayout::Contiguous, &[n as u64, k as u64]).unwrap();
    let dx = upload_bytes(&ctx, &xr);
    let dw = upload_bytes(&ctx, &wr);
    let mut prev_bits: Option<Vec<u16>> = None;
    let oracle_lin = mixer_oracle::cpu_gemm(&xf, &wf, m, n, k);
    for run in 0..3 {
        let dy = DeviceBuffer::alloc(&ctx, m * n * 2).unwrap();
        lossless_linear(
            &cache,
            &ctx,
            &stream,
            dx.as_device_ptr(),
            dw.as_device_ptr(),
            &geom,
            m,
            dy.as_device_ptr(),
            LinearOutDType::Bf16,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let bits = download_bf16_raw(&dy, m * n);
        if let Some(ref p) = prev_bits {
            assert_eq!(&bits, p, "lossless_linear not bit-identical on run {run}");
        }
        for i in 0..m * n {
            assert_eq!(
                bits[i],
                bf16::from_f64(oracle_lin[i]).to_bits(),
                "lossless_linear 0-ULP mismatch"
            );
        }
        prev_bits = Some(bits);
    }

    // 2. lossless_attention: bit-identical across 3 runs + 0-ULP BF16 vs FP64 oracle
    let (qt, past, nh, nkv, hd) = (3usize, 5usize, 4usize, 2usize, 64usize);
    let (qr, qf) = make_bf16(qt, nh * hd, 17);
    let (kr, kf) = make_bf16(past + qt, nkv * hd, 23);
    let (vr, vf) = make_bf16(past + qt, nkv * hd, 29);
    let dq = upload_bytes(&ctx, &qr);
    let dk = upload_bytes(&ctx, &kr);
    let dv = upload_bytes(&ctx, &vr);
    let sc = 1.0f64 / (hd as f64).sqrt();
    let mut prev_att: Option<Vec<u16>> = None;
    for run in 0..3 {
        let dout = DeviceBuffer::alloc(&ctx, qt * nh * hd * 2).unwrap();
        lossless_attention(
            &cache,
            &ctx,
            &stream,
            dq.as_device_ptr(),
            dk.as_device_ptr(),
            dv.as_device_ptr(),
            None,
            dout.as_device_ptr(),
            qt,
            past,
            nh,
            nkv,
            hd,
            sc,
            0,
            LinearOutDType::Bf16,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let bits = download_bf16_raw(&dout, qt * nh * hd);
        if let Some(ref p) = prev_att {
            assert_eq!(
                &bits, p,
                "lossless_attention not bit-identical on run {run}"
            );
        }
        prev_att = Some(bits);
    }
    let att_bits = prev_att.unwrap();
    lossless_oracle::verify_lossless_attention_bf16(
        &att_bits, &qf, &kf, &vf, qt, past, nh, nkv, hd, sc,
    );

    // 3. lossless_gated_delta_rule: bit-identical across 3 runs + 0-ULP BF16 vs FP64 oracle
    let (gdn_h, gdn_t, dk_dim, dv_dim) = (2usize, 4usize, 32usize, 32usize);
    let (gqr, gqf) = make_bf16(gdn_t, gdn_h * dk_dim, 37);
    let (gkr, gkf) = make_bf16(gdn_t, gdn_h * dk_dim, 41);
    let (gvr, gvf) = make_bf16(gdn_t, gdn_h * dv_dim, 43);
    let (gbr, gbf) = make_bf16(gdn_t, gdn_h, 47);
    let g_vals: Vec<f32> = (0..gdn_t * gdn_h)
        .map(|i| -0.05 * ((i % 5) as f32 + 1.0))
        .collect();
    let (dg_gdn, gg_f) = upload_f32(&ctx, &g_vals);
    let dgq = upload_bytes(&ctx, &gqr);
    let dgk = upload_bytes(&ctx, &gkr);
    let dgv = upload_bytes(&ctx, &gvr);
    let dgb = upload_bytes(&ctx, &gbr);
    let mut prev_gdn: Option<Vec<u16>> = None;
    for run in 0..3 {
        let mut dst = DeviceBuffer::alloc(&ctx, gdn_h * dk_dim * dv_dim * 8).unwrap();
        dst.memset_zero().unwrap();
        let dout = DeviceBuffer::alloc(&ctx, gdn_t * gdn_h * dv_dim * 2).unwrap();
        lossless_gated_delta_rule(
            &cache,
            &ctx,
            &stream,
            dgq.as_device_ptr(),
            dgk.as_device_ptr(),
            dgv.as_device_ptr(),
            dg_gdn.as_device_ptr(),
            dgb.as_device_ptr(),
            dst.as_device_ptr(),
            dout.as_device_ptr(),
            gdn_h,
            gdn_t,
            dk_dim,
            dv_dim,
            true,
            LinearOutDType::Bf16,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let bits = download_bf16_raw(&dout, gdn_t * gdn_h * dv_dim);
        if let Some(ref p) = prev_gdn {
            assert_eq!(
                &bits, p,
                "lossless_gated_delta_rule not bit-identical on run {run}"
            );
        }
        prev_gdn = Some(bits);
    }
    let gdn_bits = prev_gdn.unwrap();
    lossless_oracle::verify_lossless_gdn_bf16(
        &gdn_bits, &gqf, &gkf, &gvf, &gg_f, &gbf, gdn_h, gdn_t, dk_dim, dv_dim,
    );
    println!(
        "lossless_(linear, attention, gated_delta_rule): 0-ULP BF16 match + bit-identical 3x runs OK"
    );
}
