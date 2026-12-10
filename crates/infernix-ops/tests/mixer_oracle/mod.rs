//! Independent CPU `f64` reference oracles for Mixer, Hyper-Connection, and PLE ops.

pub fn cpu_gemm(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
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

#[allow(clippy::too_many_arguments)]
pub fn verify_attn_gdn_gating(
    xf: &[f64],
    awf: &[f64],
    gwf: &[f64],
    abf: &[f64],
    al_f: &[f64],
    db_f: &[f64],
    q_got: &[f64],
    k_got: &[f64],
    g_got: &[f64],
    v_got: &[f64],
    qkv_got: &[f64],
    z_got: &[f64],
    g_f32: &[f64],
    b_f32: &[f64],
    m: usize,
    k: usize,
    qr: usize,
    kr: usize,
    gr: usize,
    vr: usize,
    qkv_r: usize,
    z_r: usize,
    heads: usize,
) {
    let n_attn = qr + kr + gr + vr;
    let attn_or = cpu_gemm(xf, awf, m, n_attn, k);
    for rm in 0..m {
        for c in 0..qr {
            let o = attn_or[rm * n_attn + c];
            assert!((q_got[rm * qr + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
        for c in 0..kr {
            let o = attn_or[rm * n_attn + qr + c];
            assert!((k_got[rm * kr + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
        for c in 0..gr {
            let o = attn_or[rm * n_attn + qr + kr + c];
            assert!((g_got[rm * gr + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
        for c in 0..vr {
            let o = attn_or[rm * n_attn + qr + kr + gr + c];
            assert!((v_got[rm * vr + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
    }

    let gdn_or = cpu_gemm(xf, gwf, m, qkv_r + z_r, k);
    for rm in 0..m {
        for c in 0..qkv_r {
            let o = gdn_or[rm * (qkv_r + z_r) + c];
            assert!((qkv_got[rm * qkv_r + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
        for c in 0..z_r {
            let o = gdn_or[rm * (qkv_r + z_r) + qkv_r + c];
            assert!((z_got[rm * z_r + c] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
    }

    let ab_or = cpu_gemm(xf, abf, m, 2 * heads, k);
    for rm in 0..m {
        for h in 0..heads {
            let a = ab_or[rm * 2 * heads + h];
            let b = ab_or[rm * 2 * heads + heads + h];
            let g_or = -al_f[h].exp() * (1.0 + (a + db_f[h]).exp()).ln();
            let b_or = 1.0 / (1.0 + (-b).exp());
            assert!((g_f32[rm * heads + h] - g_or).abs() <= 1e-4);
            assert!((b_f32[rm * heads + h] - b_or).abs() <= 1e-4);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn verify_hc_oracle(
    hc_got: &[f64],
    inj_got: Option<&[f64]>,
    res_f: &[f64],
    nw_f: &[f64],
    dn_f: &[f64],
    up_f: &[f64],
    m: usize,
    streams: usize,
    rank: usize,
    hidden: usize,
) {
    let sh = streams * hidden;
    let down_rows = dn_f.len() / sh;
    for rm in 0..m {
        let mut rn = vec![0.0f64; sh];
        for s in 0..streams {
            let sl = &res_f[rm * sh + s * hidden..][..hidden];
            let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f64>() / hidden as f64 + 1e-6).sqrt();
            for d in 0..hidden {
                rn[s * hidden + d] = sl[d] * inv * (1.0 + nw_f[s * hidden + d]);
            }
        }
        let z = cpu_gemm(&rn, dn_f, 1, down_rows, sh);
        let m_vec: Vec<f64> = z[..rank]
            .iter()
            .map(|&v| {
                let x = v / streams as f64;
                x / (1.0 + (-x).exp())
            })
            .collect();
        if let Some(inj) = inj_got {
            for s in 0..streams {
                let x = z[rank + s] / streams as f64;
                let expected_inj = 2.0 / (1.0 + (-x).exp());
                assert!(
                    (inj[rm * streams + s] - expected_inj).abs() <= 0.01 * expected_inj.max(1.0),
                    "hc inject mismatch token={rm} s={s}"
                );
            }
        }
        let u = cpu_gemm(&m_vec, up_f, 1, sh, rank);
        for d in 0..hidden {
            let mut acc = 0.0f64;
            for s in 0..streams {
                acc += (1.0 / (1.0 + (-u[s * hidden + d]).exp())) * rn[s * hidden + d];
            }
            let o = acc / streams as f64;
            assert!((hc_got[rm * hidden + d] - o).abs() <= 0.02 * o.abs().max(1.0));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_ple_oracle(
    pk_f: &[f64],
    pv_f: &[f64],
    res_f: &[f64],
    nw_f: &[f64],
    cw_f: &[f64],
    m: usize,
    streams: usize,
    hidden: usize,
) -> Vec<f64> {
    let sh = streams * hidden;
    let mut gated_cpu = vec![0.0f64; m * sh];
    let mut nrm_cpu = vec![0.0f64; m * sh];
    for rm in 0..m {
        for s in 0..streams {
            let k_sl = &pk_f[rm * sh + s * hidden..][..hidden];
            let r_sl = &res_f[rm * sh + s * hidden..][..hidden];
            let nw_sl = &nw_f[s * hidden..][..hidden];
            let k_inv =
                1.0 / (k_sl.iter().map(|v| v * v).sum::<f64>() / hidden as f64 + 1e-6).sqrt();
            let r_inv =
                1.0 / (r_sl.iter().map(|v| v * v).sum::<f64>() / hidden as f64 + 1e-6).sqrt();
            let dot: f64 = (0..hidden)
                .map(|d| {
                    (k_sl[d] * k_inv * (1.0 + nw_sl[d])) * (r_sl[d] * r_inv * (1.0 + nw_sl[d]))
                })
                .sum();
            let g = dot / (hidden as f64).sqrt();
            let gs = g.abs().max(1e-6).sqrt().copysign(g);
            let sig = 1.0 / (1.0 + (-gs).exp());
            for d in 0..hidden {
                gated_cpu[rm * sh + s * hidden + d] = sig * pv_f[rm * hidden + d];
            }
            let g_sl = &gated_cpu[rm * sh + s * hidden..][..hidden];
            let g_inv =
                1.0 / (g_sl.iter().map(|v| v * v).sum::<f64>() / hidden as f64 + 1e-6).sqrt();
            for d in 0..hidden {
                nrm_cpu[rm * sh + s * hidden + d] = g_sl[d] * g_inv * (1.0 + nw_sl[d]);
            }
        }
    }
    let mut out = vec![0.0f64; m * sh];
    for rm in 0..m {
        for c in 0..sh {
            let mut conv = 0.0f64;
            for j in 0..3 {
                let lag = 2 - j;
                if rm >= lag {
                    conv += cw_f[j * sh + c] * nrm_cpu[(rm - lag) * sh + c];
                }
            }
            out[rm * sh + c] =
                res_f[rm * sh + c] + gated_cpu[rm * sh + c] + (conv / (1.0 + (-conv).exp()));
        }
    }
    out
}

pub fn run_hc_and_ple_suite(
    cache: &infernix_ops::kernel_cache::KernelCache,
    ctx: &infernix_core::cuda::CudaContext,
    stream: &infernix_core::cuda::CudaStream,
    m: usize,
) {
    use super::{bf16_to_f64_slice, download_bf16_raw, make_bf16, upload_bytes};
    use infernix_core::cuda::DeviceBuffer;
    use infernix_core::weight::{QType, QuantLayout, weight_geometry};
    use infernix_ops::mixer_proj::{
        hyper_connection_mix, hyper_connection_mix_scratch_bytes, ple_embed_fp8, ple_project,
        ple_project_scratch_bytes,
    };

    let (streams, rank, hidden) = (4usize, 16usize, 32usize);
    let sh = streams * hidden;
    let (res_r, res_f) = make_bf16(m, sh, 41);
    let (nw_r, nw_f) = make_bf16(1, sh, 43);
    let (dn_r, dn_f) = make_bf16(rank + streams, sh, 47);
    let (up_r, up_f) = make_bf16(sh, rank, 53);
    let dn_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[(rank + streams) as u64, sh as u64],
    )
    .unwrap();
    let up_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[sh as u64, rank as u64],
    )
    .unwrap();
    let dres = upload_bytes(ctx, &res_r);
    let dnw = upload_bytes(ctx, &nw_r);
    let ddn = upload_bytes(ctx, &dn_r);
    let dup = upload_bytes(ctx, &up_r);
    let dx_hc = DeviceBuffer::alloc(ctx, m * hidden * 2).unwrap();
    let dinj = DeviceBuffer::alloc(ctx, m * streams * 4).unwrap();
    let hc_sc = DeviceBuffer::alloc(
        ctx,
        hyper_connection_mix_scratch_bytes(m, streams, rank, hidden, true).unwrap(),
    )
    .unwrap();
    hyper_connection_mix(
        cache,
        ctx,
        stream,
        dres.as_device_ptr(),
        dnw.as_device_ptr(),
        ddn.as_device_ptr(),
        &dn_g,
        dup.as_device_ptr(),
        &up_g,
        m,
        streams,
        rank,
        hidden,
        1e-6,
        dx_hc.as_device_ptr(),
        Some(dinj.as_device_ptr()),
        hc_sc.as_device_ptr(),
    )
    .unwrap();
    stream.synchronize().unwrap();

    let hc_got = bf16_to_f64_slice(&download_bf16_raw(&dx_hc, m * hidden));
    let inj_got: Vec<f64> = super::download_f32_raw(&dinj, m * streams)
        .iter()
        .map(|&u| f64::from(f32::from_bits(u)))
        .collect();
    verify_hc_oracle(
        &hc_got,
        Some(&inj_got),
        &res_f,
        &nw_f,
        &dn_f,
        &up_f,
        m,
        streams,
        rank,
        hidden,
    );

    let (ple_sc_r, ple_sc_f) = make_bf16(1, 1, 9);
    let d_ple_in = upload_bytes(ctx, &[0x38u8, 0x3C, 0xB8, 0xBC]);
    let d_ple_sc = upload_bytes(ctx, &ple_sc_r);
    let d_ple_out = DeviceBuffer::alloc(ctx, 8).unwrap();
    ple_embed_fp8(
        cache,
        ctx,
        stream,
        d_ple_in.as_device_ptr(),
        d_ple_sc.as_device_ptr(),
        d_ple_out.as_device_ptr(),
        4,
    )
    .unwrap();

    let (pk_r, pk_f) = make_bf16(m, sh, 61);
    let (pv_r, pv_f) = make_bf16(m, hidden, 67);
    let (cw_r, cw_f) = make_bf16(3, sh, 71);
    let dpk = upload_bytes(ctx, &pk_r);
    let dpv = upload_bytes(ctx, &pv_r);
    let dcw = upload_bytes(ctx, &cw_r);
    let ple_sc =
        DeviceBuffer::alloc(ctx, ple_project_scratch_bytes(m, streams, hidden).unwrap()).unwrap();
    ple_project(
        cache,
        ctx,
        stream,
        dpk.as_device_ptr(),
        dpv.as_device_ptr(),
        dres.as_device_ptr(),
        dnw.as_device_ptr(),
        dnw.as_device_ptr(),
        dnw.as_device_ptr(),
        dcw.as_device_ptr(),
        ple_sc.as_device_ptr(),
        m,
        streams,
        hidden,
        3,
        1,
        1e-6,
    )
    .unwrap();
    stream.synchronize().unwrap();

    let ple_emb_got = bf16_to_f64_slice(&download_bf16_raw(&d_ple_out, 4));
    for (i, &fv) in [1.0f64, 1.5, -1.0, -1.5].iter().enumerate() {
        let o = fv * ple_sc_f[0];
        assert!((ple_emb_got[i] - o).abs() <= 0.01 * o.abs().max(1.0));
    }

    let ple_res_got = bf16_to_f64_slice(&download_bf16_raw(&dres, m * sh));
    let ple_res_or = cpu_ple_oracle(&pk_f, &pv_f, &res_f, &nw_f, &cw_f, m, streams, hidden);
    for (g, o) in ple_res_got.iter().zip(ple_res_or.iter()) {
        assert!((g - o).abs() <= 0.025 * o.abs().max(1.0));
    }
}

pub fn run_hc_none_multi_token(
    cache: &infernix_ops::kernel_cache::KernelCache,
    ctx: &infernix_core::cuda::CudaContext,
    stream: &infernix_core::cuda::CudaStream,
    m: usize,
) {
    use super::{bf16_to_f64_slice, download_bf16_raw, make_bf16, upload_bytes};
    use infernix_core::cuda::DeviceBuffer;
    use infernix_core::weight::{QType, QuantLayout, weight_geometry};
    use infernix_ops::mixer_proj::{hyper_connection_mix, hyper_connection_mix_scratch_bytes};

    assert!(m > 1, "multi-token HC None test requires tokens > 1");
    let (streams, rank, hidden) = (4usize, 16usize, 32usize);
    let sh = streams * hidden;
    let (res_r, res_f) = make_bf16(m, sh, 83);
    let (nw_r, nw_f) = make_bf16(1, sh, 89);
    let (dn_r, dn_f) = make_bf16(rank, sh, 97);
    let (up_r, up_f) = make_bf16(sh, rank, 101);
    let dn_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[rank as u64, sh as u64],
    )
    .unwrap();
    let up_g = weight_geometry(
        QType::Bf16,
        QuantLayout::Contiguous,
        &[sh as u64, rank as u64],
    )
    .unwrap();
    let dres = upload_bytes(ctx, &res_r);
    let dnw = upload_bytes(ctx, &nw_r);
    let ddn = upload_bytes(ctx, &dn_r);
    let dup = upload_bytes(ctx, &up_r);
    let dx_hc = DeviceBuffer::alloc(ctx, m * hidden * 2).unwrap();
    let hc_sc = DeviceBuffer::alloc(
        ctx,
        hyper_connection_mix_scratch_bytes(m, streams, rank, hidden, false).unwrap(),
    )
    .unwrap();
    hyper_connection_mix(
        cache,
        ctx,
        stream,
        dres.as_device_ptr(),
        dnw.as_device_ptr(),
        ddn.as_device_ptr(),
        &dn_g,
        dup.as_device_ptr(),
        &up_g,
        m,
        streams,
        rank,
        hidden,
        1e-6,
        dx_hc.as_device_ptr(),
        None,
        hc_sc.as_device_ptr(),
    )
    .unwrap();
    stream.synchronize().unwrap();

    let hc_got = bf16_to_f64_slice(&download_bf16_raw(&dx_hc, m * hidden));
    verify_hc_oracle(
        &hc_got, None, &res_f, &nw_f, &dn_f, &up_f, m, streams, rank, hidden,
    );
}
