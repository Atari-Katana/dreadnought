//! Independent CPU `f64` reference oracles for deterministic `lossless_*` ops.

use half::bf16;

#[allow(clippy::too_many_arguments)]
pub fn verify_lossless_attention_bf16(
    att_bits: &[u16],
    qf: &[f64],
    kf: &[f64],
    vf: &[f64],
    qt: usize,
    past: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    sc: f64,
) {
    for t in 0..qt {
        for qh in 0..nh {
            let kvh = qh / (nh / nkv);
            let qv = &qf[(t * nh + qh) * hd..][..hd];
            let mut scores = Vec::new();
            let mut mx = f64::NEG_INFINITY;
            for j in 0..=(past + t) {
                let kv = &kf[(j * nkv + kvh) * hd..][..hd];
                let s = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f64>() * sc;
                mx = mx.max(s);
                scores.push(s);
            }
            let mut den = 0.0f64;
            let mut num = vec![0.0f64; hd];
            for (j, &s) in scores.iter().enumerate() {
                let p = (s - mx).exp();
                den += p;
                for d in 0..hd {
                    num[d] += p * vf[(j * nkv + kvh) * hd + d];
                }
            }
            for d in 0..hd {
                let expected = bf16::from_f64(num[d] / den).to_bits();
                assert_eq!(
                    att_bits[(t * nh + qh) * hd + d],
                    expected,
                    "lossless_attention BF16 mismatch"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn verify_lossless_gdn_bf16(
    gdn_bits: &[u16],
    gqf: &[f64],
    gkf: &[f64],
    gvf: &[f64],
    gg_f: &[f64],
    gbf: &[f64],
    gdn_h: usize,
    gdn_t: usize,
    dk_dim: usize,
    dv_dim: usize,
) {
    let mut st = vec![0.0f64; gdn_h * dk_dim * dv_dim];
    for t in 0..gdn_t {
        for h in 0..gdn_h {
            let k_sl = &gkf[(t * gdn_h + h) * dk_dim..][..dk_dim];
            let q_sl = &gqf[(t * gdn_h + h) * dk_dim..][..dk_dim];
            let rk = 1.0 / (k_sl.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            let rq = 1.0
                / ((q_sl.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt()
                    * (dk_dim as f64).sqrt());
            let kh: Vec<f64> = k_sl.iter().map(|v| v * rk).collect();
            let qh: Vec<f64> = q_sl.iter().map(|v| v * rq).collect();
            let decay = gg_f[t * gdn_h + h].exp();
            let beta = gbf[t * gdn_h + h];
            for j in 0..dv_dim {
                let mut v_hat = 0.0f64;
                for (i, &k_val) in kh.iter().enumerate() {
                    let idx = (h * dk_dim + i) * dv_dim + j;
                    st[idx] *= decay;
                    v_hat += st[idx] * k_val;
                }
                let delta = beta * (gvf[(t * gdn_h + h) * dv_dim + j] - v_hat);
                let mut out_val = 0.0f64;
                for i in 0..dk_dim {
                    let idx = (h * dk_dim + i) * dv_dim + j;
                    st[idx] += kh[i] * delta;
                    out_val += st[idx] * qh[i];
                }
                assert_eq!(
                    gdn_bits[(t * gdn_h + h) * dv_dim + j],
                    bf16::from_f64(out_val).to_bits(),
                    "lossless_gated_delta_rule BF16 mismatch"
                );
            }
        }
    }
}
