use std::collections::BTreeMap;

pub fn matmul(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = (0..k).map(|i| x[r * k + i] * w[c * k + i]).sum();
        }
    }
    out
}

pub fn rmsnorm(x: &[f64], w: &[f64], rows: usize, dim: usize, add_one: bool) -> Vec<f64> {
    let mut out = vec![0.0; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / (dim as f64) + 1e-6).sqrt();
        for d in 0..dim {
            let g = if add_one { 1.0 + w[d] } else { w[d] };
            out[r * dim + d] = row[d] * inv * g;
        }
    }
    out
}

pub fn rope_1d(v: &mut [f64], pos: &[usize], heads: usize, hd: usize, rd: usize, theta: f64) {
    let half = rd / 2;
    for (t, &p) in pos.iter().enumerate() {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            for i in 0..half {
                let ang = (p as f64) / theta.powf((2 * i) as f64 / (rd as f64));
                let (s, c) = ang.sin_cos();
                let (x0, x1) = (v[base + i], v[base + half + i]);
                v[base + i] = x0 * c - x1 * s;
                v[base + half + i] = x0 * s + x1 * c;
            }
        }
    }
}

pub fn swiglu(
    w: &BTreeMap<String, Vec<f64>>,
    p: &str,
    x: &[f64],
    t: usize,
    h: usize,
    ir: usize,
) -> Vec<f64> {
    let g = matmul(x, &w[&format!("{p}gate")], t, ir, h);
    let u = matmul(x, &w[&format!("{p}up")], t, ir, h);
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    matmul(&act, &w[&format!("{p}down")], t, h, ir)
}

#[derive(Default)]
pub struct OracleState {
    pub conv: Vec<f64>,
    pub gdn: Vec<f64>,
    pub k_hist: Vec<f64>,
    pub v_hist: Vec<f64>,
    pub past: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn oracle_step(
    w: &BTreeMap<String, Vec<f64>>,
    st: &mut OracleState,
    tokens: &[i32],
    is_moe: bool,
    lora: Option<(&[f64], &[f64], f64, usize)>,
    ablate: Option<(&[f64], f64)>,
) -> Vec<f64> {
    let (h, v_sz, t) = (16usize, 32usize, tokens.len());
    let (kh, kd, vh, vd) = (2usize, 4usize, 4usize, 4usize);
    let (kw, vw, cc) = (kh * kd, vh * vd, 2 * kh * kd + vh * vd);
    if st.conv.is_empty() {
        st.conv = vec![0.0; 3 * cc];
        st.gdn = vec![0.0; vh * kd * vd];
    }
    let mut hid: Vec<f64> = tokens
        .iter()
        .flat_map(|&tok| {
            w["text/token_embedding"][tok as usize * h..(tok as usize + 1) * h]
                .iter()
                .copied()
        })
        .collect();

    // Layer 0: GDN
    let xn = rmsnorm(&hid, &w["text/layers/0/input_norm"], t, h, true);
    let (q, k, v, z, a, b) = (
        matmul(&xn, &w["text/layers/0/gdn/query"], t, kw, h),
        matmul(&xn, &w["text/layers/0/gdn/key"], t, kw, h),
        matmul(&xn, &w["text/layers/0/gdn/value"], t, vw, h),
        matmul(&xn, &w["text/layers/0/gdn/z"], t, vw, h),
        matmul(&xn, &w["text/layers/0/gdn/a_projection"], t, vh, h),
        matmul(&xn, &w["text/layers/0/gdn/b_projection"], t, vh, h),
    );
    let mut conv_in = vec![0.0; t * cc];
    for r in 0..t {
        conv_in[r * cc..r * cc + kw].copy_from_slice(&q[r * kw..(r + 1) * kw]);
        conv_in[r * cc + kw..r * cc + 2 * kw].copy_from_slice(&k[r * kw..(r + 1) * kw]);
        conv_in[r * cc + 2 * kw..r * cc + cc].copy_from_slice(&v[r * vw..(r + 1) * vw]);
    }
    let cw = &w["text/layers/0/gdn/convolution"];
    let mut c_out = vec![0.0; t * cc];
    for r in 0..t {
        for c in 0..cc {
            let x0 = if r >= 3 {
                conv_in[(r - 3) * cc + c]
            } else {
                st.conv[r * cc + c]
            };
            let x1 = if r >= 2 {
                conv_in[(r - 2) * cc + c]
            } else {
                st.conv[(r + 1) * cc + c]
            };
            let x2 = if r >= 1 {
                conv_in[(r - 1) * cc + c]
            } else {
                st.conv[(r + 2) * cc + c]
            };
            let x3 = conv_in[r * cc + c];
            let s = cw[c] * x0 + cw[cc + c] * x1 + cw[2 * cc + c] * x2 + cw[3 * cc + c] * x3;
            c_out[r * cc + c] = s / (1.0 + (-s).exp());
        }
    }
    let mut new_conv = vec![0.0; 3 * cc];
    for slot in 0..3 {
        let src_t = t as isize - 3 + slot as isize;
        for c in 0..cc {
            new_conv[slot * cc + c] = if src_t >= 0 {
                conv_in[src_t as usize * cc + c]
            } else {
                st.conv[(src_t + 3) as usize * cc + c]
            };
        }
    }
    st.conv = new_conv;

    let mut qh_in = vec![0.0; t * kw];
    let mut kh_in = vec![0.0; t * kw];
    let mut vh_in = vec![0.0; t * vw];
    for r in 0..t {
        qh_in[r * kw..(r + 1) * kw].copy_from_slice(&c_out[r * cc..r * cc + kw]);
        kh_in[r * kw..(r + 1) * kw].copy_from_slice(&c_out[r * cc + kw..r * cc + 2 * kw]);
        vh_in[r * vw..(r + 1) * vw].copy_from_slice(&c_out[r * cc + 2 * kw..r * cc + cc]);
    }
    let qn = rmsnorm(&qh_in, &vec![1.0; kd], t * kh, kd, false);
    let kn = rmsnorm(&kh_in, &vec![1.0; kd], t * kh, kd, false);
    let mut y_gdn = vec![0.0; t * vw];
    for r in 0..t {
        for head in 0..vh {
            let khead = head / (vh / kh);
            let qrow: Vec<f64> = (0..kd)
                .map(|i| qn[(r * kh + khead) * kd + i] / (kd as f64).sqrt())
                .collect();
            let krow = &kn[(r * kh + khead) * kd..(r * kh + khead + 1) * kd];
            let vrow = &vh_in[(r * vh + head) * vd..(r * vh + head + 1) * vd];
            let sp_arg = a[r * vh + head] + w["text/layers/0/gdn/dt_bias"][head];
            let sp = if sp_arg > 20.0 {
                sp_arg
            } else {
                sp_arg.exp().ln_1p()
            };
            let decay = (-w["text/layers/0/gdn/a_log"][head].exp() * sp).exp();
            let beta = 1.0 / (1.0 + (-b[r * vh + head]).exp());
            let sb = head * kd * vd;
            for j in 0..vd {
                let mut vhat = 0.0;
                for (i, &kv) in krow.iter().enumerate() {
                    st.gdn[sb + i * vd + j] *= decay;
                    vhat += st.gdn[sb + i * vd + j] * kv;
                }
                let delta = beta * (vrow[j] - vhat);
                let mut o = 0.0;
                for (i, (&kv, &qv)) in krow.iter().zip(&qrow).enumerate() {
                    st.gdn[sb + i * vd + j] += kv * delta;
                    o += st.gdn[sb + i * vd + j] * qv;
                }
                y_gdn[(r * vh + head) * vd + j] = o;
            }
        }
    }
    let y_norm = rmsnorm(&y_gdn, &w["text/layers/0/gdn/norm"], t * vh, vd, false);
    let y_gated: Vec<f64> = y_norm
        .iter()
        .zip(&z)
        .map(|(&y, &zv)| y * (zv / (1.0 + (-zv).exp())))
        .collect();
    let g_out = matmul(&y_gated, &w["text/layers/0/gdn/output"], t, h, vw);
    for (hi, &gi) in hid.iter_mut().zip(&g_out) {
        *hi += gi;
    }
    let pn0 = rmsnorm(&hid, &w["text/layers/0/post_attention_norm"], t, h, true);
    let ffn0 = ffn_oracle(w, 0, &pn0, t, h, is_moe);
    for (hi, &fi) in hid.iter_mut().zip(&ffn0) {
        *hi += fi;
    }

    // Layer 1: FullAttention + LoRA + Ablate
    let xn1 = rmsnorm(&hid, &w["text/layers/1/input_norm"], t, h, true);
    let (nh, nkv, hd, rd) = (4usize, 2usize, 8usize, 4usize);
    let (mut q1, mut k1, gate1, v1) = (
        matmul(&xn1, &w["text/layers/1/attention/query"], t, nh * hd, h),
        matmul(&xn1, &w["text/layers/1/attention/key"], t, nkv * hd, h),
        matmul(&xn1, &w["text/layers/1/attention/gate"], t, nh * hd, h),
        matmul(&xn1, &w["text/layers/1/attention/value"], t, nkv * hd, h),
    );
    q1 = rmsnorm(
        &q1,
        &w["text/layers/1/attention/query_norm"],
        t * nh,
        hd,
        true,
    );
    k1 = rmsnorm(
        &k1,
        &w["text/layers/1/attention/key_norm"],
        t * nkv,
        hd,
        true,
    );
    let pos: Vec<usize> = (st.past..st.past + t).collect();
    rope_1d(&mut q1, &pos, nh, hd, rd, 10_000.0);
    rope_1d(&mut k1, &pos, nkv, hd, rd, 10_000.0);
    st.k_hist.extend_from_slice(&k1);
    st.v_hist.extend_from_slice(&v1);
    let mut attn = vec![0.0; t * nh * hd];
    for qt in 0..t {
        let max_k = st.past + qt + 1;
        for qh in 0..nh {
            let kvh = qh / (nh / nkv);
            let mut sc = vec![0.0; max_k];
            for (kt, sc_slot) in sc.iter_mut().enumerate() {
                let mut dot = 0.0;
                for d in 0..hd {
                    dot += q1[(qt * nh + qh) * hd + d] * st.k_hist[(kt * nkv + kvh) * hd + d];
                }
                *sc_slot = dot / (hd as f64).sqrt();
            }
            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let inv = 1.0 / ex.iter().sum::<f64>();
            for d in 0..hd {
                let val: f64 = ex
                    .iter()
                    .enumerate()
                    .map(|(kt, &e)| e * inv * st.v_hist[(kt * nkv + kvh) * hd + d])
                    .sum();
                let gv = gate1[(qt * nh + qh) * hd + d];
                attn[(qt * nh + qh) * hd + d] = val / (1.0 + (-gv).exp());
            }
        }
    }
    let mut o1 = matmul(&attn, &w["text/layers/1/attention/output"], t, h, nh * hd);
    if let Some((la, lb, lscale, rank)) = lora {
        let lu = matmul(&attn, la, t, rank, nh * hd);
        let ld = matmul(&lu, lb, t, h, rank);
        for (oi, &di) in o1.iter_mut().zip(&ld) {
            *oi += lscale * di;
        }
    }
    for (hi, &oi) in hid.iter_mut().zip(&o1) {
        *hi += oi;
    }
    if let Some((u, alpha)) = ablate {
        for r in 0..t {
            let dot: f64 = (0..h).map(|c| hid[r * h + c] * u[c]).sum();
            for c in 0..h {
                hid[r * h + c] -= alpha * dot * u[c];
            }
        }
    }
    let pn1 = rmsnorm(&hid, &w["text/layers/1/post_attention_norm"], t, h, true);
    let ffn1 = ffn_oracle(w, 1, &pn1, t, h, is_moe);
    for (hi, &fi) in hid.iter_mut().zip(&ffn1) {
        *hi += fi;
    }
    st.past += t;

    let fnm = rmsnorm(&hid, &w["text/final_norm"], t, h, true);
    matmul(&fnm, &w["text/output_head"], t, v_sz, h)
}

fn ffn_oracle(
    w: &BTreeMap<String, Vec<f64>>,
    l: usize,
    x: &[f64],
    t: usize,
    h: usize,
    is_moe: bool,
) -> Vec<f64> {
    if !is_moe {
        return swiglu(w, &format!("text/layers/{l}/mlp/"), x, t, h, 16);
    }
    let mp = format!("text/layers/{l}/moe/");
    let r_logits = matmul(x, &w[&format!("{mp}router")], t, 4, h);
    let sg_logits = matmul(x, &w[&format!("{mp}shared_score")], t, 1, h);
    let sh_out = swiglu(w, &format!("{mp}shared/"), x, t, h, 8);
    let mut out = vec![0.0; t * h];
    for r in 0..t {
        let row = &r_logits[r * 4..(r + 1) * 4];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = row.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f64 = ex.iter().sum();
        let mut probs: Vec<(usize, f64)> = ex
            .into_iter()
            .enumerate()
            .map(|(i, e)| (i, e / sum))
            .collect();
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let p_sum = probs[0].1 + probs[1].1;
        for &(eid, pr) in &probs[..2] {
            let e_out = swiglu(
                w,
                &format!("{mp}experts/{eid}/"),
                &x[r * h..(r + 1) * h],
                1,
                h,
                8,
            );
            let wt = pr / p_sum;
            for c in 0..h {
                out[r * h + c] += wt * e_out[c];
            }
        }
        let sig = 1.0 / (1.0 + (-sg_logits[r]).exp());
        for c in 0..h {
            out[r * h + c] += sig * sh_out[r * h + c];
        }
    }
    out
}
