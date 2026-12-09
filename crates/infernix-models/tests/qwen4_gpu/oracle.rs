use std::collections::BTreeMap;

use infernix_models::qwen4_ngram::NgramHash;

pub fn matmul(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    (0..m)
        .flat_map(|r| (0..n).map(move |c| (0..k).map(|i| x[r * k + i] * w[c * k + i]).sum::<f64>()))
        .collect()
}

pub fn rmsnorm(x: &[f64], w: &[f64], rows: usize, dim: usize, add_one: bool) -> Vec<f64> {
    let mut out = vec![0.0; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / (dim as f64) + 1e-6).sqrt();
        for d in 0..dim {
            out[r * dim + d] = row[d] * inv * (w[d] + if add_one { 1.0 } else { 0.0 });
        }
    }
    out
}

fn rope_1d(v: &mut [f64], pos: &[usize], heads: usize, hd: usize, rd: usize) {
    let half = rd / 2;
    for (t, &p) in pos.iter().enumerate() {
        for h in 0..heads {
            let b = (t * heads + h) * hd;
            for i in 0..half {
                let (s, c) =
                    ((p as f64) / 10_000.0f64.powf((2 * i) as f64 / (rd as f64))).sin_cos();
                let (x0, x1) = (v[b + i], v[b + half + i]);
                v[b + i] = x0 * c - x1 * s;
                v[b + half + i] = x0 * s + x1 * c;
            }
        }
    }
}

fn swiglu(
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

#[allow(clippy::too_many_arguments)]
fn moe_oracle(
    w: &BTreeMap<String, Vec<f64>>,
    mp: &str,
    x: &[f64],
    t: usize,
    h: usize,
    ir: usize,
    ne: usize,
) -> Vec<f64> {
    let rl = matmul(x, &w[&format!("{mp}router")], t, ne, h);
    let sg = matmul(x, &w[&format!("{mp}shared_score")], t, 1, h);
    let sh = swiglu(w, &format!("{mp}shared/"), x, t, h, ir);
    let mut out = vec![0.0; t * h];
    for r in 0..t {
        let row = &rl[r * ne..(r + 1) * ne];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = row.iter().map(|&v| (v - mx).exp()).collect();
        let s: f64 = ex.iter().sum();
        let scores: Vec<f64> = ex.into_iter().map(|e| e / s).collect();
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        let psum = scores[idx[0]] + scores[idx[1]];
        for &eid in &idx[..2] {
            let eo = swiglu(
                w,
                &format!("{mp}experts/{eid}/"),
                &x[r * h..(r + 1) * h],
                1,
                h,
                ir,
            );
            let wt = scores[eid] / psum;
            for c in 0..h {
                out[r * h + c] += wt * eo[c];
            }
        }
        let s_wt = 1.0 / (1.0 + (-sg[r]).exp());
        for c in 0..h {
            out[r * h + c] += s_wt * sh[r * h + c];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn qwen4_hc_oracle(
    w: &BTreeMap<String, Vec<f64>>,
    prefix: &str,
    streams: &[f64],
    t: usize,
    h: usize,
    s: usize,
    rank: usize,
    has_inject: bool,
) -> (Vec<f64>, Vec<f64>) {
    let sh = s * h;
    let mut rn = vec![0.0; t * sh];
    let nw = &w[&format!("{prefix}norm")];
    for si in 0..s {
        let mut slice = vec![0.0; t * h];
        for r in 0..t {
            slice[r * h..(r + 1) * h]
                .copy_from_slice(&streams[(r * s + si) * h..(r * s + si + 1) * h]);
        }
        let normed = rmsnorm(&slice, &nw[si * h..(si + 1) * h], t, h, true);
        for r in 0..t {
            rn[(r * s + si) * h..(r * s + si + 1) * h].copy_from_slice(&normed[r * h..(r + 1) * h]);
        }
    }
    let z_down = matmul(&rn, &w[&format!("{prefix}down")], t, rank, sh);
    let mix: Vec<f64> = z_down
        .iter()
        .map(|&z| {
            let zv = z / (s as f64);
            zv / (1.0 + (-zv).exp())
        })
        .collect();
    let inj = if has_inject {
        matmul(&rn, &w[&format!("{prefix}inject")], t, s, sh)
            .into_iter()
            .map(|z| 2.0 / (1.0 + (-(z / (s as f64))).exp()))
            .collect()
    } else {
        Vec::new()
    };
    let up = matmul(&mix, &w[&format!("{prefix}up")], t, sh, rank);
    let mut x = vec![0.0; t * h];
    for r in 0..t {
        for d in 0..h {
            let acc: f64 = (0..s)
                .map(|si| {
                    (1.0 / (1.0 + (-up[(r * s + si) * h + d]).exp())) * rn[(r * s + si) * h + d]
                })
                .sum();
            x[r * h + d] = acc / (s as f64);
        }
    }
    (x, inj)
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_oracle_step(
    w: &BTreeMap<String, Vec<f64>>,
    nh: &NgramHash,
    hist_tok: &mut Vec<i32>,
    conv_st: &mut Vec<f64>,
    gdn_st: &mut [f64],
    k_hist: &mut Vec<f64>,
    v_hist: &mut Vec<f64>,
    tokens: &[i32],
    past: usize,
) -> Vec<f64> {
    let (t, h, s, rank, v_sz) = (tokens.len(), 16usize, 2usize, 4usize, 32usize);
    let mut streams: Vec<f64> = tokens
        .iter()
        .flat_map(|&tk| {
            let emb = &w["text/token_embedding"][tk as usize * h..(tk as usize + 1) * h];
            [emb, emb].concat()
        })
        .collect();
    let mut nctx = vec![2i32; 2];
    nctx.extend_from_slice(hist_tok);
    nctx.extend_from_slice(tokens);
    let rids = nh.row_ids(&nctx, t).unwrap();
    let mut ple_e = vec![0.0; t * 8];
    for (ti, ch) in rids.chunks_exact(2).enumerate() {
        ple_e[ti * 8..ti * 8 + 4].copy_from_slice(
            &w["text/layers/0/ple/ngram_table"][ch[0] as usize * 4..(ch[0] as usize + 1) * 4],
        );
        ple_e[ti * 8 + 4..ti * 8 + 8].copy_from_slice(
            &w["text/layers/0/ple/ngram_table"][ch[1] as usize * 4..(ch[1] as usize + 1) * 4],
        );
    }
    let pv = matmul(&ple_e, &w["text/layers/0/ple/value_projection"], t, h, 8);
    for r in 0..t {
        for si in 0..s {
            for d in 0..h {
                streams[(r * s + si) * h + d] += pv[r * h + d];
            }
        }
    }

    // Layer 0: GDN
    let (x0, inj0) = qwen4_hc_oracle(w, "text/layers/0/attn_hc/", &streams, t, h, s, rank, true);
    let (kh, kd, vh, vd, cc) = (2usize, 4usize, 4usize, 4usize, 32usize);
    let (kw, vw) = (kh * kd, vh * vd);
    let (q, k, v, z, a, b) = (
        matmul(&x0, &w["text/layers/0/gdn/query"], t, kw, h),
        matmul(&x0, &w["text/layers/0/gdn/key"], t, kw, h),
        matmul(&x0, &w["text/layers/0/gdn/value"], t, vw, h),
        matmul(&x0, &w["text/layers/0/gdn/z"], t, vw, h),
        matmul(&x0, &w["text/layers/0/gdn/a_projection"], t, vh, h),
        matmul(&x0, &w["text/layers/0/gdn/b_projection"], t, vh, h),
    );
    let mut cin = vec![0.0; t * cc];
    for r in 0..t {
        cin[r * cc..r * cc + kw].copy_from_slice(&q[r * kw..(r + 1) * kw]);
        cin[r * cc + kw..r * cc + 2 * kw].copy_from_slice(&k[r * kw..(r + 1) * kw]);
        cin[r * cc + 2 * kw..r * cc + cc].copy_from_slice(&v[r * vw..(r + 1) * vw]);
    }
    let cw = &w["text/layers/0/gdn/convolution"];
    let mut cout = vec![0.0; t * cc];
    for r in 0..t {
        for c in 0..cc {
            let x_0 = if r >= 3 {
                cin[(r - 3) * cc + c]
            } else {
                conv_st[r * cc + c]
            };
            let x_1 = if r >= 2 {
                cin[(r - 2) * cc + c]
            } else {
                conv_st[(r + 1) * cc + c]
            };
            let x_2 = if r >= 1 {
                cin[(r - 1) * cc + c]
            } else {
                conv_st[(r + 2) * cc + c]
            };
            let s_v = cw[c] * x_0
                + cw[cc + c] * x_1
                + cw[2 * cc + c] * x_2
                + cw[3 * cc + c] * cin[r * cc + c];
            cout[r * cc + c] = s_v / (1.0 + (-s_v).exp());
        }
    }
    let mut new_conv = vec![0.0; 3 * cc];
    for slot in 0..3 {
        let src_t = t as isize - 3 + slot as isize;
        for c in 0..cc {
            new_conv[slot * cc + c] = if src_t >= 0 {
                cin[src_t as usize * cc + c]
            } else {
                conv_st[(src_t + 3) as usize * cc + c]
            };
        }
    }
    *conv_st = new_conv;
    let qn = rmsnorm(
        &(0..t)
            .flat_map(|r| cout[r * cc..r * cc + kw].to_vec())
            .collect::<Vec<_>>(),
        &vec![1.0; kd],
        t * kh,
        kd,
        false,
    );
    let kn = rmsnorm(
        &(0..t)
            .flat_map(|r| cout[r * cc + kw..r * cc + 2 * kw].to_vec())
            .collect::<Vec<_>>(),
        &vec![1.0; kd],
        t * kh,
        kd,
        false,
    );
    let mut yg = vec![0.0; t * vw];
    for r in 0..t {
        for head in 0..vh {
            let khead = head / (vh / kh);
            let qrow: Vec<f64> = (0..kd)
                .map(|i| qn[(r * kh + khead) * kd + i] / (kd as f64).sqrt())
                .collect();
            let krow = &kn[(r * kh + khead) * kd..(r * kh + khead + 1) * kd];
            let vrow = &cout[r * cc + 2 * kw + head * vd..r * cc + 2 * kw + (head + 1) * vd];
            let sp_arg = a[r * vh + head] + w["text/layers/0/gdn/dt_bias"][head];
            let decay = (-w["text/layers/0/gdn/a_log"][head].exp()
                * if sp_arg > 20.0 {
                    sp_arg
                } else {
                    sp_arg.exp().ln_1p()
                })
            .exp();
            let beta = 1.0 / (1.0 + (-b[r * vh + head]).exp());
            for j in 0..vd {
                let mut vh_v = 0.0;
                for i in 0..kd {
                    gdn_st[(head * kd + i) * vd + j] *= decay;
                    vh_v += gdn_st[(head * kd + i) * vd + j] * krow[i];
                }
                let delta = beta * (vrow[j] - vh_v);
                let mut o = 0.0;
                for i in 0..kd {
                    gdn_st[(head * kd + i) * vd + j] += krow[i] * delta;
                    o += gdn_st[(head * kd + i) * vd + j] * qrow[i];
                }
                yg[(r * vh + head) * vd + j] = o;
            }
        }
    }
    let yn = rmsnorm(&yg, &w["text/layers/0/gdn/norm"], t * vh, vd, false);
    let y_gate: Vec<f64> = yn
        .iter()
        .zip(&z)
        .map(|(&y, &zv)| y * (1.0 / (1.0 + (-zv).exp())))
        .collect();
    let y0 = matmul(&y_gate, &w["text/layers/0/gdn/output"], t, h, vw);
    for r in 0..t {
        for si in 0..s {
            for d in 0..h {
                streams[(r * s + si) * h + d] += inj0[r * s + si] * y0[r * h + d];
            }
        }
    }
    let (mx0, mi0) = qwen4_hc_oracle(w, "text/layers/0/mlp_hc/", &streams, t, h, s, rank, true);
    let mo0 = moe_oracle(w, "text/layers/0/moe/", &mx0, t, h, 8, 4);
    for r in 0..t {
        for si in 0..s {
            for d in 0..h {
                streams[(r * s + si) * h + d] += mi0[r * s + si] * mo0[r * h + d];
            }
        }
    }

    // Layer 1: Attention + MoE
    let (x1, inj1) = qwen4_hc_oracle(w, "text/layers/1/attn_hc/", &streams, t, h, s, rank, true);
    let (mut q1, mut k1, g1, v1) = (
        matmul(&x1, &w["text/layers/1/attention/query"], t, 32, h),
        matmul(&x1, &w["text/layers/1/attention/key"], t, 16, h),
        matmul(&x1, &w["text/layers/1/attention/gate"], t, 32, h),
        matmul(&x1, &w["text/layers/1/attention/value"], t, 16, h),
    );
    q1 = rmsnorm(
        &q1,
        &w["text/layers/1/attention/query_norm"],
        t * 4,
        8,
        true,
    );
    k1 = rmsnorm(&k1, &w["text/layers/1/attention/key_norm"], t * 2, 8, true);
    let pos: Vec<usize> = (past..past + t).collect();
    rope_1d(&mut q1, &pos, 4, 8, 4);
    rope_1d(&mut k1, &pos, 2, 8, 4);
    k_hist.extend_from_slice(&k1);
    v_hist.extend_from_slice(&v1);
    let mut attn1 = vec![0.0; t * 32];
    for qt in 0..t {
        let abs_q = past + qt;
        for qh in 0..4usize {
            let kvh = qh / 2;
            let sc: Vec<f64> = (0..=abs_q)
                .map(|kt| {
                    (0..8)
                        .map(|d| q1[(qt * 4 + qh) * 8 + d] * k_hist[(kt * 2 + kvh) * 8 + d])
                        .sum::<f64>()
                        / 8.0f64.sqrt()
                })
                .collect();
            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|&sv| (sv - mx).exp()).collect();
            let inv = 1.0 / ex.iter().sum::<f64>();
            for d in 0..8 {
                let v: f64 = ex
                    .iter()
                    .enumerate()
                    .map(|(kt, &e)| e * inv * v_hist[(kt * 2 + kvh) * 8 + d])
                    .sum();
                let gv = g1[(qt * 4 + qh) * 8 + d];
                attn1[(qt * 4 + qh) * 8 + d] = v / (1.0 + (-gv).exp());
            }
        }
    }
    let y1 = matmul(&attn1, &w["text/layers/1/attention/output"], t, h, 32);
    for r in 0..t {
        for si in 0..s {
            for d in 0..h {
                streams[(r * s + si) * h + d] += inj1[r * s + si] * y1[r * h + d];
            }
        }
    }
    let (mx1, mi1) = qwen4_hc_oracle(w, "text/layers/1/mlp_hc/", &streams, t, h, s, rank, true);
    let mo1 = moe_oracle(w, "text/layers/1/moe/", &mx1, t, h, 8, 4);
    for r in 0..t {
        for si in 0..s {
            for d in 0..h {
                streams[(r * s + si) * h + d] += mi1[r * s + si] * mo1[r * h + d];
            }
        }
    }

    hist_tok.extend_from_slice(tokens);
    let (fx, _) = qwen4_hc_oracle(w, "text/final_mixer/", &streams, t, h, s, rank, false);
    matmul(&fx, &w["text/output_head"], t, v_sz, h)
}
