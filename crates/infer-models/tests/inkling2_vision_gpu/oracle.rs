use std::collections::BTreeMap;

fn matmul(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    (0..m)
        .flat_map(|r| (0..n).map(move |c| (0..k).map(|i| x[r * k + i] * w[c * k + i]).sum::<f64>()))
        .collect()
}

fn rmsnorm(x: &[f64], w: &[f64], rows: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / (dim as f64) + 1e-6).sqrt();
        for d in 0..dim {
            out[r * dim + d] = row[d] * inv * w[d];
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
    cap: f64,
) -> Vec<f64> {
    let mut g = matmul(x, &w[&format!("{p}gate")], t, ir, h);
    let mut u = matmul(x, &w[&format!("{p}up")], t, ir, h);
    for v in &mut g {
        *v = cap * (*v / cap).tanh();
    }
    for v in &mut u {
        *v = cap * (*v / cap).tanh();
    }
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    matmul(&act, &w[&format!("{p}down")], t, h, ir)
}

#[allow(clippy::too_many_arguments)]
fn causal_gqa_sink(
    q: &[f64],
    k_hist: &[f64],
    v_hist: &[f64],
    gate: &[f64],
    sink: &[f64],
    past: usize,
    t: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    win: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; t * nh * hd];
    for qt in 0..t {
        let abs_q = past + qt;
        let min_k = if win > 0 && abs_q + 1 > win {
            abs_q + 1 - win
        } else {
            0
        };
        for qh in 0..nh {
            let kvh = qh / (nh / nkv);
            let sc: Vec<f64> = (min_k..=abs_q)
                .map(|kt| {
                    (0..hd)
                        .map(|d| q[(qt * nh + qh) * hd + d] * k_hist[(kt * nkv + kvh) * hd + d])
                        .sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let mx = sc.iter().copied().fold(sink[qh], f64::max);
            let ex: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let denom = ex.iter().sum::<f64>() + (sink[qh] - mx).exp();
            for d in 0..hd {
                let v: f64 = ex
                    .iter()
                    .enumerate()
                    .map(|(i, &e)| (e / denom) * v_hist[((min_k + i) * nkv + kvh) * hd + d])
                    .sum();
                let gv = gate[(qt * nh + qh) * hd + d];
                out[(qt * nh + qh) * hd + d] = v / (1.0 + (-gv).exp());
            }
        }
    }
    out
}

fn moe_ink_oracle(w: &BTreeMap<String, Vec<f64>>, mp: &str, x: &[f64], t: usize) -> Vec<f64> {
    let (h, ir, ne, rscale, cap) = (32usize, 32usize, 4usize, 1.25, 10.0);
    let rl = matmul(x, &w[&format!("{mp}router")], t, ne, h);
    let bias = &w[&format!("{mp}router_bias")];
    let mut out = vec![0.0; t * h];
    for r in 0..t {
        let scores: Vec<f64> = rl[r * ne..(r + 1) * ne]
            .iter()
            .map(|&v| 1.0 / (1.0 + (-v).exp()))
            .collect();
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| {
            (scores[b] + bias[b])
                .partial_cmp(&(scores[a] + bias[a]))
                .unwrap()
        });
        let psum = scores[idx[0]] + scores[idx[1]];
        for &eid in &idx[..2] {
            let eo = swiglu(
                w,
                &format!("{mp}experts/{eid}/"),
                &x[r * h..(r + 1) * h],
                1,
                h,
                ir,
                cap,
            );
            let wt = (scores[eid] / psum) * rscale;
            for c in 0..h {
                out[r * h + c] += wt * eo[c];
            }
        }
    }
    out
}

pub fn ink_step(
    w: &BTreeMap<String, Vec<f64>>,
    kh_v: &mut [Vec<f64>],
    vh_v: &mut [Vec<f64>],
    tokens: &[i32],
    past: usize,
) -> Vec<f64> {
    let t = tokens.len();
    let mut c: Vec<f64> = tokens
        .iter()
        .flat_map(|&tk| {
            w["text/token_embedding"][tk as usize * 32..(tk as usize + 1) * 32]
                .iter()
                .copied()
        })
        .collect();
    let mut blks = vec![c.clone()];
    let mut prev_pass = vec![0.0; t * 32];
    let vmap = [(0usize, 0u32), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)];
    for (vi, &(li, pass)) in vmap.iter().enumerate() {
        let lp = format!("text/layers/{li}/");
        let bmix = |stack: &[Vec<f64>], cur_s: &[f64], qname: &str| -> Vec<f64> {
            let mut all = stack.to_vec();
            all.push(cur_s.to_vec());
            let q = &w[qname];
            (0..t)
                .flat_map(|tok| {
                    let sc: Vec<f64> = all
                        .iter()
                        .map(|b| {
                            let sl = &b[tok * 32..(tok + 1) * 32];
                            let inv =
                                1.0 / (sl.iter().map(|v| v * v).sum::<f64>() / 32.0 + 1e-6).sqrt();
                            sl.iter().zip(q).map(|(&x, &qv)| x * inv * qv).sum::<f64>()
                        })
                        .collect();
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
                    let se: f64 = ex.iter().sum();
                    (0..32)
                        .map(|d| {
                            ex.iter()
                                .enumerate()
                                .map(|(bi, &e)| (e / se) * all[bi][tok * 32 + d])
                                .sum()
                        })
                        .collect::<Vec<f64>>()
                })
                .collect()
        };
        let xa = if li > 0 {
            bmix(&blks, &c, &format!("{lp}attention_mix_query"))
        } else {
            c.clone()
        };
        let xn = rmsnorm(&xa, &w[&format!("{lp}attention_norm")], t, 32);
        let (mut q, mut k, g, v_v) = (
            matmul(&xn, &w[&format!("{lp}attention/query")], t, 32, 32),
            matmul(&xn, &w[&format!("{lp}attention/key")], t, 16, 32),
            matmul(&xn, &w[&format!("{lp}attention/gate")], t, 32, 32),
            matmul(&xn, &w[&format!("{lp}attention/value")], t, 16, 32),
        );
        let pos: Vec<usize> = (past..past + t).collect();
        rope_1d(&mut q, &pos, 4, 8, 8);
        rope_1d(&mut k, &pos, 2, 8, 8);
        kh_v[vi].extend_from_slice(&k);
        vh_v[vi].extend_from_slice(&v_v);
        let ao = causal_gqa_sink(
            &q,
            &kh_v[vi],
            &vh_v[vi],
            &g,
            &w[&format!("{lp}attention/sink")],
            past,
            t,
            4,
            2,
            8,
            if li < 2 { 4 } else { 0 },
        );
        let aproj = matmul(&ao, &w[&format!("{lp}attention/output")], t, 32, 32);
        for (ci, &ai) in c.iter_mut().zip(&aproj) {
            *ci += ai;
        }
        let mut xm = bmix(&blks, &c, &format!("{lp}mlp_mix_query"));
        if pass >= 1 && (li == 1 || li == 2) {
            let xmn = rmsnorm(&xm, &vec![1.0; 32], t, 32);
            let pn = rmsnorm(&prev_pass, &vec![1.0; 32], t, 32);
            let cat: Vec<f64> = (0..t)
                .flat_map(|r| [&xmn[r * 32..(r + 1) * 32], &pn[r * 32..(r + 1) * 32]].concat())
                .collect();
            let z = matmul(&cat, &w[&format!("{lp}messages/mlp/down")], t, 4, 64);
            let fb = matmul(&z, &w[&format!("{lp}messages/mlp/forget")], t, 32, 4);
            let gb = matmul(&z, &w[&format!("{lp}messages/mlp/gain")], t, 32, 4);
            xm = (0..t * 32)
                .map(|i| (1.0 - fb[i].tanh()) * xm[i] + gb[i].tanh() * prev_pass[i])
                .collect();
        }
        let mn = rmsnorm(&xm, &w[&format!("{lp}mlp_norm")], t, 32);
        let mo = moe_ink_oracle(w, &format!("{lp}moe/"), &mn, t);
        for (ci, &mi) in c.iter_mut().zip(&mo) {
            *ci += mi;
        }
        if (vi + 1).is_multiple_of(2) && vi + 1 < 6 {
            blks.push(c.clone());
        }
        if li == 2 {
            prev_pass = c.clone();
        }
    }
    let fnm = rmsnorm(&c, &w["text/final_norm"], t, 32);
    matmul(&fnm, &w["text/output_head"], t, 32, 32)
        .into_iter()
        .map(|v| 30.0 * (v / 30.0).tanh())
        .collect()
}
