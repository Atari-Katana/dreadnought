//! Independent pure-Rust FP64 CPU reference primitives for drafter verification.

use crate::fixtures::{EPS, H, HD, IR, NH, NKV, Tb, V, add_in, argmax};

pub fn rms(x: &[f64], w: &[f64], off: bool) -> Vec<f64> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64) + EPS).sqrt();
    x.iter()
        .zip(w)
        .map(|(a, b)| a * inv * (b + if off { 1.0 } else { 0.0 }))
        .collect()
}

pub fn rms_heads(v: &mut [f64], w: &[f64], nh: usize, off: bool) {
    for h in 0..nh {
        let normed = rms(&v[h * HD..(h + 1) * HD], w, off);
        v[h * HD..(h + 1) * HD].copy_from_slice(&normed);
    }
}

pub fn mv(w: &[f64], x: &[f64], r: usize, c: usize) -> Vec<f64> {
    (0..r)
        .map(|i| {
            w[i * c..(i + 1) * c]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

pub fn swiglu(tb: &Tb, p: &str, x: &[f64]) -> Vec<f64> {
    let (gp, up) = (
        mv(tb.w(&format!("{p}/gate")), x, IR, H),
        mv(tb.w(&format!("{p}/up")), x, IR, H),
    );
    let m: Vec<f64> = gp
        .iter()
        .zip(up)
        .map(|(a, b)| (a / (1.0 + (-a).exp())) * b)
        .collect();
    mv(tb.w(&format!("{p}/down")), &m, H, IR)
}

pub fn rope(v: &mut [f64], nh: usize, pos: usize) {
    for h in 0..nh {
        let sl = &mut v[h * HD..(h + 1) * HD];
        for i in 0..HD / 2 {
            let (s, c) =
                ((pos as f64) * 10_000.0f64.powf(-((2 * i) as f64) / (HD as f64))).sin_cos();
            let (a, b) = (sl[i], sl[i + HD / 2]);
            (sl[i], sl[i + HD / 2]) = (a * c - b * s, b * c + a * s);
        }
    }
}

pub fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn attend(q: &[f64], ks: &[Vec<f64>], vs: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; NH * HD];
    for h in 0..NH {
        let (qh, kh) = (&q[h * HD..(h + 1) * HD], h / (NH / NKV));
        let sc: Vec<f64> = ks
            .iter()
            .map(|k| {
                qh.iter()
                    .zip(&k[kh * HD..(kh + 1) * HD])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    / (HD as f64).sqrt()
            })
            .collect();
        let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let sum: f64 = ex.iter().sum();
        for (t, w) in ex.iter().enumerate() {
            for d in 0..HD {
                out[h * HD + d] += (w / sum) * vs[t][kh * HD + d];
            }
        }
    }
    out
}

fn conv_step(w_k: &[f64], kp: &[f64], x: &[Vec<f64>], i: usize) -> Vec<f64> {
    let dw = mv(kp, &x[i], 16, H);
    (0..H)
        .map(|d| {
            x[i][d] * (w_k[d] + dw[d / 4])
                + if i > 0 {
                    x[i - 1][d] * (w_k[H + d] + dw[4 + d / 4])
                } else {
                    0.0
                }
        })
        .collect()
}

fn conv_fin(w_k: &[f64], kp: &[f64], x: &[Vec<f64>], res: &mut [Vec<f64>]) {
    for i in 0..res.len() {
        let dw = mv(kp, &x[i], 16, H);
        for d in 0..H {
            res[i][d] += x[i][d] * (w_k[2 * H + d] + dw[8 + d / 4])
                + if i > 0 {
                    x[i - 1][d] * (w_k[3 * H + d] + dw[12 + d / 4])
                } else {
                    0.0
                };
        }
    }
}

fn ingest_std_ctx(
    tb: &Tb,
    c: &str,
    taps: &[Vec<f64>],
    ks: &mut Vec<Vec<f64>>,
    vs: &mut Vec<Vec<f64>>,
) {
    for (pos, row) in taps.iter().enumerate() {
        let cb = rms(
            &mv(tb.wl(c, "feature_projection"), row, H, 2 * H),
            tb.wl(c, "context_norm"),
            false,
        );
        let mut k = rms(
            &mv(tb.wl(c, "layers/0/attention/context_key"), &cb, NKV * HD, H),
            tb.wl(c, "layers/0/attention/key_norm"),
            false,
        );
        rope(&mut k, NKV, pos);
        ks.push(k);
        vs.push(mv(
            tb.wl(c, "layers/0/attention/context_value"),
            &cb,
            NKV * HD,
            H,
        ));
    }
}

fn blk_kv(
    tb: &Tb,
    c: &str,
    ins: &[Vec<f64>],
    ks: &mut Vec<Vec<f64>>,
    vs: &mut Vec<Vec<f64>>,
    base: usize,
) {
    for (i, x) in ins.iter().enumerate() {
        let mut k = rms(
            &mv(tb.wl(c, "layers/0/attention/key"), x, NKV * HD, H),
            tb.wl(c, "layers/0/attention/key_norm"),
            false,
        );
        rope(&mut k, NKV, base + i);
        ks.push(k);
        vs.push(mv(tb.wl(c, "layers/0/attention/value"), x, NKV * HD, H));
    }
}

fn blk_q(tb: &Tb, c: &str, x: &[f64], pos: usize, ks: &[Vec<f64>], vs: &[Vec<f64>]) -> Vec<f64> {
    let mut q = mv(tb.wl(c, "layers/0/attention/query"), x, NH * HD, H);
    rms_heads(&mut q, tb.wl(c, "layers/0/attention/query_norm"), NH, false);
    rope(&mut q, NH, pos);
    mv(
        tb.wl(c, "layers/0/attention/output"),
        &attend(&q, ks, vs),
        H,
        NH * HD,
    )
}

fn blk_step(
    tb: &Tb,
    c: &str,
    r: &mut [f64],
    x: &[f64],
    pos: usize,
    kv: (&[Vec<f64>], &[Vec<f64>]),
) {
    add_in(r, &blk_q(tb, c, x, pos, kv.0, kv.1));
    let mn = rms(r, tb.wl(c, "layers/0/post_attention_norm"), false);
    add_in(r, &swiglu(tb, &format!("{c}/layers/0/mlp"), &mn));
}

fn topk6(bl: &[f64], i: usize) -> Vec<(usize, f64)> {
    let mut pairs: Vec<(usize, f64)> = bl[i * V..(i + 1) * V].iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(6);
    pairs
}

fn softmax2(w: &[f64]) -> [f64; 2] {
    let mx = w[0].max(w[1]);
    let (e0, e1) = ((w[0] - mx).exp(), (w[1] - mx).exp());
    [e0 / (e0 + e1), e1 / (e0 + e1)]
}

pub fn run_dflash2_ref(tb: &Tb, taps: &[Vec<f64>]) -> (Vec<f64>, Vec<i32>, Vec<f64>) {
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    ingest_std_ctx(tb, "dflash2", taps, &mut ks, &mut vs);
    let mut res: Vec<Vec<f64>> = [7, 0, 0]
        .iter()
        .map(|&id| tb.w("text/token_embedding")[id * H..(id + 1) * H].to_vec())
        .collect();
    let n1: Vec<Vec<f64>> = res
        .iter()
        .map(|r| rms(r, tb.w("dflash2/layers/0/input_norm"), false))
        .collect();
    let a_in: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            conv_step(
                tb.w("dflash2/layers/0/attention_conv/base_kernel"),
                tb.w("dflash2/layers/0/attention_conv/kernel_projection"),
                &n1,
                i,
            )
        })
        .collect();
    blk_kv(tb, "dflash2", &a_in, &mut ks, &mut vs, 2);
    let ao: Vec<Vec<f64>> = (0..3)
        .map(|i| blk_q(tb, "dflash2", &a_in[i], 2 + i, &ks, &vs))
        .collect();
    conv_fin(
        tb.w("dflash2/layers/0/attention_conv/base_kernel"),
        tb.w("dflash2/layers/0/attention_conv/kernel_projection"),
        &ao,
        &mut res,
    );
    let n2: Vec<Vec<f64>> = res
        .iter()
        .map(|r| rms(r, tb.w("dflash2/layers/0/post_attention_norm"), false))
        .collect();
    let m_in: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            conv_step(
                tb.w("dflash2/layers/0/mlp_conv/base_kernel"),
                tb.w("dflash2/layers/0/mlp_conv/kernel_projection"),
                &n2,
                i,
            )
        })
        .collect();
    let mo: Vec<Vec<f64>> = m_in
        .iter()
        .map(|x| swiglu(tb, "dflash2/layers/0/mlp", x))
        .collect();
    conv_fin(
        tb.w("dflash2/layers/0/mlp_conv/base_kernel"),
        tb.w("dflash2/layers/0/mlp_conv/kernel_projection"),
        &mo,
        &mut res,
    );
    let h_out: Vec<Vec<f64>> = (1..3)
        .map(|i| rms(&res[i], tb.w("dflash2/final_norm"), false))
        .collect();
    let bl: Vec<f64> = h_out
        .iter()
        .flat_map(|h| mv(tb.w("text/output_head"), h, V, H))
        .collect();
    let (mut pred, mut ref_edges, mut ref_toks) = (7i32, Vec::new(), Vec::new());
    for (i, ho) in h_out.iter().enumerate().take(2) {
        let (ph, pc, sc) = (
            mv(
                tb.w("dflash2/candidate_selector/hidden_projection"),
                ho,
                8,
                H,
            ),
            &tb.w("dflash2/candidate_selector/predecessor_codebook")[(pred as usize) * 8..],
            tb.w("dflash2/candidate_selector/successor_codebook"),
        );
        let mut best = (0i32, f64::NEG_INFINITY);
        for (cid, cval) in topk6(&bl, i) {
            let s = cval + (0..8).map(|r| pc[r] * ph[r] * sc[cid * 8 + r]).sum::<f64>();
            ref_edges.push(s);
            if s > best.1 {
                best = (cid as i32, s);
            }
        }
        pred = best.0;
        ref_toks.push(pred);
    }
    (bl, ref_toks, ref_edges)
}

pub fn run_dspark_ref(tb: &Tb, taps: &[Vec<f64>]) -> (Vec<f64>, Vec<i32>) {
    let fw = tb.w("dspark/feature_weights");
    let mix = |row: &[f64], w: [f64; 2], nrm: &[f64]| {
        rms(
            &(0..H)
                .map(|d| w[0] * row[d] + w[1] * row[H + d])
                .collect::<Vec<_>>(),
            nrm,
            false,
        )
    };
    let (mut ks, mut vs, mut last_fr) = (Vec::new(), Vec::new(), Vec::new());
    for (pos, row) in taps.iter().enumerate() {
        let w = |k| tb.wl("dspark", k);
        let cb = mix(row, softmax2(&fw[0..2]), w("layers/0/context_norm"));
        let mut k = rms(
            &mv(w("layers/0/attention/context_key"), &cb, NKV * HD, H),
            w("layers/0/attention/context_key_norm"),
            false,
        );
        rope(&mut k, NKV, pos);
        ks.push(k);
        vs.push(mv(w("layers/0/attention/context_value"), &cb, NKV * HD, H));
        last_fr = mix(row, softmax2(&fw[2..4]), w("markov/context_norm"));
    }
    let mut res = [
        tb.w("text/token_embedding")[4 * H..5 * H].to_vec(),
        tb.w("dspark/mask_embedding").to_vec(),
        tb.w("dspark/mask_embedding").to_vec(),
    ];
    let n1: Vec<Vec<f64>> = res
        .iter()
        .map(|r| rms(r, tb.wl("dspark", "layers/0/input_norm"), false))
        .collect();
    blk_kv(tb, "dspark", &n1, &mut ks, &mut vs, 2);
    for (i, r) in res.iter_mut().enumerate() {
        blk_step(tb, "dspark", r, &n1[i], 2 + i, (&ks, &vs));
    }
    let (mut s, mut prev, mut ref_l, mut ref_t) = (vec![0.0; 8], 4i32, Vec::new(), Vec::new());
    for res_row in &res[1..3] {
        let w = |k| tb.wl("dspark", k);
        let f = rms(res_row, w("final_norm"), false);
        let bl = mv(tb.w("text/output_head"), &f, V, H);
        let gi = [
            s.as_slice(),
            &w("markov/embedding")[(prev as usize) * 8..(prev as usize + 1) * 8],
            f.as_slice(),
            last_fr.as_slice(),
        ]
        .concat();
        let u: Vec<f64> = mv(w("markov/projection"), &gi, 24, 16 + 2 * H)
            .into_iter()
            .zip(w("markov/projection_bias"))
            .map(|(a, b)| a + b)
            .collect();
        let mut lb = vec![0.0; 8];
        for r in 0..8 {
            let g = sig(u[r]);
            s[r] = g * s[r] + (1.0 - g) * u[8 + r].tanh();
            lb[r] = u[16 + r].tanh();
        }
        let corr = mv(w("markov/fold"), &lb, V, 8);
        let fin: Vec<f64> = (0..V)
            .map(|j| bl[j] + corr[j] + w("markov/fold_bias")[j])
            .collect();
        prev = argmax(&fin);
        ref_t.push(prev);
        ref_l.extend(fin);
    }
    (ref_l, ref_t)
}

pub fn run_dspine_ref(tb: &Tb, taps: &[Vec<f64>]) -> (Vec<f64>, Vec<i32>, Vec<f64>) {
    run_dspine_ref_cfg(tb, taps, 4, 0, 2)
}

pub fn run_dspine_ref_cfg(
    tb: &Tb,
    taps: &[Vec<f64>],
    rank: usize,
    win: usize,
    ctx_len: usize,
) -> (Vec<f64>, Vec<i32>, Vec<f64>) {
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    ingest_std_ctx(tb, "dspine", taps, &mut ks, &mut vs);
    let mut res: Vec<Vec<f64>> = [6, 0, 0]
        .iter()
        .map(|&id| tb.w("text/token_embedding")[id * H..(id + 1) * H].to_vec())
        .collect();
    let n1: Vec<Vec<f64>> = res
        .iter()
        .map(|r| rms(r, tb.w("dspine/layers/0/input_norm"), false))
        .collect();
    blk_kv(tb, "dspine", &n1, &mut ks, &mut vs, ctx_len);
    let (mut pk_l, mut mg_l, mut rms_v, mut den_v, mut hn_l) = (
        Vec::<Vec<f64>>::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (st_t, gb) = (
        tb.w("dspine/bridge/sender_table"),
        tb.w("dspine/bridge/gate_bias"),
    );
    for (i, r) in res.iter_mut().enumerate() {
        let cb = if win > 0 {
            (ctx_len + i + 1).saturating_sub(win)
        } else {
            0
        };
        blk_step(
            tb,
            "dspine",
            r,
            &n1[i],
            ctx_len + i,
            (&ks[cb..ctx_len + i + 1], &vs[cb..ctx_len + i + 1]),
        );
        let rm = (r.iter().map(|x| x * x).sum::<f64>() / H as f64)
            .max(f64::from(f32::MIN_POSITIVE))
            .sqrt();
        let bn: Vec<f64> = r.iter().map(|x| x / rm).collect();
        let pr = mv(tb.w("dspine/bridge/layers/0/read"), &bn, 8, H);
        let cn = (pr.iter().map(|x| x * x).sum::<f64>() + EPS).sqrt();
        let cd: Vec<f64> = pr.iter().map(|x| 8.0f64.sqrt() * x / cn).collect();
        let pk = mv(tb.w("dspine/bridge/projection"), &cd, 3 * rank, 8);
        let mg: Vec<f64> = if i == 0 {
            vec![0.0; rank]
        } else {
            let (s_sl, v_sl) = if i == 1 {
                (
                    &st_t[6 * 2 * rank..6 * 2 * rank + rank],
                    &st_t[6 * 2 * rank + rank..6 * 2 * rank + 2 * rank],
                )
            } else {
                (&pk_l[1][rank..2 * rank], &pk_l[1][2 * rank..3 * rank])
            };
            (0..rank)
                .map(|k| sig(pk[k] + s_sl[k] + gb[k]) * v_sl[k])
                .collect()
        };
        let bw_d: Vec<f64> = mv(tb.w("dspine/bridge/layers/0/write"), &mg, H, rank)
            .into_iter()
            .map(|x| rm * x)
            .collect();
        add_in(r, &bw_d);
        den_v.push((r.iter().map(|x| x * x).sum::<f64>() / H as f64 + EPS).sqrt());
        hn_l.push(rms(r, tb.w("dspine/final_norm"), false));
        pk_l.push(pk);
        mg_l.push(mg);
        rms_v.push(rm);
    }
    let bl: Vec<f64> = hn_l[1..3]
        .iter()
        .flat_map(|h| mv(tb.w("text/output_head"), h, V, H))
        .collect();
    let (mut snd, mut ref_edges, mut ref_toks) = (6i32, Vec::new(), Vec::new());
    let (hw, fnm, ohd) = (
        tb.w("dspine/bridge/head_write"),
        tb.w("dspine/final_norm"),
        tb.w("text/output_head"),
    );
    let tg: Vec<f64> = (0..rank)
        .flat_map(|k| {
            mv(
                ohd,
                &(0..H).map(|d| hw[k * H + d] * fnm[d]).collect::<Vec<_>>(),
                V,
                H,
            )
        })
        .collect();
    for i in 0..2 {
        let n = i + 1;
        let mut best = (0i32, f64::NEG_INFINITY);
        for (cid, cval) in topk6(&bl, i) {
            let off = (snd as usize) * (2 * rank);
            let mut df = 0.0;
            for k in 0..rank {
                let mt = sig(pk_l[n][k] + st_t[off + k] + gb[k]) * st_t[off + rank + k];
                df += (mt - mg_l[n][k]) * tg[k * V + cid];
            }
            let edge = den_v[n] * cval + rms_v[n] * df;
            ref_edges.push(edge);
            if edge > best.1 {
                best = (cid as i32, edge);
            }
        }
        snd = best.0;
        ref_toks.push(snd);
    }
    (bl, ref_toks, ref_edges)
}
