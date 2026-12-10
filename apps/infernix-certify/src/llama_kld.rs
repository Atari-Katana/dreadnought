//! llama.cpp KL-divergence measurement (`tools/perplexity/perplexity.cpp` b10221),
//! `_logits_` binary base reader/writer, BF16/softcap rounding, and summary formatting.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde_json::{Value, json};

const MAGIC: [u8; 8] = *b"_logits_";
const ROW_HDR: usize = 4;
pub const K_OBSERVED_TOKENS: usize = 256;

fn ensure(ok: bool, msg: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(msg.to_owned()) }
}

fn mstr<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<T, String> {
    r.map_err(|e| e.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseHeader {
    pub context: u32,
    pub vocab: i32,
    pub chunks: i32,
    pub tokens: Vec<i32>,
}

impl BaseHeader {
    pub fn first_row(&self) -> u32 {
        self.context / 2
    }
    pub fn rows_per_chunk(&self) -> u32 {
        self.context - 1 - self.context / 2
    }
    pub fn row_words(&self) -> usize {
        2 * (self.vocab as usize).div_ceil(2) + ROW_HDR
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodedRow {
    pub scale: f32,
    pub min_log_prob: f32,
    pub codes: Vec<u16>,
}

impl EncodedRow {
    pub fn to_words(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(ROW_HDR + self.codes.len());
        for b in [self.scale.to_ne_bytes(), self.min_log_prob.to_ne_bytes()] {
            out.push(u16::from_ne_bytes([b[0], b[1]]));
            out.push(u16::from_ne_bytes([b[2], b[3]]));
        }
        out.extend_from_slice(&self.codes);
        out
    }
}

fn f32_at(r: &[u16]) -> f32 {
    let (a, b) = (r[0].to_ne_bytes(), r[1].to_ne_bytes());
    f32::from_ne_bytes([a[0], a[1], b[0], b[1]])
}
pub fn row_scale(r: &[u16]) -> f32 {
    f32_at(&r[0..2])
}
pub fn row_min_log_prob(r: &[u16]) -> f32 {
    f32_at(&r[2..4])
}
pub fn row_log_prob(r: &[u16], tok: i32) -> f32 {
    row_scale(r) * (r[ROW_HDR + tok as usize] as f32) + row_min_log_prob(r)
}

fn check_row(r: &[u16], vocab: usize) -> Result<(), String> {
    let exp = 2 * vocab.div_ceil(2) + ROW_HDR;
    ensure(r.len() == exp, &format!("row words {} != {exp}", r.len()))
}

fn max_and_lse(logits: &[f32]) -> (usize, f32, f32) {
    let (mut imax, mut max_l) = (0usize, logits[0]);
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > max_l {
            (imax, max_l) = (i, v);
        }
    }
    let lse = logits
        .iter()
        .map(|&v| f64::from((v - max_l).exp()))
        .sum::<f64>()
        .ln() as f32;
    (imax, max_l, lse)
}

pub fn encode_row(logits: &[f32]) -> Result<EncodedRow, String> {
    ensure(!logits.is_empty(), "empty logits")?;
    let (_, max_l, lse) = max_and_lse(logits);
    let min_l = logits
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
        .max(max_l - 16.0);
    let scale = (max_l - min_l) / 65535.0_f32;
    let mut codes = vec![0u16; 2 * logits.len().div_ceil(2)];
    if scale != 0.0 {
        let inv = 1.0_f32 / scale;
        for (i, &v) in logits.iter().enumerate() {
            if v > min_l {
                let bits = (inv * (v - min_l) + 12_582_912.0_f32).to_bits() as i32;
                codes[i] = ((bits & 0x007f_ffff) - 0x0040_0000).clamp(0, 65535) as u16;
            }
        }
    }
    Ok(EncodedRow {
        scale,
        min_log_prob: min_l - max_l - lse,
        codes,
    })
}

pub fn round_to_bf16(values: &mut [f32]) {
    for v in values {
        let b = v.to_bits();
        let r = ((b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1)) >> 16) << 16;
        *v = if v.is_nan() {
            f32::from_bits(0x7FC0_0000)
        } else {
            f32::from_bits(r)
        };
    }
}

pub fn round_to_bf16_under_softcap(values: &mut [f32], cap: f64) {
    for v in values {
        if !v.is_finite() || f64::from(*v).abs() >= cap {
            continue;
        }
        let exact = cap * (f64::from(*v) / cap).atanh();
        let mut sum = exact as f32;
        let bits = sum.to_bits();
        if (bits & 0xFFFF) == 0x8000 && f64::from(sum) != exact {
            let delta = if exact.abs() > f64::from(sum).abs() {
                1
            } else {
                u32::MAX
            };
            sum = f32::from_bits(bits.wrapping_add(delta));
        }
        round_to_bf16(std::slice::from_mut(&mut sum));
        *v = (cap * (f64::from(sum) / cap).tanh()) as f32;
    }
}

pub struct BaseWriter {
    out: BufWriter<File>,
    remaining: u64,
}

fn mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b).ok_or_else(|| "size overflow".into())
}

impl BaseWriter {
    pub fn create(path: &Path, h: BaseHeader) -> Result<Self, String> {
        let ctx_i32 = i32::try_from(h.context).map_err(|_| "context overflow")?;
        ensure(h.context >= 2 && h.vocab > 0 && h.chunks > 0, "bad header")?;
        ensure(
            mul(h.chunks as u64, u64::from(h.context))? == h.tokens.len() as u64,
            "bad tokens",
        )?;
        let mut out = BufWriter::new(mstr(File::create(path))?);
        let mut hdr = MAGIC.to_vec();
        for &w in &[ctx_i32, h.vocab, h.chunks] {
            hdr.extend_from_slice(&w.to_ne_bytes());
        }
        hdr.extend(h.tokens.iter().flat_map(|t| t.to_ne_bytes()));
        mstr(out.write_all(&hdr))?;
        Ok(Self {
            out,
            remaining: (h.chunks as u64) * u64::from(h.rows_per_chunk()),
        })
    }
    pub fn write_row(&mut self, logits: &[f32]) -> Result<(), String> {
        ensure(self.remaining > 0, "all rows written")?;
        for w in encode_row(logits)?.to_words() {
            mstr(self.out.write_all(&w.to_ne_bytes()))?;
        }
        self.remaining -= 1;
        Ok(())
    }
    pub fn finish(mut self) -> Result<(), String> {
        ensure(self.remaining == 0, "missing rows")?;
        mstr(self.out.flush())
    }
}

pub struct BaseReader {
    r: BufReader<File>,
    pub header: BaseHeader,
    read_chunks: i32,
}

fn read_n(r: &mut impl Read, n: usize, msg: &str) -> Result<Vec<u8>, String> {
    let mut b = vec![0u8; n];
    r.read_exact(&mut b).map_err(|_| msg.to_owned())?;
    Ok(b)
}

impl BaseReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let sz = mstr(fs::metadata(path))?.len();
        let mut r = BufReader::new(mstr(File::open(path))?);
        let hdr = read_n(&mut r, 20, "not a _logits_ file")?;
        ensure(hdr[..8] == MAGIC, "not a llama.cpp _logits_ file")?;
        let i32_at = |s: &[u8]| i32::from_ne_bytes(s.try_into().unwrap());
        let (c, v, k) = (
            i32_at(&hdr[8..12]),
            i32_at(&hdr[12..16]),
            i32_at(&hdr[16..20]),
        );
        ensure(c >= 2 && v > 0 && k > 0, "invalid header")?;
        let (c_u, v_u, k_u) = (c as u64, v as u64, k as u64);
        let tok_bytes = mul(mul(k_u, c_u)?, 4)?;
        let data = mul(mul(k_u, c_u - 1 - c_u / 2)?, (v_u.div_ceil(2) * 2 + 4) * 2)?;
        let exp = 20u64
            .checked_add(tok_bytes)
            .and_then(|x| x.checked_add(data))
            .ok_or("overflow")?;
        ensure(sz == exp, &format!("size {sz} != {exp}"))?;
        let tok_len = usize::try_from(tok_bytes).map_err(|_| "tokens overflow")?;
        let tok_raw = read_n(&mut r, tok_len, "truncated tokens")?;
        let tokens = tok_raw.chunks_exact(4).map(i32_at).collect();
        let header = BaseHeader {
            context: c as u32,
            vocab: v,
            chunks: k,
            tokens,
        };
        Ok(Self {
            r,
            header,
            read_chunks: 0,
        })
    }
    pub fn next_chunk(&mut self) -> Result<Vec<u16>, String> {
        ensure(self.read_chunks < self.header.chunks, "all chunks read")?;
        let rw2 = (self.header.row_words() * 2) as u64;
        let n = usize::try_from(mul(u64::from(self.header.rows_per_chunk()), rw2)?)
            .map_err(|_| "chunk overflow")?;
        let buf = read_n(&mut self.r, n, "truncated chunk")?;
        self.read_chunks += 1;
        Ok(buf
            .chunks_exact(2)
            .map(|x| u16::from_ne_bytes([x[0], x[1]]))
            .collect())
    }
    pub fn finish(&mut self) -> Result<(), String> {
        let eof = mstr(self.r.read(&mut [0u8; 1]))? == 0;
        ensure(
            self.read_chunks == self.header.chunks && eof,
            "unread chunks or trailing bytes",
        )
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Position {
    pub kld: f64,
    pub p_diff: f32,
    pub same_top: bool,
    pub nll: f32,
    pub nll_base: f32,
    pub kld_top: f64,
}

pub fn base_top(base: &[u16], vocab: i32) -> Result<i32, String> {
    check_row(base, vocab as usize)?;
    Ok((0..vocab)
        .max_by(|&a, &b| {
            row_log_prob(base, a)
                .total_cmp(&row_log_prob(base, b))
                .then_with(|| b.cmp(&a))
        })
        .unwrap_or(0))
}

fn score_row(
    base: &[u16],
    vocab: i32,
    target: i32,
    eval_top: i32,
    eval_lp: impl Fn(i32) -> f32,
) -> Result<Position, String> {
    check_row(base, vocab as usize)?;
    ensure(target >= 0 && target < vocab, "target outside vocabulary")?;
    let (mut kld, mut imax_b, mut p_max, mut mass) = (0.0_f64, 0i32, f32::NEG_INFINITY, 0.0_f64);
    for i in 0..vocab {
        let plb = row_log_prob(base, i);
        if plb > p_max {
            (p_max, imax_b) = (plb, i);
        }
        if plb > -16.0_f32 {
            let pb = plb.exp();
            kld += f64::from(pb) * f64::from(plb - eval_lp(i));
            mass += f64::from(pb);
        }
    }
    let take = ((vocab as usize).saturating_sub(1)).min(K_OBSERVED_TOKENS - 1);
    let mut others: Vec<_> = (0..vocab)
        .filter(|&i| i != target)
        .map(|i| (base[ROW_HDR + i as usize], i))
        .collect();
    let cmp = |a: &(u16, i32), b: &(u16, i32)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    if others.len() > take {
        others.select_nth_unstable_by(take, cmp);
        others.truncate(take);
    }
    others.sort_unstable_by(cmp);
    let (mut kld_top, mut obs_b, mut obs) = (0.0_f64, 0.0_f64, 0.0_f64);
    for tok in std::iter::once(target).chain(others.into_iter().map(|(_, id)| id)) {
        let plb = row_log_prob(base, tok);
        if plb > -16.0_f32 {
            let (pb, lp) = (plb.exp(), eval_lp(tok));
            kld_top += f64::from(pb) * f64::from(plb - lp);
            obs_b += f64::from(pb);
            obs += f64::from(lp).exp();
        }
    }
    if mass - obs_b > 0.0 && 1.0 - obs > 0.0 {
        kld_top += (mass - obs_b) * ((mass - obs_b) / (1.0 - obs)).ln();
    }
    let (nll, nll_base) = (-eval_lp(target), -row_log_prob(base, target));
    Ok(Position {
        kld,
        p_diff: (-nll).exp() - (-nll_base).exp(),
        same_top: eval_top == imax_b,
        nll,
        nll_base,
        kld_top,
    })
}

pub fn compare_logits(logits: &[f32], base: &[u16], target: i32) -> Result<Position, String> {
    ensure(!logits.is_empty(), "empty logits")?;
    let (imax, max_l, lse) = max_and_lse(logits);
    score_row(base, logits.len() as i32, target, imax as i32, |t| {
        logits[t as usize] - (max_l + lse)
    })
}

pub fn compare_base_rows(
    base: &[u16],
    eval: &[u16],
    vocab: i32,
    target: i32,
) -> Result<Position, String> {
    check_row(eval, vocab as usize)?;
    score_row(base, vocab, target, base_top(eval, vocab)?, |t| {
        row_log_prob(eval, t)
    })
}

#[derive(Debug, Default, Clone)]
pub struct Summary {
    m: [[f64; 2]; 5],
    nll_nb: f64,
    pub same_top: u64,
    pub count: u64,
    kld: Vec<f32>,
    p_diff: Vec<f32>,
}

fn mean_unc(m: [f64; 2], n: u64) -> (f64, f64) {
    if n < 1 {
        return (0.0, 0.0);
    }
    let (f, nf) = (m[0] / (n as f64), n as f64);
    let v = m[1] / nf - f * f;
    let unc = if n > 10 && v > 0.0 {
        (v / (nf - 1.0)).sqrt()
    } else {
        0.0
    };
    (f, unc)
}
fn pct(v: &[f32], f: f32) -> f32 {
    let p = f.clamp(0.0, 1.0) * ((v.len() - 1) as f32);
    let (i, d) = (p as usize, p - ((p as usize) as f32));
    (1.0 - d) * v[i] + d * v[(i + 1).min(v.len() - 1)]
}
fn med(v: &[f32]) -> f32 {
    let m = v.len() / 2;
    0.5 * (v[m] + v[m - usize::from(v.len().is_multiple_of(2))])
}

impl Summary {
    pub fn add(&mut self, v: &Position) {
        let (nll, nb, pd) = (f64::from(v.nll), f64::from(v.nll_base), f64::from(v.p_diff));
        for (s, x) in self.m.iter_mut().zip([nll, nb, v.kld, pd, pd * pd]) {
            s[0] += x;
            s[1] += x * x;
        }
        self.nll_nb += nll * nb;
        self.count += 1;
        self.same_top += u64::from(v.same_top);
        self.kld.push(v.kld as f32);
        self.p_diff.push(v.p_diff);
    }
    fn stats(&self) -> (Vec<f32>, Vec<f32>, [(f64, f64); 5]) {
        let (mut kld, mut pd) = (self.kld.clone(), self.p_diff.clone());
        kld.sort_by(f32::total_cmp);
        pd.sort_by(f32::total_cmp);
        (kld, pd, self.m.map(|a| mean_unc(a, self.count)))
    }
    pub fn text(&self) -> String {
        if self.count < 100 {
            return String::new();
        }
        let (kld, pd, [lp, lpb, kl, mp, mse]) = self.stats();
        let n = self.count as f64;
        let (pv, pbv) = (lp.0.exp(), lpb.0.exp());
        let (pu, pbu) = (pv * lp.1, pbv * lpb.1);
        let lcov = (self.nll_nb / n - (self.m[0][0] / n) * (self.m[1][0] / n)) / (n - 1.0);
        let (rv, ru, st_p) = (
            lp.0 - lpb.0,
            (lp.1 * lp.1 + lpb.1 * lpb.1 - 2.0 * lcov).sqrt(),
            (self.same_top as f64) / n,
        );
        let (c_r, r_e, r_u, dv, du, k0, k1) = (
            100.0 * lcov / (lp.1 * lpb.1),
            rv.exp(),
            rv.exp() * ru,
            pv - pbv,
            (pu * pu + pbu * pbu - 2.0 * pv * pbv * lcov).sqrt(),
            kl.0,
            kl.1,
        );
        let (m0, m1) = (100.0 * mp.0, 100.0 * mp.1);
        let mut s = format!(
            "====== Perplexity statistics ======\n\
             Mean PPL(Q)                   : {pv:10.6} \u{00B1} {pu:10.6}\n\
             Mean PPL(base)                : {pbv:10.6} \u{00B1} {pbu:10.6}\n\
             Cor(ln(PPL(Q)), ln(PPL(base))): {c_r:6.2}%\n\
             Mean ln(PPL(Q)/PPL(base))     : {rv:10.6} \u{00B1} {ru:10.6}\n\
             Mean PPL(Q)/PPL(base)         : {r_e:10.6} \u{00B1} {r_u:10.6}\n\
             Mean PPL(Q)-PPL(base)         : {dv:10.6} \u{00B1} {du:10.6}\n\n\
             ====== KL divergence statistics ======\nMean    KLD: {k0:10.6} \u{00B1} {k1:10.6}\n",
        );
        let mut dp = format!(
            "\n====== Token probability statistics ======\nMean    \u{0394}p: {m0:6.3} \u{00B1} {m1:5.3} %\n"
        );
        let q = |v: &[f32], p: f32| if p < 0.0 { med(v) } else { pct(v, p) };
        let tbl = [
            1.0, 0.999, 0.99, 0.95, 0.9, 0.75, -1.0, 0.25, 0.1, 0.05, 0.01, 0.001, 0.0,
        ];
        let lbl = "Maximum|99.9%  |99.0%  |95.0%  |90.0%  |75.0%  |Median |25.0%  |10.0%  | 5.0%  | 1.0%  | 0.1%  |Minimum";
        for (i, l) in lbl.split('|').enumerate() {
            if i != 5 && i != 7 {
                let _ = writeln!(s, "{l} KLD: {:10.6}", q(&kld, tbl[i]));
            }
            let dv = 100.0 * f64::from(q(&pd, tbl[i]));
            let _ = writeln!(dp, "{l} \u{0394}p: {dv:6.3}%");
        }
        let (r0, r1, s0, s1) = (
            100.0 * mse.0.sqrt(),
            100.0 * (0.5 / mse.0.sqrt() * mse.1),
            100.0 * st_p,
            100.0 * (st_p * (1.0 - st_p) / (n - 1.0)).sqrt(),
        );
        let _ = writeln!(
            dp,
            "RMS \u{0394}p    : {r0:6.3} \u{00B1} {r1:5.3} %\nSame top p: {s0:6.3} \u{00B1} {s1:5.3} %"
        );
        format!("{s}{dp}")
    }
    pub fn to_json(&self) -> Value {
        if self.count == 0 {
            return json!({ "positions": 0 });
        }
        let (kld, pd, [lp, lpb, kl, _, mse]) = self.stats();
        let clipped: f64 = self.kld.iter().map(|&v| f64::from(v).min(0.1)).sum();
        let kp = |f: f32| pct(&kld, f);
        json!({ "positions": self.count, "mean_ppl": lp.0.exp(), "mean_ppl_base": lpb.0.exp(), "mean_ln_ppl_ratio": lp.0 - lpb.0,
            "mean_kld": kl.0, "mean_kld_unc": kl.1, "median_kld": med(&kld),
            "kld_percentiles": { "99.9": kp(0.999), "99.0": kp(0.990), "95.0": kp(0.950), "90.0": kp(0.900), "10.0": kp(0.100), "5.0": kp(0.050), "1.0": kp(0.010), "0.1": kp(0.001) },
            "max_kld": kld.last().copied().unwrap_or(0.0), "min_kld": kld[0], "clipped_mean_kld": clipped / (self.count as f64),
            "rms_p_diff": mse.0.sqrt(), "median_p_diff": med(&pd), "same_top": self.same_top, "same_top_p": (self.same_top as f64) / (self.count as f64) })
    }
}
