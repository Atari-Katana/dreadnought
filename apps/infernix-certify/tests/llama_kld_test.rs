#[path = "../src/llama_kld.rs"]
mod llama_kld;

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use llama_kld::{
    BaseHeader, BaseReader, BaseWriter, Summary, base_top, compare_base_rows, compare_logits,
    encode_row, round_to_bf16, round_to_bf16_under_softcap, row_log_prob, row_min_log_prob,
    row_scale,
};
use serde_json::Value;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("infernix_certify_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fp64_softmax(logits: &[f32]) -> Vec<f64> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - f64::from(m)).exp())
        .collect();
    let s: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / s).collect()
}

fn synth_logits(vocab: usize, seed: usize) -> Vec<f32> {
    (0..vocab)
        .map(|i| (((i * 17 + seed * 31) % 97) as f32 - 40.0) * 0.15)
        .collect()
}

#[test]
fn logits_binary_roundtrip_and_padding() {
    let dir = temp_dir("roundtrip");
    let path = dir.join("base.logits");
    let header = BaseHeader {
        context: 6,
        vocab: 7, // odd vocab pads to 8 codes + 4 header words = 12 u16 words/row
        chunks: 2,
        tokens: (0..12).map(|i| i % 7).collect(),
    };
    assert_eq!(header.first_row(), 3);
    assert_eq!(header.rows_per_chunk(), 2);
    assert_eq!(header.row_words(), 12);

    let rows: Vec<Vec<f32>> = (0..4).map(|r| synth_logits(7, r + 1)).collect();
    let mut w = BaseWriter::create(&path, header.clone()).unwrap();
    for r in &rows {
        w.write_row(r).unwrap();
    }
    w.finish().unwrap();

    let raw = fs::read(&path).unwrap();
    assert_eq!(&raw[..8], b"_logits_");
    assert_eq!(raw.len(), 20 + 12 * 4 + 4 * 12 * 2);

    let mut rd = BaseReader::open(&path).unwrap();
    assert_eq!(rd.header, header);
    for c in 0..2 {
        let chunk = rd.next_chunk().unwrap();
        assert_eq!(chunk.len(), 2 * 12);
        for k in 0..2 {
            let row_u16 = &chunk[k * 12..(k + 1) * 12];
            let probs = fp64_softmax(&rows[c * 2 + k]);
            for (t, &p) in probs.iter().enumerate() {
                let dec = row_log_prob(row_u16, t as i32);
                if p.ln() > -15.5 {
                    assert!(
                        (f64::from(dec) - p.ln()).abs() < 2e-3,
                        "tok {t}: {dec} vs {}",
                        p.ln()
                    );
                }
            }
            let pos =
                compare_base_rows(row_u16, row_u16, 7, header.tokens[c * 6 + 3 + k + 1]).unwrap();
            assert_eq!(pos.kld, 0.0);
            assert_eq!(pos.kld_top, 0.0);
            assert!(pos.same_top);
            assert_eq!(pos.p_diff, 0.0);
        }
    }
    rd.finish().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reader_rejects_corrupt_truncated_and_overflow_headers() {
    let dir = temp_dir("neg");
    let p = dir.join("bad.logits");

    // 1. Bad magic
    fs::write(&p, [0u8; 24]).unwrap();
    assert!(BaseReader::open(&p).is_err());

    // 2. Overflow header (must not overflow u64 or OOM)
    let mut ov = b"_logits_".to_vec();
    for w in [i32::MAX, i32::MAX, i32::MAX] {
        ov.extend_from_slice(&w.to_ne_bytes());
    }
    fs::write(&p, &ov).unwrap();
    assert!(BaseReader::open(&p).err().unwrap().contains("overflow"));

    // 3. Multi-GB token table header on tiny file (caught by sz == exp before allocating)
    let mut oom = b"_logits_".to_vec();
    for w in [1_000_000i32, 100i32, 1_000i32] {
        oom.extend_from_slice(&w.to_ne_bytes());
    }
    fs::write(&p, &oom).unwrap();
    assert!(BaseReader::open(&p).err().unwrap().contains("size 20 !="));

    // 4. Truncated & trailing-byte files
    let valid = dir.join("ok.logits");
    let hdr = BaseHeader {
        context: 4,
        vocab: 4,
        chunks: 1,
        tokens: vec![0, 1, 2, 3],
    };
    let mut bw = BaseWriter::create(&valid, hdr).unwrap();
    bw.write_row(&[0.1, 0.2, 0.3, 0.4]).unwrap();
    bw.finish().unwrap();
    let bytes = fs::read(&valid).unwrap();
    fs::write(&p, &bytes[..bytes.len() - 1]).unwrap();
    assert!(BaseReader::open(&p).is_err());
    let mut extra = bytes;
    extra.push(0);
    fs::write(&p, &extra).unwrap();
    assert!(BaseReader::open(&p).is_err());

    // 5. BaseWriter rejects context > i32::MAX and CLI rejects --threads 0
    let bad_hdr = BaseHeader {
        context: u32::MAX,
        vocab: 4,
        chunks: 1,
        tokens: vec![],
    };
    assert!(BaseWriter::create(&p, bad_hdr).is_err());
    let st = Command::new(env!("CARGO_BIN_EXE_infernix-certify"))
        .args([
            "llama-compare",
            "--llama-base",
            "a",
            "--logits",
            "b",
            "--out",
            "c",
            "--threads",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!st.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bf16_ties_to_even_and_softcap() {
    // 1.0f32 = 0x3F80_0000. Halfway to 0x3F81_0000 is 0x3F80_8000 (even mantissa -> 0x3F80_0000)
    // Next halfway: 0x3F81_8000 (odd mantissa -> rounds up to 0x3F82_0000)
    let mut vals = [
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
        f32::from_bits(0x3F80_8001),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    round_to_bf16(&mut vals);
    assert_eq!(vals[0].to_bits(), 0x3F80_0000);
    assert_eq!(vals[1].to_bits(), 0x3F82_0000);
    assert_eq!(vals[2].to_bits(), 0x3F81_0000);
    assert!(vals[3].is_nan());
    assert_eq!(vals[4], f32::INFINITY);
    assert_eq!(vals[5], f32::NEG_INFINITY);

    let cap = 30.0_f64;
    let raw_pre = 12.345_67_f32;
    let mut expected_pre = raw_pre;
    round_to_bf16(std::slice::from_mut(&mut expected_pre));
    let expected = (cap * (f64::from(expected_pre) / cap).tanh()) as f32;

    let mut sc = [
        (cap * (f64::from(raw_pre) / cap).tanh()) as f32,
        30.0,
        -35.0,
        f32::NAN,
    ];
    round_to_bf16_under_softcap(&mut sc, cap);
    assert!((sc[0] - expected).abs() < 1e-5, "{} vs {expected}", sc[0]);
    assert_eq!(sc[1], 30.0);
    assert_eq!(sc[2], -35.0);
    assert!(sc[3].is_nan());
}

#[test]
fn kld_and_top_match_fp64_oracle() {
    let vocab = 300; // > K_OBSERVED_TOKENS (256) to exercise tail mass term
    let base_logits = synth_logits(vocab, 3);
    let eval_logits: Vec<f32> = base_logits
        .iter()
        .enumerate()
        .map(|(i, &v)| v + ((i % 7) as f32 - 3.0) * 0.08)
        .collect();
    let enc = encode_row(&base_logits).unwrap().to_words();
    let target = 5i32;
    let pos = compare_logits(&eval_logits, &enc, target).unwrap();

    let (scale, min_lp) = (row_scale(&enc), row_min_log_prob(&enc));
    assert!(
        (scale
            - f32::from_ne_bytes(
                enc[0..2]
                    .iter()
                    .flat_map(|w| w.to_ne_bytes())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            ))
        .abs()
            == 0.0
    );
    let base_lp: Vec<f64> = (0..vocab)
        .map(|i| f64::from(scale) * f64::from(enc[4 + i]) + f64::from(min_lp))
        .collect();
    let eval_lp: Vec<f64> = fp64_softmax(&eval_logits)
        .into_iter()
        .map(f64::ln)
        .collect();
    let mut oracle_kld = 0.0_f64;
    for (&blp, &elp) in base_lp.iter().zip(&eval_lp) {
        if blp as f32 > -16.0_f32 {
            oracle_kld += f64::from((blp as f32).exp()) * (blp - elp);
        }
    }
    assert!(
        (pos.kld - oracle_kld).abs() < 1e-5,
        "{} vs {oracle_kld}",
        pos.kld
    );
    assert!(pos.kld >= 0.0);
    assert!(pos.kld_top > 0.0 && pos.kld_top <= pos.kld + 1e-6);

    let b_top = base_top(&enc, vocab as i32).unwrap();
    let e_top = eval_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    assert_eq!(pos.same_top, b_top == e_top);
    let oracle_pdiff = (-f64::from(pos.nll)).exp() - (-f64::from(pos.nll_base)).exp();
    assert!((f64::from(pos.p_diff) - oracle_pdiff).abs() < 1e-6);
    assert!((f64::from(pos.nll_base) - (-base_lp[target as usize])).abs() < 1e-6);
}

#[test]
fn cli_llama_compare_and_rows_e2e() {
    let dir = temp_dir("cli");
    let bin = env!("CARGO_BIN_EXE_infernix-certify");
    let (ctx, vocab, chunks) = (12u32, 16usize, 20i32); // 5 rows/chunk * 20 = 100 positions
    let header = BaseHeader {
        context: ctx,
        vocab: vocab as i32,
        chunks,
        tokens: (0..(chunks as usize * ctx as usize))
            .map(|i| (i % vocab) as i32)
            .collect(),
    };
    let (base_p, other_p, rows_p) = (
        dir.join("base.bin"),
        dir.join("other.bin"),
        dir.join("rows.f32"),
    );
    let (mut bw, mut ow) = (
        BaseWriter::create(&base_p, header.clone()).unwrap(),
        BaseWriter::create(&other_p, header.clone()).unwrap(),
    );
    let mut row_bytes = Vec::new();
    let mut expected = Summary::default();
    for c in 0..(chunks as usize) {
        for r in 0..5usize {
            let bl = synth_logits(vocab, c * 7 + r);
            let el_raw: Vec<f32> = bl
                .iter()
                .enumerate()
                .map(|(i, &v)| v + if i == 0 { 0.4 } else { 0.0 })
                .collect();
            bw.write_row(&bl).unwrap();
            ow.write_row(&el_raw).unwrap();
            for x in &el_raw {
                row_bytes.extend_from_slice(&x.to_ne_bytes());
            }
            let mut el_sc = el_raw;
            round_to_bf16_under_softcap(&mut el_sc, 30.0);
            let enc = encode_row(&bl).unwrap().to_words();
            let tgt = header.tokens[c * (ctx as usize) + 6 + r + 1];
            expected.add(&compare_logits(&el_sc, &enc, tgt).unwrap());
        }
    }
    bw.finish().unwrap();
    ow.finish().unwrap();
    fs::write(&rows_p, &row_bytes).unwrap();

    // 1. Self llama-compare -> KLD=0
    let self_out = dir.join("self");
    let st = Command::new(bin)
        .args(["llama-compare", "--llama-base"])
        .arg(&base_p)
        .arg("--logits")
        .arg(&base_p)
        .arg("--out")
        .arg(&self_out)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let j: Value = serde_json::from_slice(&fs::read(dir.join("self.json")).unwrap()).unwrap();
    assert_eq!(j["rows"], 100);
    assert_eq!(j["summary"]["mean_kld"].as_f64().unwrap(), 0.0);
    assert_eq!(j["summary"]["same_top_p"].as_f64().unwrap(), 1.0);
    let summary_txt = fs::read_to_string(dir.join("self.summary.txt")).unwrap();
    assert!(summary_txt.contains("====== Perplexity statistics ======"));
    assert!(summary_txt.contains("Mean    KLD:"));

    // 2. llama-compare base vs perturbed other
    let cmp_out = dir.join("cmp");
    let st = Command::new(bin)
        .args(["llama-compare", "--llama-base"])
        .arg(&base_p)
        .arg("--logits")
        .arg(&other_p)
        .arg("--out")
        .arg(&cmp_out)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let j: Value = serde_json::from_slice(&fs::read(dir.join("cmp.json")).unwrap()).unwrap();
    assert!(j["summary"]["mean_kld"].as_f64().unwrap() > 0.0);

    // 3. llama-rows via stdin (`--rows -`) + `--round-logits bf16 --softcap 30.0`
    let rows_out = dir.join("rows");
    let mut child = Command::new(bin)
        .args(["llama-rows", "--llama-base"])
        .arg(&base_p)
        .args(["--rows", "-", "--out"])
        .arg(&rows_out)
        .args([
            "--round-logits",
            "bf16",
            "--softcap",
            "30.0",
            "--label",
            "bf16-sc",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&row_bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j: Value = serde_json::from_slice(&fs::read(dir.join("rows.json")).unwrap()).unwrap();
    assert_eq!(j["rows"], 100);
    assert_eq!(j["label"], "bf16-sc");
    let ej = expected.to_json();
    assert!(expected.text().contains("Mean    KLD:"));
    assert!(
        (j["summary"]["mean_kld"].as_f64().unwrap() - ej["mean_kld"].as_f64().unwrap()).abs()
            < 1e-4
    );

    // 4. llama-rows via file with --chunks 4 --stride 2 (3 rows/chunk * 4 = 12 rows)
    let mut sub_bytes = Vec::new();
    for c in 0..4 {
        for r in [0usize, 2, 4] {
            let off = (c * 5 + r) * vocab * 4;
            sub_bytes.extend_from_slice(&row_bytes[off..off + vocab * 4]);
        }
    }
    let sub_p = dir.join("sub.f32");
    fs::write(&sub_p, &sub_bytes).unwrap();
    let sub_out = dir.join("sub");
    let st = Command::new(bin)
        .args(["llama-rows", "--llama-base"])
        .arg(&base_p)
        .arg("--rows")
        .arg(&sub_p)
        .arg("--out")
        .arg(&sub_out)
        .args(["--chunks", "4", "--stride", "2"])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let j: Value = serde_json::from_slice(&fs::read(dir.join("sub.json")).unwrap()).unwrap();
    assert_eq!(j["rows"], 12);
    assert_eq!(j["stride"], 2);
    assert_eq!(
        fs::read_to_string(dir.join("sub.positions.csv"))
            .unwrap()
            .lines()
            .count(),
        13
    );

    let _ = fs::remove_dir_all(&dir);
}
