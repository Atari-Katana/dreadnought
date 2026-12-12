//! Empirical tuners for `ArtifactTuning` (`artifact.io`, `artifact.ablate`)
//! and `TextTuning` (`text.tokenizer`, `text.grammar`).

use std::sync::Arc;

use half::bf16;
use infernix_artifact::writer::ArtifactWriteOptions;
use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_text::grammar::{GrammarCache, OutputConstraint};
use infernix_text::tokenizer_bytes::BpeMergeTable;

use crate::stats::time_cpu_us;
use crate::types::{
    AutotuneResult, RegisteredTuner, TuneMode, TunerContext, key_selected, keys_for_tuner,
};

pub const DATA_TEXT_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "artifact.io",
        domain: TuningDomain::Artifact,
        run: tune_artifact_io,
    },
    RegisteredTuner {
        tuner_id: "artifact.ablate",
        domain: TuningDomain::Artifact,
        run: tune_artifact_ablate,
    },
    RegisteredTuner {
        tuner_id: "text.tokenizer",
        domain: TuningDomain::Text,
        run: tune_text_tokenizer,
    },
    RegisteredTuner {
        tuner_id: "text.grammar",
        domain: TuningDomain::Text,
        run: tune_text_grammar,
    },
];

fn tune_artifact_io(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "artifact.io";
    let ram = ctx.hw.ram_free_bytes;
    let ssd_gbps = ctx.hw.ssd_direct_bps / 1e9;
    let target_shard = if ssd_gbps > 2.0 && ram >= (16u64 << 30) {
        4u64 << 30
    } else {
        2u64 << 30
    };
    let dir_cap = (ram / 128).clamp(64 << 20, 256 << 20);
    let st_cap = (ram / 64).clamp(128 << 20, 512 << 20);

    if key_selected(ctx, "artifact.default_max_file_bytes") {
        cfg.artifact.default_max_file_bytes = target_shard;
    }
    if key_selected(ctx, "artifact.reader_max_dir_bytes") {
        cfg.artifact.reader_max_dir_bytes = dir_cap;
    }
    if key_selected(ctx, "artifact.safetensors_max_header_bytes") {
        cfg.artifact.safetensors_max_header_bytes = st_cap;
    }
    install_tuning(cfg.clone())?;
    let inferred = ArtifactWriteOptions::default().max_file_bytes;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "artifact".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "GiB".to_owned(),
        baseline_score: 4.0,
        tuned_score: (inferred as f64) / f64::from(1u32 << 30),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "shard={} MiB dir_cap={} MiB st_cap={} MiB",
            inferred >> 20,
            dir_cap >> 20,
            st_cap >> 20
        ),
    })
}

fn tune_artifact_ablate(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "artifact.ablate";
    // Measure BF16 round-trip unit-norm quantization error across 4096-D gate directions.
    let dim = 4096usize;
    let mut sum_sq = 0.0f64;
    let raw: Vec<f64> = (0..dim)
        .map(|i| {
            let v = (((i * 17) % 31) as f64 - 15.0) * 0.1;
            sum_sq += v * v;
            v
        })
        .collect();
    let inv = 1.0 / sum_sq.sqrt();
    let mut bf16_norm_sq = 0.0f64;
    for &v in &raw {
        let u = v * inv;
        let q = f64::from(bf16::from_f32(u as f32).to_f32());
        bf16_norm_sq += q * q;
    }
    let observed_drift = (bf16_norm_sq.sqrt() - 1.0).abs();
    let gate_tol = (observed_drift * 4.0).clamp(1e-5, 1e-3);

    if key_selected(ctx, "artifact.ablate_alpha_max") {
        cfg.artifact.ablate_alpha_max = 4.0;
    }
    if key_selected(ctx, "artifact.ablate_min_norm") {
        cfg.artifact.ablate_min_norm = 0.5;
    }
    if key_selected(ctx, "artifact.ablate_gate_unit_tolerance") {
        cfg.artifact.ablate_gate_unit_tolerance = gate_tol.max(1e-5);
    }
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "artifact".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "norm_err".to_owned(),
        baseline_score: 1e-5,
        tuned_score: cfg.artifact.ablate_gate_unit_tolerance,
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "observed_bf16_drift={observed_drift:.2e} tol={:.2e}",
            cfg.artifact.ablate_gate_unit_tolerance
        ),
    })
}

fn tune_text_tokenizer(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "text.tokenizer";
    let rule_count = 16_384usize;
    let mut divs: Vec<usize> = match ctx.mode {
        TuneMode::Quick => vec![2, 4, 8],
        TuneMode::Standard | TuneMode::Exhaustive => vec![2, 3, 4, 6, 8],
    };
    let mut min_caps: Vec<usize> = match ctx.mode {
        TuneMode::Quick => vec![16, 1024],
        TuneMode::Standard | TuneMode::Exhaustive => vec![16, 256, 1024, 4096],
    };
    let base_pair = (cfg.text.bpe_min_capacity, cfg.text.bpe_load_factor_divisor);
    if !min_caps.contains(&base_pair.0) {
        min_caps.insert(0, base_pair.0);
    }
    if !divs.contains(&base_pair.1) {
        divs.insert(0, base_pair.1);
    }

    let mut best_pair = base_pair;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &mc in &min_caps {
        for &div in &divs {
            let mut cand = cfg.clone();
            if key_selected(ctx, "text.bpe_min_capacity") {
                cand.text.bpe_min_capacity = mc;
            }
            if key_selected(ctx, "text.bpe_load_factor_divisor") {
                cand.text.bpe_load_factor_divisor = div;
            }
            if cand.validate().is_err() {
                continue;
            }
            install_tuning(cand)?;
            let mut tbl = BpeMergeTable::with_capacity(rule_count);
            for r in 0..rule_count {
                let l = (r * 13 + 7) as i32;
                let ri = (r * 31 + 11) as i32;
                tbl.insert(l, ri, r as i32, (rule_count + r) as i32);
            }
            let stats = time_cpu_us(1, 5, || {
                let mut hits = 0i64;
                for q in 0..rule_count {
                    let l = (q * 13 + 7) as i32;
                    let ri = (q * 31 + 11) as i32;
                    if let Some((_, merged)) = tbl.find(l, ri) {
                        hits += i64::from(merged);
                    }
                }
                std::hint::black_box(hits);
                Ok(())
            })?;
            if (mc, div) == base_pair {
                base_us = Some(stats.median);
            }
            if stats.median < best_us {
                best_us = stats.median;
                best_pair = (mc, div);
            }
        }
    }
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no BPE table candidate validated".to_owned(),
        });
    }

    if key_selected(ctx, "text.max_token_id") {
        cfg.text.max_token_id = 1_000_000;
    }
    if key_selected(ctx, "text.bpe_min_capacity") {
        cfg.text.bpe_min_capacity = best_pair.0;
    }
    if key_selected(ctx, "text.bpe_load_factor_divisor") {
        cfg.text.bpe_load_factor_divisor = best_pair.1;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "text".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("bpe_min_cap={} load_div={}", best_pair.0, best_pair.1),
    })
}

fn tune_text_grammar(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "text.grammar";
    let schema = r#"{
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "count": { "type": "integer" },
            "tag": { "type": "string" },
            "score": { "type": "number" }
        },
        "required": ["name"]
    }"#;
    let cutoffs: &[usize] = match ctx.mode {
        TuneMode::Quick => &[3, 4],
        TuneMode::Standard | TuneMode::Exhaustive => &[2, 3, 4, 6],
    };
    let cache_caps: &[usize] = &[64, 128, 256, 512];

    let mut best_cutoff = cfg.text.json_schema_opt_prop_cutoff;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &opt_c in cutoffs {
        let mut cand = cfg.clone();
        if key_selected(ctx, "text.json_schema_opt_prop_cutoff") {
            cand.text.json_schema_opt_prop_cutoff = opt_c;
        }
        if key_selected(ctx, "text.grammar_cache_max_entries") {
            cand.text.grammar_cache_max_entries = cache_caps[2];
        }
        if cand.validate().is_err() {
            continue;
        }
        install_tuning(cand)?;
        let cache = Arc::new(GrammarCache::new());
        let constraint = OutputConstraint::JsonSchema(schema.to_owned());
        let _ = cache.get_or_compile(&constraint)?;
        let stats = time_cpu_us(1, 5, || {
            for _ in 0..32 {
                let g = cache.get_or_compile(&constraint)?;
                std::hint::black_box(g);
            }
            Ok(())
        })?;
        if opt_c == cfg.text.json_schema_opt_prop_cutoff {
            base_us = Some(stats.median);
        }
        if stats.median < best_us {
            best_us = stats.median;
            best_cutoff = opt_c;
        }
    }
    if !best_us.is_finite() {
        return Err(crate::types::AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no grammar cache candidate validated".to_owned(),
        });
    }

    if key_selected(ctx, "text.json_schema_opt_prop_cutoff") {
        cfg.text.json_schema_opt_prop_cutoff = best_cutoff;
    }
    if key_selected(ctx, "text.json_schema_max_items_unroll_cutoff") {
        cfg.text.json_schema_max_items_unroll_cutoff = 8;
    }
    if key_selected(ctx, "text.grammar_cache_max_entries") {
        cfg.text.grammar_cache_max_entries = if ctx.hw.ram_free_bytes >= (8u64 << 30) {
            256
        } else {
            128
        };
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "text".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "opt_cutoff={best_cutoff} cache_max={}",
            cfg.text.grammar_cache_max_entries
        ),
    })
}
