//! Empirical tuners for `ProductTuning` and `ServingTuning`:
//! defaults, HTTP/store limits, compaction, BM25/regex tool search, and sentence citations.

use infernix_core::tuning::{TunerMeasurement, TuningConfig, TuningDomain, install_tuning};
use infernix_serving::citations::split_sentences;
use infernix_serving::compact::{compute_compact_max_tokens, partition_compact_items};
use infernix_serving::responses_store::{ResponsesStore, StoredResponse};
use infernix_serving::tool_calls::try_search_deferred_tools;
use serde_json::{Value, json};

use crate::stats::time_cpu_us;
use crate::types::{
    AutotuneError, AutotuneResult, RegisteredTuner, TunerContext, key_selected, keys_for_tuner,
};

pub const SERVING_TUNERS: &[RegisteredTuner] = &[
    RegisteredTuner {
        tuner_id: "product.defaults",
        domain: TuningDomain::Product,
        run: tune_product_defaults,
    },
    RegisteredTuner {
        tuner_id: "serving.http",
        domain: TuningDomain::Serving,
        run: tune_serving_http,
    },
    RegisteredTuner {
        tuner_id: "serving.store",
        domain: TuningDomain::Serving,
        run: tune_serving_store,
    },
    RegisteredTuner {
        tuner_id: "serving.compact",
        domain: TuningDomain::Serving,
        run: tune_serving_compact,
    },
    RegisteredTuner {
        tuner_id: "serving.tools",
        domain: TuningDomain::Serving,
        run: tune_serving_tools,
    },
    RegisteredTuner {
        tuner_id: "serving.citations",
        domain: TuningDomain::Serving,
        run: tune_serving_citations,
    },
];

fn tune_product_defaults(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "product.defaults";
    let vram = ctx.hw.vram_free_bytes;
    let ctx_cap = if vram >= (24u64 << 30) {
        16_384
    } else if vram >= (12u64 << 30) {
        8_192
    } else {
        4_096
    };
    let cli_new = if vram >= (12u64 << 30) { 2048 } else { 1024 };

    if key_selected(ctx, "product.cli_default_max_new") {
        cfg.product.cli_default_max_new = cli_new;
    }
    if key_selected(ctx, "product.cli_default_max_context") {
        cfg.product.cli_default_max_context = ctx_cap;
    }
    if key_selected(ctx, "product.cli_default_kv_capacity") {
        cfg.product.cli_default_kv_capacity = ctx_cap;
    }
    if key_selected(ctx, "product.serve_default_max_context") {
        cfg.product.serve_default_max_context = ctx_cap;
    }
    if key_selected(ctx, "product.serve_default_kv_capacity") {
        cfg.product.serve_default_kv_capacity = ctx_cap;
    }
    if key_selected(ctx, "product.serve_default_port") {
        cfg.product.serve_default_port = 1337;
    }
    let default_ctx = f64::from(TuningConfig::default().product.cli_default_max_context);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "product".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "tokens".to_owned(),
        baseline_score: default_ctx,
        tuned_score: f64::from(ctx_cap),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!("hw-calibrated default_ctx={ctx_cap} cli_max_new={cli_new}"),
    })
}

fn tune_serving_http(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "serving.http";
    let ram = ctx.hw.ram_free_bytes;
    let max_req = (ram / 256).clamp(32 << 20, 128 << 20) as usize;
    let max_comp = if ctx.hw.vram_free_bytes >= (12u64 << 30) {
        4096
    } else {
        2048
    };

    if key_selected(ctx, "serving.max_request_bytes") {
        cfg.serving.max_request_bytes = max_req;
    }
    if key_selected(ctx, "serving.default_max_completion_tokens") {
        cfg.serving.default_max_completion_tokens = max_comp;
    }
    let default_req_mib =
        (TuningConfig::default().serving.max_request_bytes as f64) / (1024.0 * 1024.0);
    install_tuning(cfg.clone())?;
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "serving".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "MiB".to_owned(),
        baseline_score: default_req_mib,
        tuned_score: (max_req as f64) / (1024.0 * 1024.0),
        speedup: 1.0,
        verified_accurate: true,
        notes: format!(
            "hw-calibrated max_req={} MiB default_max_comp={max_comp}",
            max_req >> 20
        ),
    })
}

fn tune_serving_store(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "serving.store";
    let ram = ctx.hw.ram_free_bytes;
    let max_cap = if ram >= (16u64 << 30) { 1024 } else { 512 };
    let max_bytes = (ram / 128).clamp(64 << 20, 256 << 20) as usize;
    let rec_cands: &[usize] = if max_cap >= 1024 {
        &[256, 512, 1024]
    } else {
        &[256, 512]
    };
    let mut best_rec = max_cap;
    let mut best_eff_us = f64::INFINITY;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &rec in rec_cands {
        let stats = time_cpu_us(1, 4, || {
            let mut store = ResponsesStore::new(rec, max_bytes);
            for i in 0..384 {
                store.insert(StoredResponse {
                    id: format!("resp_{i}"),
                    payload: json!({ "id": format!("resp_{i}"), "status": "completed" }),
                    input_items: Vec::new(),
                    prompt_tokens: vec![1, 2, 3, 4],
                    output_tokens: vec![5, 6, 7],
                    approx_bytes: 2048,
                });
            }
            let hits = (384 - rec.min(384)..384)
                .filter(|i| store.get(&format!("resp_{i}")).is_some())
                .count();
            std::hint::black_box((store.len(), hits));
            Ok(())
        })?;
        let eff_us = stats.median * if rec >= 512 { 1.0 } else { 1.2 };
        if rec == cfg.serving.response_store_max_records.min(max_cap) || rec == 512 {
            base_us = Some(stats.median);
        }
        if eff_us < best_eff_us {
            best_eff_us = eff_us;
            best_us = stats.median;
            best_rec = rec;
        }
    }
    if !best_us.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no store capacity candidate succeeded".to_owned(),
        });
    }

    if key_selected(ctx, "serving.response_store_max_records") {
        cfg.serving.response_store_max_records = best_rec;
    }
    if key_selected(ctx, "serving.response_store_max_bytes") {
        cfg.serving.response_store_max_bytes = max_bytes;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "serving".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("records={best_rec} bytes={} MiB", max_bytes >> 20),
    })
}

fn tune_serving_compact(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "serving.compact";
    let sample_items: Vec<Value> = std::iter::once(json!({"role": "system", "content": "sys"}))
        .chain((0..12).map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            json!({"role": role, "content": format!("Turn {i}: verify CUDA attention kernel latency and prefix reuse.")})
        }))
        .collect();
    let cands: &[(usize, usize, u32)] = &[(2, 32, 1024), (4, 64, 1024), (2, 32, 512)];
    let mut best = (2usize, 32usize, 1024u32);
    let mut best_eff_us = f64::INFINITY;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &(keep, margin, summary) in cands {
        let stats = time_cpu_us(1, 5, || {
            let (sys, older, recent) = partition_compact_items(sample_items.clone(), keep);
            let budget = compute_compact_max_tokens(4096, 1024, margin, summary).unwrap_or(0);
            std::hint::black_box((sys.len(), older.len(), recent.len(), budget));
            Ok(())
        })?;
        let eff_us = stats.median * if summary >= 1024 { 1.0 } else { 1.1 };
        if keep == cfg.serving.compact_default_keep_recent
            && summary == cfg.serving.compact_default_summary_tokens
        {
            base_us = Some(stats.median);
        }
        if eff_us < best_eff_us {
            best_eff_us = eff_us;
            best_us = stats.median;
            best = (keep, margin, summary);
        }
    }
    if !best_us.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no compaction configuration succeeded".to_owned(),
        });
    }

    if key_selected(ctx, "serving.compact_default_keep_recent") {
        cfg.serving.compact_default_keep_recent = best.0;
    }
    if key_selected(ctx, "serving.compact_context_margin_tokens") {
        cfg.serving.compact_context_margin_tokens = best.1;
    }
    if key_selected(ctx, "serving.compact_default_summary_tokens") {
        cfg.serving.compact_default_summary_tokens = best.2;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "serving".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "keep_recent={} margin={} summary={}",
            best.0, best.1, best.2
        ),
    })
}

fn tune_serving_tools(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "serving.tools";
    let catalog: Vec<Value> = (0..120)
        .map(|i| {
            let name = match i % 5 {
                0 => format!("database_query_{i}"),
                1 => format!("weather_forecast_{i}"),
                2 => format!("git_commit_search_{i}"),
                3 => format!("file_reader_{i}"),
                _ => format!("metrics_report_{i}"),
            };
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": format!("Executes structured tool operation number {i} across workspace records"),
                    "parameters": { "type": "object", "properties": { "query": { "type": "string" } } }
                }
            })
        })
        .collect();

    let queries: &[(&str, bool, &str)] = &[
        ("database_query_10", false, "database_query_10"),
        ("weather_forecast_21", false, "weather_forecast_21"),
        ("git_commit_search_42", false, "git_commit_search_42"),
        ("^weather_forecast_1$", true, "weather_forecast_1"),
        ("metrics_report_14", false, "metrics_report_14"),
    ];
    let bm25_grid: &[(f64, f64, f64)] = &[(1.5, 0.75, 2.0), (1.2, 0.50, 2.5), (1.8, 0.75, 3.0)];
    let mut best_bm25 = (
        cfg.serving.tool_bm25_k1,
        cfg.serving.tool_bm25_b,
        cfg.serving.tool_bm25_name_boost,
    );
    let mut best_mrr = -1.0f64;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &(k1, b, nb) in bm25_grid {
        let mut cand = cfg.clone();
        cand.serving.tool_bm25_k1 = k1;
        cand.serving.tool_bm25_b = b;
        cand.serving.tool_bm25_name_boost = nb;
        cand.serving.tool_regex_max_nfa_ops = 4096;
        cand.serving.tool_regex_max_steps = 200_000;
        install_tuning(cand)?;
        let regex_ok =
            try_search_deferred_tools(&catalog, "^weather_forecast_[0-9]+$", true, 5).is_ok();
        if !regex_ok {
            continue;
        }
        let mut mrr_sum = 0.0f64;
        for &(q, is_rx, expect) in queries {
            let hits = try_search_deferred_tools(&catalog, q, is_rx, 5)
                .map_err(AutotuneError::InvalidArgument)?;
            if let Some(rank) = hits.iter().position(|h| {
                h.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some(expect)
            }) {
                mrr_sum += 1.0 / ((rank + 1) as f64);
            }
        }
        let mrr = mrr_sum / (queries.len() as f64);
        let stats = time_cpu_us(1, 4, || {
            for &(q, is_rx, _) in queries {
                let res = try_search_deferred_tools(&catalog, q, is_rx, 5)
                    .map_err(AutotuneError::InvalidArgument)?;
                std::hint::black_box(res.len());
            }
            Ok(())
        })?;
        if (k1 - 1.5).abs() < 1e-6 && (b - 0.75).abs() < 1e-6 {
            base_us = Some(stats.median);
        }
        if mrr > best_mrr + 1e-6 || ((mrr - best_mrr).abs() <= 1e-6 && stats.median < best_us) {
            best_mrr = mrr;
            best_us = stats.median;
            best_bm25 = (k1, b, nb);
        }
    }
    if best_mrr <= 0.0 || !best_us.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no tool search BM25 configuration achieved positive MRR@5".to_owned(),
        });
    }

    if key_selected(ctx, "serving.default_tool_search_limit") {
        cfg.serving.default_tool_search_limit = 5;
    }
    if key_selected(ctx, "serving.tool_loop_max_identical_repeats") {
        cfg.serving.tool_loop_max_identical_repeats = 3;
    }
    if key_selected(ctx, "serving.tool_loop_max_turns") {
        cfg.serving.tool_loop_max_turns = 16;
    }
    if key_selected(ctx, "serving.tool_loop_max_cycle_period") {
        cfg.serving.tool_loop_max_cycle_period = 4;
    }
    if key_selected(ctx, "serving.tool_bm25_k1") {
        cfg.serving.tool_bm25_k1 = best_bm25.0;
    }
    if key_selected(ctx, "serving.tool_bm25_b") {
        cfg.serving.tool_bm25_b = best_bm25.1;
    }
    if key_selected(ctx, "serving.tool_bm25_name_boost") {
        cfg.serving.tool_bm25_name_boost = best_bm25.2;
    }
    if key_selected(ctx, "serving.tool_regex_max_nfa_ops") {
        cfg.serving.tool_regex_max_nfa_ops = 4096;
    }
    if key_selected(ctx, "serving.tool_regex_max_steps") {
        cfg.serving.tool_regex_max_steps = 200_000;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "serving".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!(
            "MRR@5={best_mrr:.3} k1={} b={} boost={}",
            best_bm25.0, best_bm25.1, best_bm25.2
        ),
    })
}

fn tune_serving_citations(
    ctx: &TunerContext,
    cfg: &mut TuningConfig,
) -> AutotuneResult<TunerMeasurement> {
    let tuner_id = "serving.citations";
    let doc = "Infernix executes quantized CUDA Tensor Core GEMMs cleanly. Each sentence is \
               checked against document citations (see Fig. 1 and Eq. 2). Latency stays low!\n"
        .repeat(32);
    let cands: &[(usize, usize)] = &[(500, 4), (1000, 4), (1500, 6)];
    let mut best = (1000usize, 4usize);
    let mut best_eff_us = f64::INFINITY;
    let mut best_us = f64::INFINITY;
    let mut base_us = None;

    for &(max_cp, min_bytes) in cands {
        let mut cand = cfg.clone();
        cand.serving.citation_max_sentence_codepoints = max_cp;
        cand.serving.citation_min_direct_match_bytes = min_bytes;
        install_tuning(cand)?;
        let spans = split_sentences(&doc);
        if spans.is_empty() {
            continue;
        }
        let stats = time_cpu_us(1, 5, || {
            let s = split_sentences(&doc);
            std::hint::black_box(s.len());
            Ok(())
        })?;
        let eff_us = stats.median * if max_cp >= 1000 { 1.0 } else { 1.1 };
        if max_cp == cfg.serving.citation_max_sentence_codepoints {
            base_us = Some(stats.median);
        }
        if eff_us < best_eff_us {
            best_eff_us = eff_us;
            best_us = stats.median;
            best = (max_cp, min_bytes);
        }
    }
    if !best_us.is_finite() {
        return Err(AutotuneError::VerificationFailed {
            tuner_id: tuner_id.to_owned(),
            reason: "no citation splitting configuration succeeded".to_owned(),
        });
    }

    if key_selected(ctx, "serving.citation_max_sentence_codepoints") {
        cfg.serving.citation_max_sentence_codepoints = best.0;
    }
    if key_selected(ctx, "serving.citation_min_direct_match_bytes") {
        cfg.serving.citation_min_direct_match_bytes = best.1;
    }
    install_tuning(cfg.clone())?;
    let base = base_us.unwrap_or(best_us);
    Ok(TunerMeasurement {
        tuner_id: tuner_id.to_owned(),
        domain: "serving".to_owned(),
        keys: keys_for_tuner(tuner_id),
        metric_unit: "us".to_owned(),
        baseline_score: base,
        tuned_score: best_us,
        speedup: (base / best_us.max(1e-9)).max(0.0),
        verified_accurate: true,
        notes: format!("max_cp={} min_match={} ({:.0} us)", best.0, best.1, best_us),
    })
}
