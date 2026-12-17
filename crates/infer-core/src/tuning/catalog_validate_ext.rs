//! Extended validation rules for Runtime, Product, Serving, Launcher, Tools, and Scripts domains.

use super::TuningConfig;
use super::{check_range_f64, check_range_u64};

pub(super) fn validate_runtime(cfg: &TuningConfig, e: &mut Vec<String>) {
    let r = &cfg.runtime;
    if r.min_device_reservation_bytes == 0
        || r.kv_auto_max_context_fallback == 0
        || r.max_queued == 0
        || r.prefill_chunk_size == 0
        || r.service_quantum_ns == 0
        || r.prefill_aging_divisor == 0
    {
        e.push("runtime positive bounds violated".into());
    }
    check_range_u64(e, "runtime.concurrency", u64::from(r.concurrency), 1, 8);
    check_range_u64(
        e,
        "runtime.decision_lanes",
        u64::from(r.decision_lanes),
        0,
        u64::from(r.concurrency),
    );
    if !matches!(
        r.default_kv_format.as_str(),
        "bf16" | "int8" | "fp8" | "nvfp4" | "k8v4" | "vq2" | "k4v2" | "bf16p"
    ) {
        e.push(format!(
            "runtime.default_kv_format invalid: {}",
            r.default_kv_format
        ));
    }
    if !matches!(r.default_logits_dtype.as_str(), "fp32" | "bf16") {
        e.push(format!(
            "runtime.default_logits_dtype invalid: {}",
            r.default_logits_dtype
        ));
    }
    if r.prefix_max_nodes == 0
        || r.prefix_max_snapshots == 0
        || r.prefix_host_slabs == 0
        || r.prefix_min_tokens < 2
        || r.prefix_cost_chunk_tokens == 0
    {
        e.push("runtime.prefix_* bounds violated".into());
    }
    check_range_f64(
        e,
        "runtime.prefix_cost_token_seconds",
        r.prefix_cost_token_seconds,
        0.0,
        1.0,
        true,
    );
    check_range_f64(
        e,
        "runtime.prefix_cost_h2d_bps",
        r.prefix_cost_h2d_bps,
        0.0,
        1e13,
        true,
    );
    check_range_f64(
        e,
        "runtime.prefix_cost_ssd_bps",
        r.prefix_cost_ssd_bps,
        0.0,
        1e12,
        true,
    );
    check_range_f64(
        e,
        "runtime.expert_lfru_decay",
        r.expert_lfru_decay,
        0.0,
        1.0,
        true,
    );
    check_range_f64(
        e,
        "runtime.expert_skew_ewma_alpha",
        r.expert_skew_ewma_alpha,
        0.0,
        1.0,
        true,
    );
    if !r.expert_skew_clamp_min.is_finite()
        || !r.expert_skew_clamp_max.is_finite()
        || r.expert_skew_clamp_min <= 0.0
        || r.expert_skew_clamp_min > 1.0
        || r.expert_skew_clamp_max < 1.0
    {
        e.push("runtime.expert_skew_clamp_* requires 0 < min <= 1.0 <= max".into());
    }
    if !matches!(
        r.spec_backend.as_str(),
        "none" | "auto" | "mtp" | "dflash" | "dflash2" | "dspark" | "dspine"
    ) {
        e.push(format!("runtime.spec_backend invalid: {}", r.spec_backend));
    }
    check_range_u64(
        e,
        "runtime.spec_draft_tokens",
        u64::from(r.spec_draft_tokens),
        0,
        63,
    );
    check_range_u64(
        e,
        "runtime.spec_ngram_draft_tokens",
        u64::from(r.spec_ngram_draft_tokens),
        0,
        63,
    );
    check_range_u64(
        e,
        "runtime.spec_ngram_min_match",
        u64::from(r.spec_ngram_min_match),
        2,
        64,
    );
    check_range_f64(
        e,
        "runtime.spec_cal_ewma_weight",
        r.spec_cal_ewma_weight,
        0.0,
        1.0,
        true,
    );
    if r.sampling_max_top_k_bound < 1
        || r.sampling_default_top_k < 0
        || r.sampling_default_top_k > r.sampling_max_top_k_bound
    {
        e.push("runtime.sampling_default_top_k must be in [0, sampling_max_top_k_bound]".into());
    }
    check_range_f64(
        e,
        "runtime.sampling_default_temp",
        f64::from(r.sampling_default_temp),
        0.0,
        10.0,
        false,
    );
    check_range_f64(
        e,
        "runtime.sampling_default_top_p",
        f64::from(r.sampling_default_top_p),
        0.0,
        1.0,
        true,
    );
}

pub(super) fn validate_service_tools(cfg: &TuningConfig, e: &mut Vec<String>) {
    let p = &cfg.product;
    if p.cli_default_max_new == 0
        || p.cli_default_max_context == 0
        || p.cli_default_kv_capacity == 0
        || p.serve_default_max_context == 0
        || p.serve_default_kv_capacity == 0
        || p.serve_default_port == 0
    {
        e.push("product defaults must be >= 1".into());
    }
    let s = &cfg.serving;
    if s.max_request_bytes < 1024
        || s.response_store_max_records == 0
        || s.response_store_max_bytes < 1024
        || s.default_max_completion_tokens == 0
        || s.default_tool_search_limit == 0
        || s.compact_default_summary_tokens == 0
        || s.tool_loop_max_identical_repeats == 0
        || s.tool_loop_max_turns == 0
        || s.tool_loop_max_cycle_period == 0
        || s.tool_regex_max_nfa_ops < 64
        || s.tool_regex_max_steps < 100
        || s.citation_max_sentence_codepoints < 16
        || s.citation_min_direct_match_bytes == 0
    {
        e.push("serving positive bounds violated".into());
    }
    check_range_f64(e, "serving.tool_bm25_k1", s.tool_bm25_k1, 0.0, 10.0, true);
    check_range_f64(e, "serving.tool_bm25_b", s.tool_bm25_b, 0.0, 1.0, false);
    check_range_f64(
        e,
        "serving.tool_bm25_name_boost",
        s.tool_bm25_name_boost,
        0.0,
        32.0,
        true,
    );

    let l = &cfg.launcher;
    if l.default_host.trim().is_empty()
        || l.default_port == 0
        || l.scan_depth == 0
        || l.load_timeout_s < 5
        || l.stop_timeout_s == 0
        || l.download_connections == 0
        || l.download_sha256_chunk_bytes < 4096
        || l.proxy_max_request_bytes < 1024
        || l.http_connect_timeout_secs == 0
        || l.watchdog_tick_ms < 50
        || l.child_logs_cap == 0
        || l.telemetry_history_cap == 0
        || l.event_store_cap == 0
        || l.activity_cap == 0
        || l.sse_usage_tail_cap < 256
        || l.crash_loop_max_restarts == 0
    {
        e.push("launcher bounds violated".into());
    }
    let tl = &cfg.tools;
    if tl.bench_gpu_copy_bytes < 4096
        || tl.bench_infer_prompt_tokens == 0
        || tl.bench_infer_max_new == 0
        || tl.perplexity_context < 2
        || tl.perplexity_stride == 0
        || tl.perplexity_stride >= tl.perplexity_context
        || tl.perplexity_prefill_chunk == 0
        || tl.certify_context < 4
    {
        e.push("tools bounds violated".into());
    }
    let sc = &cfg.scripts;
    if sc.probe_timeout_secs == 0
        || sc.webui_npm_timeout_secs == 0
        || sc.verify_help_timeout_secs == 0
        || sc.cargo_metadata_timeout_secs == 0
        || sc.build_redraw_interval_ms == 0
        || sc.tui_max_box_width < 56
        || !sc.stop_child_timeout_secs.is_finite()
        || sc.stop_child_timeout_secs <= 0.0
        || !sc.http_ready_probe_timeout_secs.is_finite()
        || sc.http_ready_probe_timeout_secs <= 0.0
        || !sc.serve_ready_timeout_secs.is_finite()
        || sc.serve_ready_timeout_secs <= 0.0
        || !sc.launcher_ready_timeout_secs.is_finite()
        || sc.launcher_ready_timeout_secs <= 0.0
    {
        e.push("scripts bounds violated".into());
    }
}
