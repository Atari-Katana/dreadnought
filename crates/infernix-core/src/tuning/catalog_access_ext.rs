//! Dynamic get/set accessors for Runtime, Product, Serving, Launcher, Tools, and Scripts domains.

use super::super::{TuningConfig, TuningValue};
use super::{as_f32, as_f64, as_i32, as_string, as_string_list, as_u16, as_u32, as_u64, as_usize};
use crate::error::{CoreError, CoreResult};

pub(super) fn get_value_ext(cfg: &TuningConfig, key: &str) -> CoreResult<TuningValue> {
    let val = match key {
        "runtime.ram_free_bytes" => TuningValue::Uint(cfg.runtime.ram_free_bytes),
        "runtime.host_cache_bytes" => TuningValue::Uint(cfg.runtime.host_cache_bytes),
        "runtime.min_device_reservation_bytes" => {
            TuningValue::Uint(cfg.runtime.min_device_reservation_bytes)
        }
        "runtime.auto_kv_headroom_bytes" => TuningValue::Uint(cfg.runtime.auto_kv_headroom_bytes),
        "runtime.kv_auto_max_context_fallback" => {
            TuningValue::Uint(u64::from(cfg.runtime.kv_auto_max_context_fallback))
        }
        "runtime.lane_admission_slack_tokens" => {
            TuningValue::Uint(cfg.runtime.lane_admission_slack_tokens as u64)
        }
        "runtime.default_kv_format" => TuningValue::String(cfg.runtime.default_kv_format.clone()),
        "runtime.default_logits_dtype" => {
            TuningValue::String(cfg.runtime.default_logits_dtype.clone())
        }
        "runtime.concurrency" => TuningValue::Uint(u64::from(cfg.runtime.concurrency)),
        "runtime.decision_lanes" => TuningValue::Uint(u64::from(cfg.runtime.decision_lanes)),
        "runtime.max_queued" => TuningValue::Uint(cfg.runtime.max_queued as u64),
        "runtime.prefill_chunk_size" => TuningValue::Uint(cfg.runtime.prefill_chunk_size as u64),
        "runtime.service_quantum_ns" => TuningValue::Uint(cfg.runtime.service_quantum_ns),
        "runtime.prefill_aging_divisor" => TuningValue::Uint(cfg.runtime.prefill_aging_divisor),
        "runtime.prefix_max_nodes" => TuningValue::Uint(u64::from(cfg.runtime.prefix_max_nodes)),
        "runtime.prefix_max_snapshots" => {
            TuningValue::Uint(u64::from(cfg.runtime.prefix_max_snapshots))
        }
        "runtime.prefix_host_slabs" => TuningValue::Uint(u64::from(cfg.runtime.prefix_host_slabs)),
        "runtime.prefix_min_tokens" => TuningValue::Uint(cfg.runtime.prefix_min_tokens as u64),
        "runtime.prefix_cost_chunk_tokens" => {
            TuningValue::Uint(u64::from(cfg.runtime.prefix_cost_chunk_tokens))
        }
        "runtime.prefix_cost_token_seconds" => {
            TuningValue::Float(cfg.runtime.prefix_cost_token_seconds)
        }
        "runtime.prefix_cost_h2d_bps" => TuningValue::Float(cfg.runtime.prefix_cost_h2d_bps),
        "runtime.prefix_cost_transfer_batch_s" => {
            TuningValue::Float(cfg.runtime.prefix_cost_transfer_batch_s)
        }
        "runtime.prefix_cost_ssd_bps" => TuningValue::Float(cfg.runtime.prefix_cost_ssd_bps),
        "runtime.prefix_cost_ssd_batch_s" => {
            TuningValue::Float(cfg.runtime.prefix_cost_ssd_batch_s)
        }
        "runtime.prefix_tap_max_new" => {
            TuningValue::Uint(u64::from(cfg.runtime.prefix_tap_max_new))
        }
        "runtime.prefix_tap_ladder_tokens" => {
            TuningValue::Uint(u64::from(cfg.runtime.prefix_tap_ladder_tokens))
        }
        "runtime.prefix_tap_min_gap_tokens" => {
            TuningValue::Uint(u64::from(cfg.runtime.prefix_tap_min_gap_tokens))
        }
        "runtime.tool_call_hold_ms" => TuningValue::Uint(cfg.runtime.tool_call_hold_ms),
        "runtime.next_turn_quiet_ms" => TuningValue::Uint(cfg.runtime.next_turn_quiet_ms),
        "runtime.expert_lfru_count_floor" => {
            TuningValue::Float(cfg.runtime.expert_lfru_count_floor)
        }
        "runtime.expert_lfru_decay" => TuningValue::Float(cfg.runtime.expert_lfru_decay),
        "runtime.expert_pcie_fallback_us" => {
            TuningValue::Float(cfg.runtime.expert_pcie_fallback_us)
        }
        "runtime.expert_gpu_mma_per_col_us" => {
            TuningValue::Float(cfg.runtime.expert_gpu_mma_per_col_us)
        }
        "runtime.expert_cpu_base_us" => TuningValue::Float(cfg.runtime.expert_cpu_base_us),
        "runtime.expert_cpu_per_col_us" => TuningValue::Float(cfg.runtime.expert_cpu_per_col_us),
        "runtime.expert_skew_ewma_alpha" => TuningValue::Float(cfg.runtime.expert_skew_ewma_alpha),
        "runtime.expert_skew_clamp_min" => TuningValue::Float(cfg.runtime.expert_skew_clamp_min),
        "runtime.expert_skew_clamp_max" => TuningValue::Float(cfg.runtime.expert_skew_clamp_max),
        "runtime.spec_backend" => TuningValue::String(cfg.runtime.spec_backend.clone()),
        "runtime.spec_draft_tokens" => TuningValue::Uint(u64::from(cfg.runtime.spec_draft_tokens)),
        "runtime.spec_ngram_draft_tokens" => {
            TuningValue::Uint(u64::from(cfg.runtime.spec_ngram_draft_tokens))
        }
        "runtime.spec_ngram_min_match" => {
            TuningValue::Uint(u64::from(cfg.runtime.spec_ngram_min_match))
        }
        "runtime.spec_ngram_max_archive" => {
            TuningValue::Uint(cfg.runtime.spec_ngram_max_archive as u64)
        }
        "runtime.spec_cal_ewma_weight" => TuningValue::Float(cfg.runtime.spec_cal_ewma_weight),
        "runtime.spec_cal_per_draft_cost" => {
            TuningValue::Float(cfg.runtime.spec_cal_per_draft_cost)
        }
        "runtime.spec_cal_proposal_cost" => TuningValue::Float(cfg.runtime.spec_cal_proposal_cost),
        "runtime.spec_cal_verify_cost" => TuningValue::Float(cfg.runtime.spec_cal_verify_cost),
        "runtime.sampling_default_temp" => {
            TuningValue::Float(f64::from(cfg.runtime.sampling_default_temp))
        }
        "runtime.sampling_default_top_k" => {
            TuningValue::Int(i64::from(cfg.runtime.sampling_default_top_k))
        }
        "runtime.sampling_default_top_p" => {
            TuningValue::Float(f64::from(cfg.runtime.sampling_default_top_p))
        }
        "runtime.sampling_max_top_k_bound" => {
            TuningValue::Int(i64::from(cfg.runtime.sampling_max_top_k_bound))
        }
        "runtime.fast_paths" => TuningValue::StringList(cfg.runtime.fast_paths.clone()),
        "product.cli_default_max_new" => {
            TuningValue::Uint(u64::from(cfg.product.cli_default_max_new))
        }
        "product.cli_default_max_context" => {
            TuningValue::Uint(u64::from(cfg.product.cli_default_max_context))
        }
        "product.cli_default_kv_capacity" => {
            TuningValue::Uint(u64::from(cfg.product.cli_default_kv_capacity))
        }
        "product.serve_default_max_context" => {
            TuningValue::Uint(u64::from(cfg.product.serve_default_max_context))
        }
        "product.serve_default_kv_capacity" => {
            TuningValue::Uint(u64::from(cfg.product.serve_default_kv_capacity))
        }
        "product.serve_default_port" => {
            TuningValue::Uint(u64::from(cfg.product.serve_default_port))
        }
        "serving.max_request_bytes" => TuningValue::Uint(cfg.serving.max_request_bytes as u64),
        "serving.response_store_max_records" => {
            TuningValue::Uint(cfg.serving.response_store_max_records as u64)
        }
        "serving.response_store_max_bytes" => {
            TuningValue::Uint(cfg.serving.response_store_max_bytes as u64)
        }
        "serving.default_max_completion_tokens" => {
            TuningValue::Uint(u64::from(cfg.serving.default_max_completion_tokens))
        }
        "serving.default_tool_search_limit" => {
            TuningValue::Uint(cfg.serving.default_tool_search_limit as u64)
        }
        "serving.compact_default_keep_recent" => {
            TuningValue::Uint(cfg.serving.compact_default_keep_recent as u64)
        }
        "serving.compact_context_margin_tokens" => {
            TuningValue::Uint(cfg.serving.compact_context_margin_tokens as u64)
        }
        "serving.compact_default_summary_tokens" => {
            TuningValue::Uint(u64::from(cfg.serving.compact_default_summary_tokens))
        }
        "serving.tool_loop_max_identical_repeats" => {
            TuningValue::Uint(cfg.serving.tool_loop_max_identical_repeats as u64)
        }
        "serving.tool_loop_max_turns" => TuningValue::Uint(cfg.serving.tool_loop_max_turns as u64),
        "serving.tool_loop_max_cycle_period" => {
            TuningValue::Uint(cfg.serving.tool_loop_max_cycle_period as u64)
        }
        "serving.tool_bm25_k1" => TuningValue::Float(cfg.serving.tool_bm25_k1),
        "serving.tool_bm25_b" => TuningValue::Float(cfg.serving.tool_bm25_b),
        "serving.tool_bm25_name_boost" => TuningValue::Float(cfg.serving.tool_bm25_name_boost),
        "serving.tool_regex_max_nfa_ops" => {
            TuningValue::Uint(cfg.serving.tool_regex_max_nfa_ops as u64)
        }
        "serving.tool_regex_max_steps" => {
            TuningValue::Uint(cfg.serving.tool_regex_max_steps as u64)
        }
        "serving.citation_max_sentence_codepoints" => {
            TuningValue::Uint(cfg.serving.citation_max_sentence_codepoints as u64)
        }
        "serving.citation_min_direct_match_bytes" => {
            TuningValue::Uint(cfg.serving.citation_min_direct_match_bytes as u64)
        }
        "launcher.default_host" => TuningValue::String(cfg.launcher.default_host.clone()),
        "launcher.default_port" => TuningValue::Uint(u64::from(cfg.launcher.default_port)),
        "launcher.scan_depth" => TuningValue::Uint(u64::from(cfg.launcher.scan_depth)),
        "launcher.drain_timeout_s" => TuningValue::Uint(u64::from(cfg.launcher.drain_timeout_s)),
        "launcher.load_timeout_s" => TuningValue::Uint(u64::from(cfg.launcher.load_timeout_s)),
        "launcher.stop_timeout_s" => TuningValue::Uint(u64::from(cfg.launcher.stop_timeout_s)),
        "launcher.download_connections" => {
            TuningValue::Uint(u64::from(cfg.launcher.download_connections))
        }
        "launcher.download_max_retries" => {
            TuningValue::Uint(u64::from(cfg.launcher.download_max_retries))
        }
        "launcher.download_retry_backoff_ms" => {
            TuningValue::Uint(cfg.launcher.download_retry_backoff_ms)
        }
        "launcher.download_sha256_chunk_bytes" => {
            TuningValue::Uint(cfg.launcher.download_sha256_chunk_bytes as u64)
        }
        "launcher.hang_timeout_s" => TuningValue::Uint(u64::from(cfg.launcher.hang_timeout_s)),
        "launcher.stall_timeout_s" => TuningValue::Uint(u64::from(cfg.launcher.stall_timeout_s)),
        "launcher.load_ram_floor_mib" => {
            TuningValue::Uint(u64::from(cfg.launcher.load_ram_floor_mib))
        }
        "launcher.proxy_max_request_bytes" => {
            TuningValue::Uint(cfg.launcher.proxy_max_request_bytes as u64)
        }
        "launcher.http_connect_timeout_secs" => {
            TuningValue::Uint(cfg.launcher.http_connect_timeout_secs)
        }
        "launcher.watchdog_tick_ms" => TuningValue::Uint(cfg.launcher.watchdog_tick_ms),
        "launcher.child_logs_cap" => TuningValue::Uint(cfg.launcher.child_logs_cap as u64),
        "launcher.telemetry_history_cap" => {
            TuningValue::Uint(cfg.launcher.telemetry_history_cap as u64)
        }
        "launcher.event_store_cap" => TuningValue::Uint(cfg.launcher.event_store_cap as u64),
        "launcher.activity_cap" => TuningValue::Uint(cfg.launcher.activity_cap as u64),
        "launcher.sse_usage_tail_cap" => TuningValue::Uint(cfg.launcher.sse_usage_tail_cap as u64),
        "launcher.crash_loop_window_secs" => TuningValue::Uint(cfg.launcher.crash_loop_window_secs),
        "launcher.crash_loop_max_restarts" => {
            TuningValue::Uint(cfg.launcher.crash_loop_max_restarts as u64)
        }
        "tools.quantize_threads" => TuningValue::Uint(cfg.tools.quantize_threads as u64),
        "tools.bench_gpu_copy_bytes" => TuningValue::Uint(cfg.tools.bench_gpu_copy_bytes as u64),
        "tools.bench_gpu_warmup_iters" => {
            TuningValue::Uint(cfg.tools.bench_gpu_warmup_iters as u64)
        }
        "tools.bench_infer_prompt_tokens" => {
            TuningValue::Uint(u64::from(cfg.tools.bench_infer_prompt_tokens))
        }
        "tools.bench_infer_max_new" => TuningValue::Uint(u64::from(cfg.tools.bench_infer_max_new)),
        "tools.perplexity_context" => TuningValue::Uint(u64::from(cfg.tools.perplexity_context)),
        "tools.perplexity_stride" => TuningValue::Uint(u64::from(cfg.tools.perplexity_stride)),
        "tools.perplexity_prefill_chunk" => {
            TuningValue::Uint(u64::from(cfg.tools.perplexity_prefill_chunk))
        }
        "tools.certify_context" => TuningValue::Uint(u64::from(cfg.tools.certify_context)),
        "scripts.probe_timeout_secs" => {
            TuningValue::Uint(u64::from(cfg.scripts.probe_timeout_secs))
        }
        "scripts.webui_npm_timeout_secs" => {
            TuningValue::Uint(u64::from(cfg.scripts.webui_npm_timeout_secs))
        }
        "scripts.verify_help_timeout_secs" => {
            TuningValue::Uint(u64::from(cfg.scripts.verify_help_timeout_secs))
        }
        "scripts.cargo_metadata_timeout_secs" => {
            TuningValue::Uint(u64::from(cfg.scripts.cargo_metadata_timeout_secs))
        }
        "scripts.build_redraw_interval_ms" => {
            TuningValue::Uint(cfg.scripts.build_redraw_interval_ms)
        }
        "scripts.stop_child_timeout_secs" => {
            TuningValue::Float(cfg.scripts.stop_child_timeout_secs)
        }
        "scripts.http_ready_probe_timeout_secs" => {
            TuningValue::Float(cfg.scripts.http_ready_probe_timeout_secs)
        }
        "scripts.serve_ready_timeout_secs" => {
            TuningValue::Float(cfg.scripts.serve_ready_timeout_secs)
        }
        "scripts.launcher_ready_timeout_secs" => {
            TuningValue::Float(cfg.scripts.launcher_ready_timeout_secs)
        }
        "scripts.tui_max_box_width" => TuningValue::Uint(cfg.scripts.tui_max_box_width as u64),
        _ => {
            return Err(CoreError::InvalidArgument(format!(
                "unknown tunable key: {key}"
            )));
        }
    };
    Ok(val)
}

pub(super) fn set_value_ext(cfg: &mut TuningConfig, key: &str, v: TuningValue) -> CoreResult<()> {
    match key {
        "runtime.ram_free_bytes" => cfg.runtime.ram_free_bytes = as_u64(v, key)?,
        "runtime.host_cache_bytes" => cfg.runtime.host_cache_bytes = as_u64(v, key)?,
        "runtime.min_device_reservation_bytes" => {
            cfg.runtime.min_device_reservation_bytes = as_u64(v, key)?
        }
        "runtime.auto_kv_headroom_bytes" => cfg.runtime.auto_kv_headroom_bytes = as_u64(v, key)?,
        "runtime.kv_auto_max_context_fallback" => {
            cfg.runtime.kv_auto_max_context_fallback = as_u32(v, key)?
        }
        "runtime.lane_admission_slack_tokens" => {
            cfg.runtime.lane_admission_slack_tokens = as_usize(v, key)?
        }
        "runtime.default_kv_format" => cfg.runtime.default_kv_format = as_string(v, key)?,
        "runtime.default_logits_dtype" => cfg.runtime.default_logits_dtype = as_string(v, key)?,
        "runtime.concurrency" => cfg.runtime.concurrency = as_u32(v, key)?,
        "runtime.decision_lanes" => cfg.runtime.decision_lanes = as_u32(v, key)?,
        "runtime.max_queued" => cfg.runtime.max_queued = as_usize(v, key)?,
        "runtime.prefill_chunk_size" => cfg.runtime.prefill_chunk_size = as_usize(v, key)?,
        "runtime.service_quantum_ns" => cfg.runtime.service_quantum_ns = as_u64(v, key)?,
        "runtime.prefill_aging_divisor" => cfg.runtime.prefill_aging_divisor = as_u64(v, key)?,
        "runtime.prefix_max_nodes" => cfg.runtime.prefix_max_nodes = as_u32(v, key)?,
        "runtime.prefix_max_snapshots" => cfg.runtime.prefix_max_snapshots = as_u32(v, key)?,
        "runtime.prefix_host_slabs" => cfg.runtime.prefix_host_slabs = as_u32(v, key)?,
        "runtime.prefix_min_tokens" => cfg.runtime.prefix_min_tokens = as_usize(v, key)?,
        "runtime.prefix_cost_chunk_tokens" => {
            cfg.runtime.prefix_cost_chunk_tokens = as_u32(v, key)?
        }
        "runtime.prefix_cost_token_seconds" => {
            cfg.runtime.prefix_cost_token_seconds = as_f64(v, key)?
        }
        "runtime.prefix_cost_h2d_bps" => cfg.runtime.prefix_cost_h2d_bps = as_f64(v, key)?,
        "runtime.prefix_cost_transfer_batch_s" => {
            cfg.runtime.prefix_cost_transfer_batch_s = as_f64(v, key)?
        }
        "runtime.prefix_cost_ssd_bps" => cfg.runtime.prefix_cost_ssd_bps = as_f64(v, key)?,
        "runtime.prefix_cost_ssd_batch_s" => cfg.runtime.prefix_cost_ssd_batch_s = as_f64(v, key)?,
        "runtime.prefix_tap_max_new" => cfg.runtime.prefix_tap_max_new = as_u32(v, key)?,
        "runtime.prefix_tap_ladder_tokens" => {
            cfg.runtime.prefix_tap_ladder_tokens = as_u32(v, key)?
        }
        "runtime.prefix_tap_min_gap_tokens" => {
            cfg.runtime.prefix_tap_min_gap_tokens = as_u32(v, key)?
        }
        "runtime.tool_call_hold_ms" => cfg.runtime.tool_call_hold_ms = as_u64(v, key)?,
        "runtime.next_turn_quiet_ms" => cfg.runtime.next_turn_quiet_ms = as_u64(v, key)?,
        "runtime.expert_lfru_count_floor" => cfg.runtime.expert_lfru_count_floor = as_f64(v, key)?,
        "runtime.expert_lfru_decay" => cfg.runtime.expert_lfru_decay = as_f64(v, key)?,
        "runtime.expert_pcie_fallback_us" => cfg.runtime.expert_pcie_fallback_us = as_f64(v, key)?,
        "runtime.expert_gpu_mma_per_col_us" => {
            cfg.runtime.expert_gpu_mma_per_col_us = as_f64(v, key)?
        }
        "runtime.expert_cpu_base_us" => cfg.runtime.expert_cpu_base_us = as_f64(v, key)?,
        "runtime.expert_cpu_per_col_us" => cfg.runtime.expert_cpu_per_col_us = as_f64(v, key)?,
        "runtime.expert_skew_ewma_alpha" => cfg.runtime.expert_skew_ewma_alpha = as_f64(v, key)?,
        "runtime.expert_skew_clamp_min" => cfg.runtime.expert_skew_clamp_min = as_f64(v, key)?,
        "runtime.expert_skew_clamp_max" => cfg.runtime.expert_skew_clamp_max = as_f64(v, key)?,
        "runtime.spec_backend" => cfg.runtime.spec_backend = as_string(v, key)?,
        "runtime.spec_draft_tokens" => cfg.runtime.spec_draft_tokens = as_u32(v, key)?,
        "runtime.spec_ngram_draft_tokens" => cfg.runtime.spec_ngram_draft_tokens = as_u32(v, key)?,
        "runtime.spec_ngram_min_match" => cfg.runtime.spec_ngram_min_match = as_u32(v, key)?,
        "runtime.spec_ngram_max_archive" => cfg.runtime.spec_ngram_max_archive = as_usize(v, key)?,
        "runtime.spec_cal_ewma_weight" => cfg.runtime.spec_cal_ewma_weight = as_f64(v, key)?,
        "runtime.spec_cal_per_draft_cost" => cfg.runtime.spec_cal_per_draft_cost = as_f64(v, key)?,
        "runtime.spec_cal_proposal_cost" => cfg.runtime.spec_cal_proposal_cost = as_f64(v, key)?,
        "runtime.spec_cal_verify_cost" => cfg.runtime.spec_cal_verify_cost = as_f64(v, key)?,
        "runtime.sampling_default_temp" => cfg.runtime.sampling_default_temp = as_f32(v, key)?,
        "runtime.sampling_default_top_k" => cfg.runtime.sampling_default_top_k = as_i32(v, key)?,
        "runtime.sampling_default_top_p" => cfg.runtime.sampling_default_top_p = as_f32(v, key)?,
        "runtime.sampling_max_top_k_bound" => {
            cfg.runtime.sampling_max_top_k_bound = as_i32(v, key)?
        }
        "runtime.fast_paths" => cfg.runtime.fast_paths = as_string_list(v, key)?,
        "product.cli_default_max_new" => cfg.product.cli_default_max_new = as_u32(v, key)?,
        "product.cli_default_max_context" => cfg.product.cli_default_max_context = as_u32(v, key)?,
        "product.cli_default_kv_capacity" => cfg.product.cli_default_kv_capacity = as_u32(v, key)?,
        "product.serve_default_max_context" => {
            cfg.product.serve_default_max_context = as_u32(v, key)?
        }
        "product.serve_default_kv_capacity" => {
            cfg.product.serve_default_kv_capacity = as_u32(v, key)?
        }
        "product.serve_default_port" => cfg.product.serve_default_port = as_u16(v, key)?,
        "serving.max_request_bytes" => cfg.serving.max_request_bytes = as_usize(v, key)?,
        "serving.response_store_max_records" => {
            cfg.serving.response_store_max_records = as_usize(v, key)?
        }
        "serving.response_store_max_bytes" => {
            cfg.serving.response_store_max_bytes = as_usize(v, key)?
        }
        "serving.default_max_completion_tokens" => {
            cfg.serving.default_max_completion_tokens = as_u32(v, key)?
        }
        "serving.default_tool_search_limit" => {
            cfg.serving.default_tool_search_limit = as_usize(v, key)?
        }
        "serving.compact_default_keep_recent" => {
            cfg.serving.compact_default_keep_recent = as_usize(v, key)?
        }
        "serving.compact_context_margin_tokens" => {
            cfg.serving.compact_context_margin_tokens = as_usize(v, key)?
        }
        "serving.compact_default_summary_tokens" => {
            cfg.serving.compact_default_summary_tokens = as_u32(v, key)?
        }
        "serving.tool_loop_max_identical_repeats" => {
            cfg.serving.tool_loop_max_identical_repeats = as_usize(v, key)?
        }
        "serving.tool_loop_max_turns" => cfg.serving.tool_loop_max_turns = as_usize(v, key)?,
        "serving.tool_loop_max_cycle_period" => {
            cfg.serving.tool_loop_max_cycle_period = as_usize(v, key)?
        }
        "serving.tool_bm25_k1" => cfg.serving.tool_bm25_k1 = as_f64(v, key)?,
        "serving.tool_bm25_b" => cfg.serving.tool_bm25_b = as_f64(v, key)?,
        "serving.tool_bm25_name_boost" => cfg.serving.tool_bm25_name_boost = as_f64(v, key)?,
        "serving.tool_regex_max_nfa_ops" => cfg.serving.tool_regex_max_nfa_ops = as_usize(v, key)?,
        "serving.tool_regex_max_steps" => cfg.serving.tool_regex_max_steps = as_usize(v, key)?,
        "serving.citation_max_sentence_codepoints" => {
            cfg.serving.citation_max_sentence_codepoints = as_usize(v, key)?
        }
        "serving.citation_min_direct_match_bytes" => {
            cfg.serving.citation_min_direct_match_bytes = as_usize(v, key)?
        }
        "launcher.default_host" => cfg.launcher.default_host = as_string(v, key)?,
        "launcher.default_port" => cfg.launcher.default_port = as_u16(v, key)?,
        "launcher.scan_depth" => cfg.launcher.scan_depth = as_u32(v, key)?,
        "launcher.drain_timeout_s" => cfg.launcher.drain_timeout_s = as_u32(v, key)?,
        "launcher.load_timeout_s" => cfg.launcher.load_timeout_s = as_u32(v, key)?,
        "launcher.stop_timeout_s" => cfg.launcher.stop_timeout_s = as_u32(v, key)?,
        "launcher.download_connections" => cfg.launcher.download_connections = as_u32(v, key)?,
        "launcher.download_max_retries" => cfg.launcher.download_max_retries = as_u32(v, key)?,
        "launcher.download_retry_backoff_ms" => {
            cfg.launcher.download_retry_backoff_ms = as_u64(v, key)?
        }
        "launcher.download_sha256_chunk_bytes" => {
            cfg.launcher.download_sha256_chunk_bytes = as_usize(v, key)?
        }
        "launcher.hang_timeout_s" => cfg.launcher.hang_timeout_s = as_u32(v, key)?,
        "launcher.stall_timeout_s" => cfg.launcher.stall_timeout_s = as_u32(v, key)?,
        "launcher.load_ram_floor_mib" => cfg.launcher.load_ram_floor_mib = as_u32(v, key)?,
        "launcher.proxy_max_request_bytes" => {
            cfg.launcher.proxy_max_request_bytes = as_usize(v, key)?
        }
        "launcher.http_connect_timeout_secs" => {
            cfg.launcher.http_connect_timeout_secs = as_u64(v, key)?
        }
        "launcher.watchdog_tick_ms" => cfg.launcher.watchdog_tick_ms = as_u64(v, key)?,
        "launcher.child_logs_cap" => cfg.launcher.child_logs_cap = as_usize(v, key)?,
        "launcher.telemetry_history_cap" => cfg.launcher.telemetry_history_cap = as_usize(v, key)?,
        "launcher.event_store_cap" => cfg.launcher.event_store_cap = as_usize(v, key)?,
        "launcher.activity_cap" => cfg.launcher.activity_cap = as_usize(v, key)?,
        "launcher.sse_usage_tail_cap" => cfg.launcher.sse_usage_tail_cap = as_usize(v, key)?,
        "launcher.crash_loop_window_secs" => cfg.launcher.crash_loop_window_secs = as_u64(v, key)?,
        "launcher.crash_loop_max_restarts" => {
            cfg.launcher.crash_loop_max_restarts = as_usize(v, key)?
        }
        "tools.quantize_threads" => cfg.tools.quantize_threads = as_usize(v, key)?,
        "tools.bench_gpu_copy_bytes" => cfg.tools.bench_gpu_copy_bytes = as_usize(v, key)?,
        "tools.bench_gpu_warmup_iters" => cfg.tools.bench_gpu_warmup_iters = as_usize(v, key)?,
        "tools.bench_infer_prompt_tokens" => cfg.tools.bench_infer_prompt_tokens = as_u32(v, key)?,
        "tools.bench_infer_max_new" => cfg.tools.bench_infer_max_new = as_u32(v, key)?,
        "tools.perplexity_context" => cfg.tools.perplexity_context = as_u32(v, key)?,
        "tools.perplexity_stride" => cfg.tools.perplexity_stride = as_u32(v, key)?,
        "tools.perplexity_prefill_chunk" => cfg.tools.perplexity_prefill_chunk = as_u32(v, key)?,
        "tools.certify_context" => cfg.tools.certify_context = as_u32(v, key)?,
        "scripts.probe_timeout_secs" => cfg.scripts.probe_timeout_secs = as_u32(v, key)?,
        "scripts.webui_npm_timeout_secs" => cfg.scripts.webui_npm_timeout_secs = as_u32(v, key)?,
        "scripts.verify_help_timeout_secs" => {
            cfg.scripts.verify_help_timeout_secs = as_u32(v, key)?
        }
        "scripts.cargo_metadata_timeout_secs" => {
            cfg.scripts.cargo_metadata_timeout_secs = as_u32(v, key)?
        }
        "scripts.build_redraw_interval_ms" => {
            cfg.scripts.build_redraw_interval_ms = as_u64(v, key)?
        }
        "scripts.stop_child_timeout_secs" => cfg.scripts.stop_child_timeout_secs = as_f64(v, key)?,
        "scripts.http_ready_probe_timeout_secs" => {
            cfg.scripts.http_ready_probe_timeout_secs = as_f64(v, key)?
        }
        "scripts.serve_ready_timeout_secs" => {
            cfg.scripts.serve_ready_timeout_secs = as_f64(v, key)?
        }
        "scripts.launcher_ready_timeout_secs" => {
            cfg.scripts.launcher_ready_timeout_secs = as_f64(v, key)?
        }
        "scripts.tui_max_box_width" => cfg.scripts.tui_max_box_width = as_usize(v, key)?,
        _ => {
            return Err(CoreError::InvalidArgument(format!(
                "unknown tunable key: {key}"
            )));
        }
    }
    Ok(())
}
