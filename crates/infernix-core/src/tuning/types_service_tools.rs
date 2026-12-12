//! Product, serving, launcher, CLI tools, and launch-script tunable configuration schemas.

use serde::{Deserialize, Serialize};

/// Tier-4 CLI and server option default tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProductTuning {
    pub cli_default_max_new: u32,
    pub cli_default_max_context: u32,
    pub cli_default_kv_capacity: u32,
    pub serve_default_max_context: u32,
    pub serve_default_kv_capacity: u32,
    pub serve_default_port: u16,
}

impl Default for ProductTuning {
    fn default() -> Self {
        Self {
            cli_default_max_new: 128,
            cli_default_max_context: 2048,
            cli_default_kv_capacity: 2048,
            serve_default_max_context: 8192,
            serve_default_kv_capacity: 8192,
            serve_default_port: 1337,
        }
    }
}

/// Tier-5 HTTP serving, response store, compaction, tool-loop/BM25/regex, and citation tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServingTuning {
    pub max_request_bytes: usize,
    pub response_store_max_records: usize,
    pub response_store_max_bytes: usize,
    pub default_max_completion_tokens: u32,
    pub default_tool_search_limit: usize,
    pub compact_default_keep_recent: usize,
    pub compact_context_margin_tokens: usize,
    pub compact_default_summary_tokens: u32,
    pub tool_loop_max_identical_repeats: usize,
    pub tool_loop_max_turns: usize,
    pub tool_loop_max_cycle_period: usize,
    pub tool_bm25_k1: f64,
    pub tool_bm25_b: f64,
    pub tool_bm25_name_boost: f64,
    pub tool_regex_max_nfa_ops: usize,
    pub tool_regex_max_steps: usize,
    pub citation_max_sentence_codepoints: usize,
    pub citation_min_direct_match_bytes: usize,
}

impl Default for ServingTuning {
    fn default() -> Self {
        Self {
            max_request_bytes: 384 << 20,
            response_store_max_records: 1024,
            response_store_max_bytes: 256 << 20,
            default_max_completion_tokens: 128,
            default_tool_search_limit: 5,
            compact_default_keep_recent: 2,
            compact_context_margin_tokens: 8,
            compact_default_summary_tokens: 128,
            tool_loop_max_identical_repeats: 3,
            tool_loop_max_turns: 16,
            tool_loop_max_cycle_period: 4,
            tool_bm25_k1: 1.5,
            tool_bm25_b: 0.75,
            tool_bm25_name_boost: 2.0,
            tool_regex_max_nfa_ops: 4096,
            tool_regex_max_steps: 200_000,
            citation_max_sentence_codepoints: 1000,
            citation_min_direct_match_bytes: 12,
        }
    }
}

/// Tier-5 launcher supervisor, downloader, proxy, telemetry, and event-store tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LauncherTuning {
    pub default_host: String,
    pub default_port: u16,
    pub scan_depth: u32,
    pub drain_timeout_s: u32,
    pub load_timeout_s: u32,
    pub stop_timeout_s: u32,
    pub download_connections: u32,
    pub download_max_retries: u32,
    pub download_retry_backoff_ms: u64,
    pub download_sha256_chunk_bytes: usize,
    pub hang_timeout_s: u32,
    pub stall_timeout_s: u32,
    pub load_ram_floor_mib: u32,
    pub proxy_max_request_bytes: usize,
    pub http_connect_timeout_secs: u64,
    pub watchdog_tick_ms: u64,
    pub child_logs_cap: usize,
    pub telemetry_history_cap: usize,
    pub event_store_cap: usize,
    pub activity_cap: usize,
    pub sse_usage_tail_cap: usize,
    pub crash_loop_window_secs: u64,
    pub crash_loop_max_restarts: usize,
}

impl Default for LauncherTuning {
    fn default() -> Self {
        Self {
            default_host: "127.0.0.1".to_owned(),
            default_port: 1234,
            scan_depth: 3,
            drain_timeout_s: 30,
            load_timeout_s: 600,
            stop_timeout_s: 15,
            download_connections: 4,
            download_max_retries: 3,
            download_retry_backoff_ms: 500,
            download_sha256_chunk_bytes: 64 * 1024,
            hang_timeout_s: 120,
            stall_timeout_s: 60,
            load_ram_floor_mib: 1024,
            proxy_max_request_bytes: 384 << 20,
            http_connect_timeout_secs: 10,
            watchdog_tick_ms: 2000,
            child_logs_cap: 2000,
            telemetry_history_cap: 300,
            event_store_cap: 1000,
            activity_cap: 200,
            sse_usage_tail_cap: 8192,
            crash_loop_window_secs: 900,
            crash_loop_max_restarts: 3,
        }
    }
}

/// Tier-7 CLI tool (`infernix-tools`, `infernix-perplexity`, `infernix-certify`) tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsTuning {
    pub quantize_threads: usize,
    pub bench_gpu_copy_bytes: usize,
    pub bench_gpu_warmup_iters: usize,
    pub bench_infer_prompt_tokens: u32,
    pub bench_infer_max_new: u32,
    pub perplexity_context: u32,
    pub perplexity_stride: u32,
    pub perplexity_prefill_chunk: u32,
    pub certify_context: u32,
}

impl Default for ToolsTuning {
    fn default() -> Self {
        Self {
            quantize_threads: 0,
            bench_gpu_copy_bytes: 64 << 20,
            bench_gpu_warmup_iters: 1,
            bench_infer_prompt_tokens: 128,
            bench_infer_max_new: 64,
            perplexity_context: 4096,
            perplexity_stride: 2048,
            perplexity_prefill_chunk: 1024,
            certify_context: 512,
        }
    }
}

/// Launch script (`launch.sh`, `scripts/launch_runner.py`, `launch_probes.py`, `launch_tui.py`) tunables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScriptsTuning {
    pub probe_timeout_secs: u32,
    pub webui_npm_timeout_secs: u32,
    pub verify_help_timeout_secs: u32,
    pub cargo_metadata_timeout_secs: u32,
    pub build_redraw_interval_ms: u64,
    pub stop_child_timeout_secs: f64,
    pub http_ready_probe_timeout_secs: f64,
    pub serve_ready_timeout_secs: f64,
    pub launcher_ready_timeout_secs: f64,
    pub tui_max_box_width: usize,
}

impl Default for ScriptsTuning {
    fn default() -> Self {
        Self {
            probe_timeout_secs: 8,
            webui_npm_timeout_secs: 180,
            verify_help_timeout_secs: 10,
            cargo_metadata_timeout_secs: 20,
            build_redraw_interval_ms: 80,
            stop_child_timeout_secs: 15.0,
            http_ready_probe_timeout_secs: 0.4,
            serve_ready_timeout_secs: 600.0,
            launcher_ready_timeout_secs: 30.0,
            tui_max_box_width: 96,
        }
    }
}
