//! Prometheus & JSON telemetry renderers for `/metrics`, `/monitor`, and `/slots`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_product::option_parse::{kv_cache_cli_name, speculative_backend_name};
use infernix_runtime::engine::Engine;
use serde_json::{Value, json};

pub fn unix_time_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Debug)]
pub struct ServerMetrics {
    pub start_unix: u64,
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub failed: AtomicU64,
    pub rejected: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            start_unix: unix_time_secs(),
            completed: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
        }
    }

    pub fn record_done(&self, prompt: u32, completion: u32) {
        self.completed.fetch_add(1, Ordering::Relaxed);
        self.total_prompt_tokens
            .fetch_add(u64::from(prompt), Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(u64::from(completion), Ordering::Relaxed);
    }

    pub fn record_failed(&self, cancelled: bool) {
        if cancelled {
            self.cancelled.fetch_add(1, Ordering::Relaxed);
        } else {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_rejected(&self) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, engine: &Engine) -> String {
        let st = engine.stats();
        let avail = i32::from(engine.is_available());
        format!(
            "# TYPE infernix_server_up gauge\n\
             infernix_server_up {avail}\n\
             # TYPE infernix_requests_completed_total counter\n\
             infernix_requests_completed_total {}\n\
             # TYPE infernix_requests_cancelled_total counter\n\
             infernix_requests_cancelled_total {}\n\
             # TYPE infernix_requests_failed_total counter\n\
             infernix_requests_failed_total {}\n\
             # TYPE infernix_requests_rejected_total counter\n\
             infernix_requests_rejected_total {}\n\
             # TYPE infernix_prompt_tokens_total counter\n\
             infernix_prompt_tokens_total {}\n\
             # TYPE infernix_completion_tokens_total counter\n\
             infernix_completion_tokens_total {}\n\
             # TYPE infernix_prefix_cache_hits_total counter\n\
             infernix_prefix_cache_hits_total {}\n\
             # TYPE infernix_prefix_cache_misses_total counter\n\
             infernix_prefix_cache_misses_total {}\n\
             # TYPE infernix_speculative_proposed_tokens_total counter\n\
             infernix_speculative_proposed_tokens_total {}\n\
             # TYPE infernix_speculative_accepted_tokens_total counter\n\
             infernix_speculative_accepted_tokens_total {}\n",
            self.completed.load(Ordering::Relaxed),
            self.cancelled.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
            self.rejected.load(Ordering::Relaxed),
            self.total_prompt_tokens.load(Ordering::Relaxed),
            self.total_completion_tokens.load(Ordering::Relaxed),
            st.prefix_cache_hits,
            st.prefix_cache_misses,
            st.spec_proposed_tokens,
            st.spec_accepted_tokens,
        )
    }

    pub fn render_json(&self, model_id: &str, engine: &Engine) -> Value {
        let meta = engine.metadata();
        let opts = engine.options();
        let st = engine.stats();
        json!({
            "model": model_id,
            "architecture": format!("{:?}", meta.arch),
            "kv_cache": kv_cache_cli_name(opts.kv_format),
            "speculative_backend": speculative_backend_name(opts.speculative.backend),
            "time_unix": unix_time_secs(),
            "start_time_unix": self.start_unix,
            "max_context": opts.max_context_tokens.unwrap_or(meta.max_position_embeddings),
            "max_concurrency": opts.concurrency,
            "counts": {
                "completed": self.completed.load(Ordering::Relaxed),
                "cancelled": self.cancelled.load(Ordering::Relaxed),
                "failed": self.failed.load(Ordering::Relaxed),
                "rejected": self.rejected.load(Ordering::Relaxed),
            },
            "runtime_stats": st,
        })
    }

    pub fn render_monitor(&self, engine: &Engine) -> Value {
        let slots = engine.slots_snapshot();
        let active: Vec<Value> = slots
            .iter()
            .filter(|s| s.busy)
            .map(|s| {
                json!({
                    "lane": s.lane,
                    "request_id": s.request_id,
                    "decision": s.decision,
                    "prefill_remaining": s.prefill_remaining,
                    "generated_tokens": s.generated_tokens,
                })
            })
            .collect();
        json!({
            "time_unix": unix_time_secs(),
            "slots": slots,
            "active": active,
            "stats": engine.stats(),
        })
    }

    pub fn render_slots(&self, engine: &Engine) -> (Value, bool) {
        let opts = engine.options();
        let slots = engine.slots_snapshot();
        let general = opts
            .concurrency
            .saturating_sub(opts.decision_lanes.min(opts.concurrency));
        let all_general_busy = slots.iter().take(general as usize).all(|s| s.busy);
        let arr: Vec<Value> = slots
            .iter()
            .map(|s| {
                json!({
                    "id": s.lane,
                    "is_processing": s.busy,
                    "id_task": s.request_id.map(|id| id as i64).unwrap_or(-1),
                    "n_ctx": opts.max_context_tokens.unwrap_or(engine.metadata().max_position_embeddings),
                    "speculative": opts.speculative.ngram_draft_tokens > 0,
                    "decision_only": s.lane >= general,
                    "next_token": [{ "has_next_token": s.busy }],
                })
            })
            .collect();
        (Value::Array(arr), all_general_busy)
    }
}
