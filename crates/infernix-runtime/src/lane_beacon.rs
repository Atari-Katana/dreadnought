//! Per-lane Activation Beacon compression and Sink/Register KV eviction orchestration.

use infernix_core::cuda::{CudaContext, CudaStream};
use infernix_core::kv_format::KvCacheStorage;

use crate::error::{RuntimeError, RuntimeResult};
use crate::model_program::{LaneState, LoadedModel};
use crate::types::GenerationRequest;

#[derive(Debug, Clone, Copy, Default)]
pub struct LaneBeaconState {
    pub ratio: usize,
    pub interval: usize,
    pub kv_sink_tokens: usize,
    pub kv_window_tokens: usize,
    pub kv_max_seq: usize,
    pub compressed_tokens: u64,
    pub kv_evictions: u64,
}

impl LaneBeaconState {
    pub const fn active(self) -> bool {
        self.ratio >= 2 || self.eviction_active()
    }

    pub const fn eviction_active(self) -> bool {
        self.kv_sink_tokens > 0 || self.kv_window_tokens > 0
    }

    pub const fn retained_slots(self) -> usize {
        self.kv_sink_tokens + self.kv_window_tokens
    }
}

pub fn resolve_lane_beacon(
    req: &mut GenerationRequest,
    model: &LoadedModel,
    max_seq: usize,
    slack: usize,
) -> Result<LaneBeaconState, RuntimeError> {
    let ratio = req.beacon_ratio.unwrap_or(model.beacon.ratio);
    if ratio == 1 {
        return Err(RuntimeError::InvalidOptions(
            "beacon_ratio must be 0 (disabled) or >= 2".into(),
        ));
    }
    if ratio >= 2 {
        if !model.has_beacon_adapter() {
            return Err(RuntimeError::InvalidOptions(
                "Activation Beacon compression requested (beacon_ratio >= 2) without a loaded --beacon-adapter sidecar".into(),
            ));
        }
        if model.kv_format != KvCacheStorage::BFloat16 {
            return Err(RuntimeError::InvalidOptions(
                "Activation Beacon compression currently requires --kv-format bf16".into(),
            ));
        }
    }

    let kv_sink_tokens = req.kv_sink_tokens.unwrap_or(model.beacon.kv_sink_tokens);
    let mut kv_window_tokens = req
        .kv_window_tokens
        .unwrap_or(model.beacon.kv_window_tokens);
    if kv_sink_tokens > 0 && kv_window_tokens == 0 {
        kv_window_tokens = max_seq
            .saturating_sub(kv_sink_tokens + slack + 8)
            .max(1);
    }

    let state = LaneBeaconState {
        ratio,
        interval: model.beacon.interval.max(ratio.max(1)),
        kv_sink_tokens,
        kv_window_tokens,
        kv_max_seq: max_seq,
        compressed_tokens: 0,
        kv_evictions: 0,
    };

    if state.active() {
        req.allow_prefix_reuse = false;
    }

    if state.eviction_active() {
        let min_needed = state.retained_slots() + 2;
        if min_needed > max_seq {
            return Err(RuntimeError::CapacityRefused(format!(
                "kv_sink+kv_window ({}) + decode headroom exceeds KV capacity ({max_seq})",
                state.retained_slots()
            )));
        }
        return Ok(state);
    }

    if ratio >= 2 {
        let p = req.prompt_tokens.len();
        let step = bounded_beacon_interval(state.interval, ratio, max_seq, 0).max(1);
        let compressed_body = if p > 1 {
            let chunks = (p - 1).div_ceil(step);
            (p - 1).div_ceil(ratio) + chunks
        } else {
            0
        };
        let min_needed = compressed_body + 1 + req.max_tokens as usize + slack;
        if min_needed > max_seq {
            return Err(RuntimeError::CapacityRefused(format!(
                "beacon-compressed prompt+max_tokens ({min_needed}) exceeds KV capacity ({max_seq})"
            )));
        }
        return Ok(state);
    }

    let needed_seq = req.prompt_tokens.len() + req.max_tokens as usize + slack;
    if needed_seq > max_seq {
        return Err(RuntimeError::CapacityRefused(format!(
            "prompt+max_tokens ({needed_seq}) exceeds configured KV capacity ({max_seq})"
        )));
    }
    Ok(state)
}

fn bounded_beacon_interval(
    configured_interval: usize,
    ratio: usize,
    max_seq: usize,
    prev_beacons: usize,
) -> usize {
    let free = max_seq.saturating_sub(prev_beacons);
    let max_raw = ((free * ratio) / (ratio + 1)).saturating_sub(1);
    configured_interval.min(max_raw)
}

/// If Activation Beacon compression applies to the next prefill interval, compresses up to
/// one interval (always leaving >= 1 trailing prompt token for final logit/sample prefill)
/// and returns `Ok(Some(consumed_tokens))`.
pub fn maybe_compress_prefill_chunk(
    beacon: &mut LaneBeaconState,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    lane_state: &mut LaneState,
    prompt_tokens: &[i32],
    cursor: usize,
    ablate: bool,
) -> RuntimeResult<Option<usize>> {
    if beacon.ratio < 2 {
        return Ok(None);
    }
    let remaining = prompt_tokens.len().saturating_sub(cursor);
    if remaining <= 1 {
        return Ok(None);
    }
    let prev = lane_state.past_len();
    let step = bounded_beacon_interval(beacon.interval, beacon.ratio, beacon.kv_max_seq, prev);
    let take = (remaining - 1).min(step);
    if take == 0 {
        return Ok(None);
    }
    let raw_slice = &prompt_tokens[cursor..cursor + take];
    let _added_beacons =
        model.compress_interval_with_beacons(ctx, stream, lane_state, raw_slice, beacon.ratio, ablate)?;
    beacon.compressed_tokens += take as u64;
    Ok(Some(take))
}

/// Computes the effective prefill chunk limit when Sink/Window KV eviction is active so
/// the chunk fits within remaining physical KV capacity before post-chunk eviction runs.
pub fn effective_prefill_chunk_max(
    beacon: LaneBeaconState,
    chunk_max: usize,
    past_len: usize,
    remaining_prompt: usize,
) -> usize {
    if !beacon.eviction_active() {
        return chunk_max.max(1);
    }
    let avail = beacon.kv_max_seq.saturating_sub(past_len).saturating_sub(1).max(1);
    if remaining_prompt <= avail {
        chunk_max.max(1)
    } else {
        chunk_max.max(1).min(avail)
    }
}

/// Evicts middle KV entries while preserving sink + recent window tokens when needed.
pub fn maybe_evict_kv(
    beacon: &mut LaneBeaconState,
    ctx: &CudaContext,
    stream: &CudaStream,
    model: &LoadedModel,
    lane_state: &mut LaneState,
    force_before_limit: bool,
) -> RuntimeResult<()> {
    if !beacon.eviction_active() {
        return Ok(());
    }
    let past_len = lane_state.past_len();
    let retained = beacon.retained_slots();
    if past_len <= retained {
        return Ok(());
    }
    let near_limit = past_len + 2 >= beacon.kv_max_seq;
    let trigger = if force_before_limit {
        near_limit || past_len >= retained + 8
    } else {
        true
    };
    if !trigger {
        return Ok(());
    }
    let after = model.evict_kv_with_sink(
        ctx,
        stream,
        lane_state,
        beacon.kv_sink_tokens,
        beacon.kv_window_tokens,
    )?;
    if after < past_len {
        beacon.kv_evictions += 1;
    }
    Ok(())
}

pub fn record_lane_stats(
    stats: &std::sync::Mutex<crate::types::RuntimeStats>,
    cancelled: bool,
    beacon: LaneBeaconState,
) {
    let mut st = stats.lock().unwrap();
    if cancelled {
        st.cancelled_requests += 1;
    } else {
        st.completed_requests += 1;
    }
    st.beacon_compressed_tokens += beacon.compressed_tokens;
    st.kv_evictions += beacon.kv_evictions;
}
