//! Integration tests for prefix cache hashing, tap planner, GDSF index, XXH3 persistence,
//! LFRU/FramePool/MissCost offload controllers, and speculative verification (`crates/infernix-runtime`).

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_core::kv_format::KvCacheStorage;
use infernix_models::kv_snapshot::KvLayerSnapshot;
use infernix_models::load_options::SpeculativeBackend;
use infernix_models::registry::Architecture;
use infernix_runtime::expert_frames::{
    FramePool, LayerSkewController, calibrate_mult_cost_params, mult_link_factor,
};
use infernix_runtime::expert_offload::{LfruPolicy, LfruStep, ResidencyEntry, ResidencyState};
use infernix_runtime::model_snapshot::HostStateSnapshot;
use infernix_runtime::prefix_hash::{
    CacheCostModel, TapHint, TapHintKind, TapPlacement, TapPlannerConfig, block_lookup_hashes,
    media_exclusion, plan_taps,
};
use infernix_runtime::prefix_index::{PrefixCacheIndex, PrefixIndexConfig, SnapshotKind};
use infernix_runtime::prefix_persist::{
    PersistedPrefixCache, PersistedSnapshotRecord, kept_ssd_file, load_prefix_cache,
    save_prefix_cache,
};
use infernix_runtime::prefix_store::HostPrefixCacheStore;
use infernix_runtime::speculative::{
    AvailableDrafters, DraftCalibration, NgramProposer, calibrated_draft_length,
    expected_draft_tokens, pair_draft_width, resolve_speculative_backend, verify_draft_chain,
};
use infernix_runtime::types::{FinishReason, ResolvedSamplingParameters, SpeculativeOptions};

#[test]
fn prefix_hash_tap_planner_and_cost_model() {
    let toks: Vec<i32> = (0..128).collect();
    let h1 = block_lookup_hashes(&toks, &[]).unwrap();
    let h2 = block_lookup_hashes(&toks, &[1, 0]).unwrap();
    assert_eq!(h1.len(), 2);
    assert_ne!(h1[0], h2[0]);

    let cost = CacheCostModel {
        chunk_seconds: 0.01,
        chunk_tokens: 64,
        token_seconds: 1e-4,
        attention_pair_seconds: 1e-7,
        call_route_fraction: 0.25,
        ..CacheCostModel::default()
    };
    assert!(cost.prefill_seconds(128, 64) > cost.prefill_seconds(0, 64));
    assert!(cost.call_seconds(64) <= cost.chunk_seconds + 1e-12);

    // Media exclusion extends at least to end of block (64 tokens).
    let excl = media_exclusion(100, 120);
    assert_eq!((excl.begin, excl.end), (100, 128));

    let taps = plan_taps(
        5000,
        0,
        &[
            TapHint {
                position: 110,
                kind: TapHintKind::Structural,
            },
            TapHint {
                position: 900,
                kind: TapHintKind::GenerationOpener,
            },
            TapHint {
                position: 4200,
                kind: TapHintKind::Explicit,
            },
        ],
        &[],
        &[excl],
        TapPlannerConfig::default(),
        true,
    );
    assert!(
        taps.iter()
            .any(|t| t.position == 4200 && t.boundary && t.placement == TapPlacement::Exact)
    );
    // Position 110 fell inside exclusion (100..128) -> moved to 100.
    assert!(taps.iter().any(|t| t.position == 100));
    assert!(taps.iter().any(|t| t.position == 4999));
}

#[test]
fn prefix_index_radix_matching_pinning_eviction_and_persist_roundtrip() {
    let mut idx = PrefixCacheIndex::new(PrefixIndexConfig {
        max_nodes: 32,
        max_snapshots: 8,
        host_slabs: 6,
        cost: CacheCostModel::default(),
    })
    .unwrap();

    let p1: Vec<i32> = (0..140).collect();
    let p2: Vec<i32> = (0..128).chain(500..520).collect();
    let s1 = idx
        .publish_snapshot(&p1, &[], SnapshotKind::Boundary, 2)
        .unwrap();
    let s2 = idx
        .publish_snapshot(&p2, &[], SnapshotKind::Tap, 2)
        .unwrap();

    let m = idx
        .match_prefix(&(0..150).collect::<Vec<_>>(), &[])
        .unwrap();
    assert_eq!(m.path.len(), 2);
    assert_eq!(m.candidates[0].frontier, 140);
    assert_eq!(idx.choose_admission(&m, 150).candidate_idx, Some(0));

    // Pinning s1 and queue-holding s2 prevents both from being evicted.
    assert!(idx.pin_path(s1));
    idx.set_queue_holds(&[s2]);
    assert!(!idx.evict_one_host_snapshot(0));
    idx.set_queue_holds(&[]);

    // Tool-call hold protects snapshot until deadline expires.
    let now_ms = 1_000_000u64;
    assert!(idx.hold_for_tool_call(s2, now_ms));
    assert!(!idx.evict_one_host_snapshot(now_ms + 1));
    assert!(idx.hold_for_next_turn(s2, now_ms));
    assert!(!idx.evict_one_host_snapshot(now_ms + 1));

    assert!(idx.evict_one_host_snapshot(now_ms + 1_000_000));
    assert_eq!(idx.snapshot_count(), 1);
    idx.unpin_path(s1);

    // Persistent file roundtrip + bitflip & fingerprint mismatch checks.
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("infernix_rt_pc_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    let pfile = dir.join("cache.bin");
    assert!(
        kept_ssd_file(&dir, &pfile)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("infernix_ssd_")
    );

    let saved = PersistedPrefixCache {
        fingerprint: "qwen35-v3-abc".into(),
        geometry: vec![64, 8, 128],
        records: vec![PersistedSnapshotRecord {
            tokens: p1.clone(),
            payload: vec![1, 2, 3, 4, 5, 6, 7, 8],
            kind: SnapshotKind::Endpoint,
            hits: 3,
        }],
    };
    save_prefix_cache(&pfile, &saved).unwrap();
    let loaded = load_prefix_cache(&pfile, "qwen35-v3-abc", &[64, 8, 128]).unwrap();
    assert_eq!(loaded, saved);
    assert!(load_prefix_cache(&pfile, "wrong-fp", &[64, 8, 128]).is_err());

    let mut corrupt = fs::read(&pfile).unwrap();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xFF;
    fs::write(&pfile, corrupt).unwrap();
    assert!(load_prefix_cache(&pfile, "qwen35-v3-abc", &[64, 8, 128]).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn offload_residency_lfru_frame_pool_and_speculative_verification() {
    let e0 = ResidencyEntry {
        state: ResidencyState::Ready,
        generation: 63,
        frame: 1234,
    };
    let w = e0.encode().unwrap();
    assert_eq!(ResidencyEntry::decode(w).unwrap(), e0);
    assert_eq!(e0.next(ResidencyState::Absent, 0).generation, 0);

    let mut lfru = LfruPolicy::new(8, 2, 4);
    let mut step = LfruStep::default();
    lfru.step(&[0, 1], 2, &mut step);
    assert_eq!(step.admitted, vec![0, 1]);
    lfru.credit(&[0], &[5.0]);
    lfru.step(&[2], 1, &mut step);
    // Only expert 2 gets admitted with count 1 vs victim 1 (count 1 at older tick).
    assert_eq!(step.victims, vec![1]);
    assert!(lfru.resident(0) && lfru.resident(2));

    let mut pool = FramePool::new(2, 2, 4);
    let f0 = pool.acquire().unwrap();
    pool.retire(f0, 10);
    assert_eq!(pool.free_count(), 1);
    pool.on_round_done(11);
    assert_eq!(pool.free_count(), 1);
    pool.on_round_done(12);
    assert_eq!(pool.free_count(), 2);

    assert!((mult_link_factor(47.9e9) - 1.0).abs() < 1e-9);
    let cost_p = calibrate_mult_cost_params(256 << 10, 27.6e9, 2.0, 10_000.0, 20_000.0, 4, 32);
    let mut skew = LayerSkewController::new(cost_p, false);
    assert!(skew.update_from_cpu_speed_ratio(0.7).pcie_expert_us < cost_p.pcie_expert_us);

    // Speculative calibration & backend selection.
    let mut cal = DraftCalibration::default();
    cal.observe(&[0.9, 0.2], 2, 1, 0.5);
    assert!(expected_draft_tokens(&cal, &[0.9, 0.2], 2) > 1.0);
    assert!(calibrated_draft_length(&cal, &[0.95, 0.9, 0.1], 3, 0.05, 0.1, 0.0) >= 1);
    assert_eq!(
        pair_draft_width(&[1.0, 1.8, 1.85], &[1.0, 1.7, 1.75], 0, 2, 0.1, 0.2),
        1
    );
    let (bk, cap) = resolve_speculative_backend(
        Architecture::Qwen3_5Moe,
        &SpeculativeOptions {
            backend_auto: true,
            draft_tokens_auto: true,
            ..SpeculativeOptions::default()
        },
        AvailableDrafters {
            has_mtp: true,
            has_dflash: true,
            has_dflash2_bundled: true,
            has_dflash2_external: false,
            has_dspark: false,
            has_dspine: false,
            offloaded_experts: false,
        },
    );
    assert_eq!((bk, cap), (SpeculativeBackend::DFlash2, 5));

    // N-gram proposer + greedy & lossless verify_draft_chain.
    let ng = NgramProposer::new(3, 4);
    let prop = ng.propose(&[1, 2, 3, 4, 5, 9, 1, 2, 3], 4);
    assert_eq!(prop, vec![4, 5, 9, 1]);

    // Target logits[5 x 5] (4 drafts + 1 bonus): prefers token 4 at step 0, rejects 5 at step 1 (picks 2).
    let logits_5x5 = vec![
        -5.0, 0.0, 0.0, 0.0, 10.0, // row 0 -> argmax 4 (matches draft 4)
        0.0, 0.0, 9.0, 0.0, 0.0, // row 1 -> argmax 2 (rejects draft 5)
        0.0, 0.0, 0.0, 0.0, 0.0, // unused row 2
        0.0, 8.0, 0.0, 0.0, 0.0, // unused row 3
        0.0, 8.0, 0.0, 0.0, 0.0, // unused row 4
    ];
    let greedy = verify_draft_chain(
        &logits_5x5,
        5,
        &prop,
        None,
        &ResolvedSamplingParameters::default(),
        &[],
        0,
        None,
        None,
    )
    .unwrap();
    assert_eq!(greedy.drafts_accepted, 1);
    assert_eq!(greedy.accepted_tokens.len(), 2);
    assert_eq!(greedy.accepted_tokens[0].0, 4);
    assert_eq!(greedy.accepted_tokens[1].0, 2);
}

fn synthetic_host_snapshot(past_len: usize, gdn_bytes: usize, kv_bytes: usize) -> HostStateSnapshot {
    HostStateSnapshot {
        past_len,
        kv_layers: vec![KvLayerSnapshot {
            storage: KvCacheStorage::BFloat16,
            n_kv_heads: 4,
            head_dim: 128,
            k_data: vec![0u8; kv_bytes / 2],
            v_data: vec![0u8; kv_bytes - (kv_bytes / 2)],
            k_scales: Vec::new(),
            v_scales: Vec::new(),
        }],
        gdn_layers: vec![(vec![0u8; gdn_bytes / 4], vec![0u8; gdn_bytes - (gdn_bytes / 4)])],
        token_history: Vec::new(),
        drafter: None,
    }
}

fn make_test_store(max_snapshots: u32, host_slabs: u32, max_bytes: u64) -> HostPrefixCacheStore {
    let idx = PrefixCacheIndex::new(PrefixIndexConfig {
        max_nodes: 2048,
        max_snapshots,
        host_slabs,
        cost: CacheCostModel::default(),
    })
    .unwrap();
    HostPrefixCacheStore::with_budget(idx, max_bytes, 0)
}

#[test]
fn prefix_store_reaps_evicted_snapshots_and_enforces_byte_budget() {
    const MIB: usize = 1024 * 1024;
    let mut store = make_test_store(16, 128, 4 * MIB as u64);

    for i in 0..100i32 {
        let toks: Vec<i32> = (0..128).map(|k| i * 1000 + k).collect();
        let snap = synthetic_host_snapshot(128, 768 * 1024, 256 * 1024);
        let reason = if i % 2 == 0 {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        };
        let sref = store.publish_endpoint(&toks, snap, reason, false, 1_000_000 + i as u64);
        assert!(sref.is_some(), "publish failed at iteration {i}");
        assert!(store.used_bytes() <= store.max_bytes());
        assert_eq!(store.stored_snapshot_count(), store.snapshot_count());
        assert!(store.stored_snapshot_count() <= 4);
    }
}

#[test]
fn prefix_store_respects_pins_and_handles_oversized_or_duplicate_snapshots() {
    const MIB: usize = 1024 * 1024;
    let mut store = make_test_store(8, 64, 2 * MIB as u64);

    let p1: Vec<i32> = (0..128).collect();
    let p2: Vec<i32> = (1000..1128).collect();
    let p3: Vec<i32> = (2000..2128).collect();

    let s1 = store
        .publish_endpoint(&p1, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1000)
        .unwrap();
    let s2 = store
        .publish_endpoint(&p2, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1001)
        .unwrap();
    assert!(store.pin_path(s1));
    assert!(store.pin_path(s2));

    // Both resident snapshots are pinned; admitting a 3rd must fail cleanly without exceeding budget.
    assert!(
        store
            .publish_endpoint(&p3, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1002)
            .is_none()
    );
    assert_eq!(store.used_bytes(), 2 * MIB as u64);
    assert_eq!(store.stored_snapshot_count(), 2);

    // Unpinning one allows admission and reaps the evicted ref cleanly.
    assert!(store.unpin_path(s1));
    let s3 = store
        .publish_endpoint(&p3, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1003)
        .unwrap();
    assert_eq!(store.used_bytes(), 2 * MIB as u64);
    assert_eq!(store.stored_snapshot_count(), store.snapshot_count());

    // Re-publishing the exact same prefix must not double-count bytes (when headroom exists,
    // no neighbor is evicted; at cap, unpinned neighbor s2 is evicted and s3 stays 1 * MIB).
    assert!(store.unpin_path(s2));
    let s3_dup = store
        .publish_endpoint(&p3, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1004)
        .unwrap();
    assert_eq!(s3_dup, s3);
    assert_eq!(store.used_bytes(), MIB as u64);
    assert_eq!(store.stored_snapshot_count(), store.snapshot_count());

    let s3_dup2 = store
        .publish_endpoint(&p3, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1005)
        .unwrap();
    assert_eq!(s3_dup2, s3);
    assert_eq!(store.used_bytes(), MIB as u64);
    assert_eq!(store.stored_snapshot_count(), 1);

    // Refill to 2 * MIB with p2 before testing oversized rejection preserves 2 * MIB.
    store
        .publish_endpoint(&p2, synthetic_host_snapshot(128, MIB, 0), FinishReason::Stop, false, 1006)
        .unwrap();
    assert_eq!(store.used_bytes(), 2 * MIB as u64);

    // Single snapshot larger than max_bytes and zero-budget store both reject without altering state.
    assert!(
        store
            .publish_endpoint(
                &(3000..3128).collect::<Vec<_>>(),
                synthetic_host_snapshot(128, 3 * MIB, 0),
                FinishReason::Stop,
                false,
                1005,
            )
            .is_none()
    );
    assert_eq!(store.used_bytes(), 2 * MIB as u64);

    let mut zero_store = make_test_store(4, 16, 0);
    assert!(
        zero_store
            .publish_endpoint(&p1, synthetic_host_snapshot(128, 1024, 0), FinishReason::Stop, false, 1000)
            .is_none()
    );
    assert_eq!(zero_store.used_bytes(), 0);
}

#[test]
fn prefix_store_stop_without_grammar_uses_short_hold_not_tool_hold() {
    let mut store = make_test_store(8, 64, 1024 * 1024);
    let now_ms = 1_000_000u64;

    let p_stop: Vec<i32> = (0..128).collect();
    store
        .publish_endpoint(
            &p_stop,
            synthetic_host_snapshot(128, 1024, 0),
            FinishReason::Stop,
            false,
            now_ms,
        )
        .unwrap();
    // next_turn_quiet_ms defaults to 150ms, so +500ms evicts plain Stop cleanly.
    assert!(store.index_mut().evict_one_host_snapshot(now_ms + 500));
    store.reap_evicted();
    assert_eq!(store.stored_snapshot_count(), 0);

    // ToolCalls and grammar-constrained Stop both keep the 30s tool_call_hold_ms.
    let p_tool: Vec<i32> = (1000..1128).collect();
    store
        .publish_endpoint(
            &p_tool,
            synthetic_host_snapshot(128, 1024, 0),
            FinishReason::ToolCalls,
            false,
            now_ms,
        )
        .unwrap();
    assert!(!store.index_mut().evict_one_host_snapshot(now_ms + 500));
    assert!(store.index_mut().evict_one_host_snapshot(now_ms + 60_000));
    store.reap_evicted();

    let p_grammar: Vec<i32> = (2000..2128).collect();
    store
        .publish_endpoint(
            &p_grammar,
            synthetic_host_snapshot(128, 1024, 0),
            FinishReason::Stop,
            true,
            now_ms,
        )
        .unwrap();
    assert!(!store.index_mut().evict_one_host_snapshot(now_ms + 500));
    assert!(store.index_mut().evict_one_host_snapshot(now_ms + 60_000));
    store.reap_evicted();
    assert_eq!(store.stored_snapshot_count(), 0);
}
