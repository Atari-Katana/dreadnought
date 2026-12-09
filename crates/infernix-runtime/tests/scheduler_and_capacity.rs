//! Integration tests for FastPaths, sampling resolution/filtering, KV capacity sizing,
//! and bounded FIFO / fairness / preemption scheduling (`crates/infernix-runtime`).

use std::collections::{HashSet, VecDeque};

use infernix_runtime::fast_paths::FastPath;
use infernix_runtime::kv_capacity::{
    SequenceCapacityCurve, kv_available_bytes, largest_fitting_context,
    planned_offload_start_device_bytes, planned_start_device_bytes, resolve_kv_capacity,
    resolve_kv_capacity_beside,
};
use infernix_runtime::sampling::{resolve_sampling, sample_next_token};
use infernix_runtime::scheduler::{RequestSlotState, ScheduledRequest, Scheduler};
use infernix_runtime::types::{
    KvCapacityMode, KvCapacityPolicy, LogitsDtype, ModelSamplingDefaults, ReasoningBan,
    ResolvedSamplingParameters, SamplingMode, SamplingOverrides, SamplingPreset,
};

#[test]
fn all_47_fast_paths_roundtrip_uniquely() {
    assert_eq!(FastPath::ALL.len(), 47);
    let mut seen = HashSet::new();
    for fp in FastPath::ALL {
        let name = fp.as_str();
        assert!(seen.insert(name), "duplicate fast-path name {name}");
        assert_eq!(FastPath::parse(name), Some(fp));
    }
    assert_eq!(FastPath::parse("nonexistent-path"), None);
}

#[test]
fn sampling_resolution_penalties_masking_and_gumbel_determinism() {
    let defaults = ModelSamplingDefaults {
        standard: SamplingPreset {
            temperature: 0.7,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.05,
            presence_penalty: 1.5,
            frequency_penalty: 0.5,
        },
        thinking: SamplingPreset::default(),
        coding: SamplingPreset::default(),
        full_vocabulary: false,
    };
    let constrained = resolve_sampling(
        defaults,
        SamplingMode::Default,
        SamplingOverrides::default(),
        true,
        false,
        LogitsDtype::Fp32,
    )
    .unwrap();
    assert_eq!(constrained.top_k, 20);
    assert_eq!(constrained.presence_penalty, 0.0);
    assert_eq!(constrained.frequency_penalty, 0.0);

    let explicit_override = resolve_sampling(
        defaults,
        SamplingMode::Default,
        SamplingOverrides {
            presence_penalty: Some(0.8),
            ..SamplingOverrides::default()
        },
        true,
        false,
        LogitsDtype::Bf16,
    )
    .unwrap();
    assert!((explicit_override.presence_penalty - 0.8).abs() < 1e-6);

    // Greedy tie-break picks lowest token id and respects grammar mask & reasoning ban.
    let logits = [1.0f32, 3.0, 3.0, 2.5, 4.0];
    let greedy = ResolvedSamplingParameters::default();
    let (tok, _) = sample_next_token(&logits, &greedy, &[], None, None, 0).unwrap();
    assert_eq!(tok, 4);

    // Mask out token 4 -> tie between 1 and 2 resolves to 1.
    let mask = [0b01111u32];
    let (tok_masked, _) = sample_next_token(&logits, &greedy, &[], Some(&mask), None, 0).unwrap();
    assert_eq!(tok_masked, 1);

    // Reasoning ban hides token 1 (withheld) -> picks 2.
    let ban = ReasoningBan {
        close: 0,
        ends: [-1, -1],
        withheld: 1,
    };
    let (tok_ban, _) = sample_next_token(&logits, &greedy, &[], Some(&mask), Some(ban), 0).unwrap();
    assert_eq!(tok_ban, 2);

    // Repetition penalties penalize token 4 below token 1.
    let pen = ResolvedSamplingParameters {
        presence_penalty: 1.5,
        frequency_penalty: 1.0,
        ..ResolvedSamplingParameters::default()
    };
    let (tok_pen, _) = sample_next_token(&logits, &pen, &[4], None, None, 0).unwrap();
    assert_eq!(tok_pen, 1);

    // Stochastic Gumbel-max sampling is deterministic for identical seed.
    let gumbel = ResolvedSamplingParameters {
        temperature: 0.8,
        top_k: 4,
        top_p: 0.95,
        seed: 42,
        gumbel_max: true,
        ..ResolvedSamplingParameters::default()
    };
    let (g1, _) = sample_next_token(&logits, &gumbel, &[], None, None, 99).unwrap();
    let (g2, _) = sample_next_token(&logits, &gumbel, &[], None, None, 99).unwrap();
    assert_eq!(g1, g2);
}

#[test]
fn kv_capacity_sizing_driver_pages_and_binary_search() {
    let curve = SequenceCapacityCurve {
        main_page_tokens: 64,
        minimum_main_page_groups: 2,
        maximum_main_page_groups: 32,
        minimum_device_reservation_bytes: 128 << 20,
        bytes_per_additional_main_page_group: 16 << 20,
    };
    let res =
        resolve_kv_capacity(KvCapacityPolicy::automatic(), &curve, 512 << 20, 64 << 20).unwrap();
    assert_eq!(res.mode, KvCapacityMode::Automatic);
    // 512 - 64 = 448 MiB -> 128 + 20 * 16 = 448 MiB -> 2 + 20 = 22 groups = 1408 tokens.
    assert_eq!(res.main_page_groups, 22);
    assert_eq!(res.resolved_tokens, 1408);

    // Beside with insufficient growth fails cleanly.
    assert!(
        resolve_kv_capacity_beside(
            KvCapacityPolicy::explicit_capacity(1408),
            &curve,
            300 << 20,
            64 << 20,
            &res,
            10
        )
        .is_none()
    );

    // WDDM budget cap honors margin without double-subtracting automatic headroom.
    let avail = kv_available_bytes(true, 1000, Some(600), 100, 150);
    assert_eq!(avail, 550);

    // 2 MiB driver page accounting.
    assert_eq!(planned_start_device_bytes(&[1, (2 << 20) + 1]), 8 << 20);
    assert_eq!(
        planned_offload_start_device_bytes(&[512 << 10, (2 << 20) + 1]),
        8 << 20
    );

    // Largest fitting context binary search.
    let found = largest_fitting_context(10_000, 4096, |ctx| ctx <= 6144);
    assert_eq!(found, Some(6144));
    assert_eq!(largest_fitting_context(100, 50, |_| false), None);
}

fn make_req(id: u64, decision: bool, rem: u32, replay: u32) -> ScheduledRequest {
    ScheduledRequest {
        id,
        is_decision: decision,
        admission_bypasses: 0,
        state: RequestSlotState::Prefilling,
        prefill_remaining_tokens: rem,
        pause_replay_tokens: replay,
        materializing: false,
        recovery_pending: false,
        licensed_remaining: 128,
    }
}

#[test]
fn scheduler_decisions_fifo_bypasses_aged_prefill_and_preemption() {
    let mut sched = Scheduler::new(1_000);
    let mut fresh = VecDeque::new();
    Scheduler::enqueue(&mut fresh, make_req(1, false, 100, 0));
    Scheduler::enqueue(&mut fresh, make_req(2, false, 100, 0));
    Scheduler::enqueue(&mut fresh, make_req(3, true, 50, 0));
    // Decision jumped ahead of normal requests.
    assert_eq!(fresh[0].id, 3);
    assert_eq!(fresh[1].id, 1);

    // Bypass allowance: with concurrency=2, once req 1 is bypassed twice, passes_spent blocks younger non-head.
    fresh[1].admission_bypasses = 2;
    assert!(Scheduler::passes_spent(&fresh, 2, 2));
    sched.begin_admission_scan();
    let cands = sched.fresh_candidates(&fresh, 2);
    // Fresh front + spent req (1); req 2 is excluded because it arrives after spent req 1.
    assert!(cands.contains(&1));
    assert!(!cands.contains(&2));

    // Reserved decision lane (lane 3) takes decisions first even when general lanes are free.
    let occupied = [false, false, false, false];
    assert_eq!(
        Scheduler::free_lane(4, 1, true, |l| !occupied[l as usize]),
        Some(3)
    );
    assert_eq!(
        Scheduler::free_lane(4, 1, false, |l| !occupied[l as usize]),
        Some(0)
    );

    // Aged prefill fairness & overdue rescue past decision requests.
    let mut slots = vec![
        Some(make_req(10, false, 100, 200)),
        Some(make_req(11, true, 60, 10)),
        None,
    ];
    // Decision goes ahead while normal key = 100 >= 0.
    assert_eq!(sched.next_prefill(&slots, 3), Some(1));
    // Simulate decision waiting on lane 0 executing 220 tokens -> lane 0 key = 100 - 110 = -10 < 0 (overdue!).
    sched.prefill_executed(1, 3, &slots, 220, true);
    assert_eq!(sched.next_prefill(&slots, 3), Some(0));

    // Pressure progress turn & preemption victim prefers lowest replay cost, sparing decisions.
    let mut f2 = VecDeque::new();
    Scheduler::enqueue(&mut f2, make_req(10, false, 0, 500));
    Scheduler::enqueue(&mut f2, make_req(11, true, 0, 10));
    Scheduler::enqueue(&mut f2, make_req(12, false, 0, 50));
    for id in [10, 11, 12] {
        sched.admitted(&mut f2, id, 4, false).unwrap();
    }
    sched.require_progress(10).unwrap();
    assert_eq!(sched.progress_owner(), Some(10));
    slots[0] = Some(make_req(10, false, 0, 500));
    slots[1] = Some(make_req(11, true, 0, 10));
    slots[2] = Some(make_req(12, false, 0, 50));
    // Non-decision lane 2 is chosen before decision lane 1 even though lane 1 has smaller replay cost.
    assert_eq!(sched.preemption_victim(&slots, 3, &[]), Some(2));
    // Rotation on service completion.
    sched.served(10, 1_000);
    assert!(sched.advance_service(true, false));
    assert_eq!(sched.progress_owner(), Some(11));
}
