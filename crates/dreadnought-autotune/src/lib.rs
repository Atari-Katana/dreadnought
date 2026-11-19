pub mod fingerprint;
pub mod space;
pub mod store;
pub mod tuner;

pub use fingerprint::HardwareFingerprint;
pub use space::{
    bucket_batch_tokens, bucket_seq_len, generate_tile_candidates, KernelTileConfig,
    TunableOpKind, TuningKey,
};
pub use store::{AutotuneStoreError, ProfileStore, TunedProfileRecord};
pub use tuner::{AutotuneEngine, KernelBenchRunner, SweepConfig};

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::DType;
    use std::sync::Arc;
    use tokio_util::sync::CancellationToken;

    struct RooflineMockRunner;
    impl KernelBenchRunner for RooflineMockRunner {
        fn benchmark_tile(
            &self,
            _key: &TuningKey,
            cand: &KernelTileConfig,
            _warmup: usize,
            _timed: usize,
            cancel: &CancellationToken,
        ) -> Result<(f64, f64), &'static str> {
            if cancel.is_cancelled() {
                return Err("cancelled");
            }
            let split_dist = ((cand.split_k as f64) - 4.0).abs() * 9.5;
            let block_n_dist = ((cand.block_n as f64) - 64.0).abs() * 0.25;
            let warp_dist = ((cand.num_warps as f64) - 4.0).abs() * 3.0;
            let block_m_dist = ((cand.block_m as f64) - 16.0).abs() * 0.4;
            let latency_us = 18.0 + split_dist + block_n_dist + warp_dist + block_m_dist;
            let gbps = 10_000.0 / latency_us;
            Ok((latency_us, gbps))
        }
    }

    #[test]
    fn test_smem_pruning_respects_hardware_shared_memory_ceiling() {
        let mut constrained_hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
        constrained_hw.max_shared_mem_per_block = 32_768;
        let key = TuningKey::new_bucketed(
            constrained_hw.signature_hash(),
            0xDEAD_BEEF,
            TunableOpKind::RaggedPrefillGemm,
            512,
            2048,
            DType::F16,
        );
        let candidates = generate_tile_candidates(&constrained_hw, &key);
        assert!(!candidates.is_empty());
        for c in &candidates {
            assert!(
                c.estimated_smem_bytes(DType::F16) <= 32_768,
                "Candidate {c:?} exceeded 32 KiB shared memory ceiling"
            );
        }
    }

    #[test]
    fn test_miss_queue_sweep_and_persistent_redb_cold_boot_reload() {
        let tmp_path = std::env::temp_dir().join(format!(
            "dreadnought_autotune_test_{}.redb",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_path);

        let hw = HardwareFingerprint::mock_rtx_5060_ti_16gb();
        let key = TuningKey::new_bucketed(
            hw.signature_hash(),
            0xCAFE_1234,
            TunableOpKind::PagedDecodeAttention,
            3,
            6000,
            DType::F16,
        );
        assert_eq!(key.batch_bucket, 4);
        assert_eq!(key.seq_len_bucket, 8192);

        let expected_winner = {
            let store = Arc::new(ProfileStore::open(&tmp_path).unwrap());
            let engine = AutotuneEngine::new(
                hw.clone(),
                SweepConfig {
                    warmup_iters: 1,
                    timed_iters: 3,
                    max_candidates_per_key: 64,
                },
                Arc::new(RooflineMockRunner),
                Some(store),
            )
            .unwrap();

            let _fallback = engine.resolve_tile(&key);
            assert_eq!(engine.pending_miss_count(), 1);

            let cancel = CancellationToken::new();
            let tuned = engine.drain_and_tune_misses(4, &cancel).unwrap();
            assert_eq!(tuned, 1);
            assert_eq!(engine.pending_miss_count(), 0);

            let live_winner = engine.resolve_tile(&key);
            assert_eq!(live_winner.split_k, 4);
            assert_eq!(live_winner.block_n, 64);
            assert_eq!(live_winner.num_warps, 4);
            live_winner
        };

        {
            let reopened_store = Arc::new(ProfileStore::open(&tmp_path).unwrap());
            let rebooted_engine = AutotuneEngine::new(
                hw,
                SweepConfig::default(),
                Arc::new(RooflineMockRunner),
                Some(reopened_store),
            )
            .unwrap();
            assert_eq!(rebooted_engine.cached_bucket_count(), 1);
            let hydrated = rebooted_engine.resolve_tile(&key);
            assert_eq!(hydrated, expected_winner);
            assert_eq!(rebooted_engine.pending_miss_count(), 0);
        }

        let _ = std::fs::remove_file(&tmp_path);
    }
}
