//! Real GPU end-to-end verification of `infernix-autotune` across all 12 domains and 197 descriptors.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_autotune::{AutotuneRequest, TuneMode, registered_tuner_ids, run_autotune};
use infernix_core::tuning::{TuningValue, all_descriptors, load_profile, reset_tuning};

struct ResetGuard;
impl Drop for ResetGuard {
    fn drop(&mut self) {
        reset_tuning();
    }
}

fn temp_profile_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "infernix_at_{tag}_{}_{nanos}.json",
        std::process::id()
    ))
}

#[test]
fn all_descriptors_have_registered_tuners() {
    let registered: HashSet<&'static str> = registered_tuner_ids().into_iter().collect();
    let descs = all_descriptors();
    assert_eq!(descs.len(), 197, "expected 197 canonical descriptors");
    assert_eq!(
        registered.len(),
        44,
        "expected 44 registered tuner families"
    );

    for d in descs {
        assert!(
            registered.contains(d.tuner_id),
            "descriptor '{}' references unregistered tuner_id '{}'",
            d.key,
            d.tuner_id
        );
    }

    let used_by_descs: HashSet<&'static str> = descs.iter().map(|d| d.tuner_id).collect();
    for tid in &registered {
        assert!(
            used_by_descs.contains(tid),
            "registered tuner '{tid}' has no matching descriptors"
        );
    }
}

#[test]
fn quick_autotune_all_domains_gpu_e2e() {
    let _guard = ResetGuard;
    let out_path = temp_profile_path("quick_e2e");

    let req = AutotuneRequest {
        mode: TuneMode::Quick,
        device: 0,
        domains: Vec::new(),
        keys: Vec::new(),
        model_path: None,
        output_path: Some(out_path.clone()),
        dry_run: false,
    };

    let report = run_autotune(&req).expect("quick autotune across all 12 domains");
    assert_eq!(report.executed_tuners.len(), 44);
    assert_eq!(report.profile.measurements.len(), 44);
    assert!(!report.profile.hardware.gpu_name.is_empty());
    assert!(report.hardware_measurements.hbm_d2d_gbps > 10.0);
    assert!(report.hardware_measurements.pcie_h2d_bps > 1e8);
    assert!(report.hardware_measurements.ssd_seq_bps > 1e7);

    for m in &report.profile.measurements {
        assert!(
            m.verified_accurate,
            "tuner '{}' failed accuracy verification",
            m.tuner_id
        );
        assert!(
            !m.keys.is_empty(),
            "tuner '{}' reported empty key list",
            m.tuner_id
        );
    }

    assert!(out_path.is_file(), "saved profile file missing");
    let reloaded = load_profile(&out_path).expect("reload saved tuning profile");
    for d in all_descriptors() {
        let lhs = reloaded.config.get(d.key).expect("reloaded key");
        let rhs = report.profile.config.get(d.key).expect("report key");
        match (lhs, rhs) {
            (TuningValue::Float(a), TuningValue::Float(b)) => {
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "float mismatch for '{}': {a} vs {b}",
                    d.key
                );
            }
            (a, b) => assert_eq!(a, b, "value mismatch for '{}'", d.key),
        }
    }
    reloaded.config.validate().expect("reloaded config valid");

    let _ = std::fs::remove_file(&out_path);
}
