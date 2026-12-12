use std::collections::HashSet;

use infernix_core::tuning::{
    TunableBounds, TuningConfig, TuningProfile, TuningValue, active_tuning, all_descriptors,
    find_descriptor, install_tuning, load_profile, reset_tuning, save_profile,
};

#[test]
fn every_descriptor_roundtrips_get_set_and_validates() {
    let mut cfg = TuningConfig::default();
    assert!(cfg.validate().is_ok(), "default config must validate");

    let descs = all_descriptors();
    assert!(
        descs.len() >= 195,
        "expected full catalog, got {}",
        descs.len()
    );

    let mut seen_keys = HashSet::new();
    for d in descs {
        assert!(seen_keys.insert(d.key), "duplicate key {}", d.key);
        assert!(
            find_descriptor(d.key).is_some(),
            "lookup failed for {}",
            d.key
        );
        let cur = cfg
            .get(d.key)
            .expect("get_value must succeed for every descriptor");
        cfg.set(d.key, cur.clone())
            .unwrap_or_else(|e| panic!("set_value roundtrip failed for {}: {e}", d.key));
        assert_eq!(cfg.get(d.key).unwrap(), cur);

        match d.bounds {
            TunableBounds::Bool => {
                let flipped = match cur {
                    TuningValue::Bool(b) => TuningValue::Bool(!b),
                    other => panic!("{} expected bool, got {other:?}", d.key),
                };
                if d.key != "core.vmm_use_recommended_granularity" {
                    cfg.set(d.key, flipped).unwrap();
                    cfg.set(d.key, cur).unwrap();
                }
            }
            TunableBounds::UintRange { .. }
            | TunableBounds::IntRange { .. }
            | TunableBounds::FloatRange { .. }
            | TunableBounds::PowerOfTwoRange { .. }
            | TunableBounds::MultipleOfRange { .. }
            | TunableBounds::Enum { .. }
            | TunableBounds::FreeString
            | TunableBounds::StringList => {}
        }
    }
}

#[test]
fn validation_rejects_invalid_tile_smem_and_bounds() {
    let mut bad = TuningConfig::default();
    bad.ops.bf16_tc_bm = 24;
    assert!(bad.validate().is_err());

    let mut smem_overflow = TuningConfig::default();
    smem_overflow.ops.bf16_tc_bm = 256;
    smem_overflow.ops.bf16_tc_bn = 256;
    smem_overflow.ops.bf16_tc_bk = 64;
    assert!(smem_overflow.validate().is_err());

    let mut bad_qbk = TuningConfig::default();
    bad_qbk.ops.quant_tc_bk = 32;
    assert!(bad_qbk.validate().is_err());

    let mut bad_threads = TuningConfig::default();
    bad_threads.ops.adapters_block_threads = 300;
    assert!(bad_threads.validate().is_err());

    let mut bad_gdn = TuningConfig::default();
    bad_gdn.ops.gdn_block_min = 512;
    bad_gdn.ops.gdn_block_max = 128;
    assert!(bad_gdn.validate().is_err());

    let mut bad_nan = TuningConfig::default();
    assert!(
        bad_nan
            .set("serving.tool_bm25_k1", TuningValue::Float(f64::NAN))
            .is_err()
    );
    bad_nan.serving.tool_bm25_k1 = f64::NAN;
    assert!(bad_nan.validate().is_err());

    let mut bad_clamp_nan = TuningConfig::default();
    bad_clamp_nan.runtime.expert_skew_clamp_max = f64::INFINITY;
    assert!(bad_clamp_nan.validate().is_err());

    let mut bad_temp = TuningConfig::default();
    bad_temp.runtime.sampling_default_temp = -0.5;
    assert!(bad_temp.validate().is_err());

    let mut bad_top_p = TuningConfig::default();
    bad_top_p.runtime.sampling_default_top_p = 1.5;
    assert!(bad_top_p.validate().is_err());
}

#[test]
fn profile_json_and_toml_roundtrip_and_install() {
    let tmp = std::env::temp_dir().join(format!("infernix_tuning_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let json_path = tmp.join("profile.json");
    let toml_path = tmp.join("profile.toml");

    let mut profile = TuningProfile {
        mode: "test".to_owned(),
        ..TuningProfile::default()
    };
    profile.config.ops.tiled_min_m = 4;
    profile.config.ops.adapters_block_threads = 512;

    save_profile(&json_path, &profile).unwrap();
    save_profile(&toml_path, &profile).unwrap();

    let loaded_json = load_profile(&json_path).unwrap();
    let loaded_toml = load_profile(&toml_path).unwrap();
    assert_eq!(loaded_json.config, profile.config);
    assert_eq!(loaded_toml.config, profile.config);

    install_tuning(profile.config.clone()).unwrap();
    assert_eq!(active_tuning().ops.tiled_min_m, 4);
    assert_eq!(active_tuning().ops.adapters_block_threads, 512);

    reset_tuning();
    assert_eq!(active_tuning().ops.tiled_min_m, 8);
    let _ = std::fs::remove_dir_all(&tmp);
}
