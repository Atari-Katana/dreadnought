//! Dependency-ordered autotuner orchestrator covering 100% of registered workspace tuners.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use infernix_core::tuning::{
    TUNING_SCHEMA_VERSION, TuningConfig, TuningProfile, all_descriptors, default_profile_path,
    install_tuning, load_profile, reset_tuning, save_profile,
};

use crate::hardware_probe::probe_hardware;
use crate::tuner_core::CORE_COMPUTE_TUNERS;
use crate::tuner_core_io::CORE_IO_TUNERS;
use crate::tuner_data_text::DATA_TEXT_TUNERS;
use crate::tuner_launcher::LAUNCHER_TUNERS;
use crate::tuner_media::MEDIA_TUNERS;
use crate::tuner_models::MODELS_TUNERS;
use crate::tuner_ops_dispatch::OPS_DISPATCH_TUNERS;
use crate::tuner_ops_kernels::OPS_KERNELS_TUNERS;
use crate::tuner_ops_sampling::OPS_SAMPLING_TUNERS;
use crate::tuner_ops_tc::OPS_TC_TUNERS;
use crate::tuner_runtime_cache::RUNTIME_CACHE_TUNERS;
use crate::tuner_runtime_exec::RUNTIME_EXEC_TUNERS;
use crate::tuner_runtime_sched::RUNTIME_SCHED_TUNERS;
use crate::tuner_serving::SERVING_TUNERS;
use crate::tuner_tools_scripts::TOOLS_SCRIPTS_TUNERS;
use crate::types::{
    AutotuneError, AutotuneReport, AutotuneRequest, AutotuneResult, RegisteredTuner, TunerContext,
};

fn all_tuners() -> Vec<RegisteredTuner> {
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(CORE_COMPUTE_TUNERS);
    out.extend_from_slice(CORE_IO_TUNERS);
    out.extend_from_slice(OPS_TC_TUNERS);
    out.extend_from_slice(OPS_DISPATCH_TUNERS);
    out.extend_from_slice(OPS_KERNELS_TUNERS);
    out.extend_from_slice(OPS_SAMPLING_TUNERS);
    out.extend_from_slice(DATA_TEXT_TUNERS);
    out.extend_from_slice(MEDIA_TUNERS);
    out.extend_from_slice(MODELS_TUNERS);
    out.extend_from_slice(RUNTIME_EXEC_TUNERS);
    out.extend_from_slice(RUNTIME_SCHED_TUNERS);
    out.extend_from_slice(RUNTIME_CACHE_TUNERS);
    out.extend_from_slice(SERVING_TUNERS);
    out.extend_from_slice(LAUNCHER_TUNERS);
    out.extend_from_slice(TOOLS_SCRIPTS_TUNERS);
    out
}

/// Returns every `tuner_id` registered in dependency execution order.
pub fn registered_tuner_ids() -> Vec<&'static str> {
    all_tuners().into_iter().map(|t| t.tuner_id).collect()
}

/// Runs empirical hardware probing and all selected domain/key tuners, persisting the winner unless `dry_run`.
pub fn run_autotune(req: &AutotuneRequest) -> AutotuneResult<AutotuneReport> {
    let t0 = Instant::now();
    let all = all_tuners();
    for desc in all_descriptors() {
        if !all.iter().any(|t| t.tuner_id == desc.tuner_id) {
            return Err(AutotuneError::InvalidArgument(format!(
                "descriptor '{}' references unregistered tuner '{}'",
                desc.key, desc.tuner_id
            )));
        }
    }
    for key in &req.keys {
        if infernix_core::tuning::find_descriptor(key).is_none() {
            return Err(AutotuneError::InvalidArgument(format!(
                "unknown tunable key '{key}'"
            )));
        }
    }

    let save_target = req.output_path.clone().or_else(default_profile_path);
    let mut cfg = if req.domains.is_empty() && req.keys.is_empty() {
        TuningConfig::default()
    } else if let Some(path) = save_target.as_ref().filter(|p| p.is_file()) {
        load_profile(path).map_or_else(|_| TuningConfig::default(), |p| p.config)
    } else {
        TuningConfig::default()
    };
    install_tuning(cfg.clone())?;

    let (hw, gpu) = probe_hardware(req.device, req.mode)?;
    let ctx = TunerContext {
        mode: req.mode,
        hw: hw.clone(),
        gpu,
        model_path: req.model_path.clone(),
        filter_keys: req.keys.clone(),
    };

    let selected_tuner_ids: Vec<String> = all_descriptors()
        .iter()
        .filter(|d| {
            (req.domains.is_empty() || req.domains.contains(&d.domain))
                && (req.keys.is_empty() || req.keys.iter().any(|k| k == d.key))
        })
        .map(|d| d.tuner_id.to_owned())
        .collect();

    let mut measurements = Vec::new();
    let mut executed_tuners = Vec::new();
    for tuner in all {
        if !selected_tuner_ids.iter().any(|id| id == tuner.tuner_id) {
            continue;
        }
        let m = (tuner.run)(&ctx, &mut cfg)?;
        cfg.validate()
            .map_err(|e| AutotuneError::InvalidArgument(e.join("; ")))?;
        install_tuning(cfg.clone())?;
        executed_tuners.push(tuner.tuner_id.to_owned());
        measurements.push(m);
    }

    let created_utc_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let profile = TuningProfile {
        schema_version: TUNING_SCHEMA_VERSION,
        created_utc_secs,
        mode: req.mode.as_str().to_owned(),
        hardware: hw.fingerprint.clone(),
        config: cfg,
        measurements,
    };

    let mut saved_path = None;
    if !req.dry_run
        && let Some(path) = save_target
    {
        save_profile(&path, &profile)?;
        saved_path = Some(path);
    }
    if req.dry_run {
        reset_tuning();
    }

    Ok(AutotuneReport {
        profile,
        hardware_measurements: hw,
        executed_tuners,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        saved_path,
        dry_run: req.dry_run,
    })
}
