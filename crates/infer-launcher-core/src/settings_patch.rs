//! Applies partial `SettingsPatch` updates onto persisted `Settings`.

use crate::types::{Settings, SettingsPatch};

pub fn apply_settings_patch(s: &mut Settings, patch: SettingsPatch) -> bool {
    let mut rescan_needed = false;
    macro_rules! assign {
        ($field:ident) => {
            if let Some(v) = patch.$field {
                s.$field = v;
            }
        };
    }
    assign!(host);
    assign!(port);
    assign!(cors);
    assign!(allow_remote_admin);
    assign!(serve_executable);
    if let Some(v) = patch.model_dirs {
        s.model_dirs = v;
        rescan_needed = true;
    }
    if let Some(v) = patch.scan_depth {
        s.scan_depth = v;
        rescan_needed = true;
    }
    assign!(download_dir);
    assign!(child_port);
    assign!(drain_timeout_s);
    assign!(load_timeout_s);
    assign!(stop_timeout_s);
    assign!(idle_unload_min);
    assign!(model_routes);
    assign!(pin_loaded);
    assign!(llamacpp_api);
    assign!(unknown_model);
    assign!(default_model);
    assign!(autoload);
    assign!(download_connections);
    assign!(verify_downloads);
    assign!(hf_token);
    assign!(open_browser);
    assign!(persist_prefix_cache);
    assign!(log_dir);
    assign!(log_bodies);
    assign!(watchdog);
    assign!(restart_on_failure);
    assign!(hang_timeout_s);
    assign!(stall_timeout_s);
    assign!(load_ram_floor_mib);
    rescan_needed
}
