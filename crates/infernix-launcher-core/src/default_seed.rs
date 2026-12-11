//! First-run default model seeding (`Qwen3.6-27B`) for `infernix-launcher`.

use std::path::Path;

use infernix_product::default_model::{
    DEFAULT_MODEL_NAME, DEFAULT_QWEN36_27B_SERVE_ARGS, resolve_default_model_path,
};

use crate::state::LauncherApp;
use crate::store::now_ms;

/// Seeds `model_dirs`, `model_configs`, `default_model`, and `autoload` on an unconfigured store
/// when the default `Qwen3.6-27B-nvfp4.infernix` artifact is present on disk.
pub fn seed_default_model_if_unconfigured(app: &LauncherApp) -> bool {
    let Some(model_path) = resolve_default_model_path() else {
        return false;
    };
    seed_default_model_from_path(app, &model_path)
}

pub fn seed_default_model_from_path(app: &LauncherApp, model_path: &Path) -> bool {
    if !model_path.is_file() {
        return false;
    }
    let Some(model_dir) = model_path.parent() else {
        return false;
    };
    let should_seed = {
        let st = app.store.lock().unwrap();
        st.config.settings.model_dirs.is_empty() && st.config.settings.default_model.is_none()
    };
    if !should_seed {
        return false;
    }

    let dir_str = model_dir.to_string_lossy().into_owned();
    {
        let mut st = app.store.lock().unwrap();
        st.config.settings.model_dirs.push(dir_str);
        let _ = st.save_config();
    }
    let snap = app.rescan_library();
    let canon_target = std::fs::canonicalize(model_path).ok();
    let matched = snap.artifacts.iter().find(|a| {
        let ap = Path::new(&a.path);
        ap == model_path
            || canon_target
                .as_ref()
                .is_some_and(|ct| std::fs::canonicalize(ap).ok().as_ref() == Some(ct))
            || a.name.eq_ignore_ascii_case("Qwen3.6-27B-nvfp4")
    });

    let Some(art) = matched else {
        return false;
    };
    let art_key = art.key.clone();
    let apply_large_model_args = art.max_position_embeddings.unwrap_or(0) >= 4096;

    {
        let mut st = app.store.lock().unwrap();
        if let Some(cfg) = st
            .config
            .model_configs
            .iter_mut()
            .find(|c| c.artifact_key == art_key)
        {
            if cfg.alias.is_none() {
                cfg.alias = Some(DEFAULT_MODEL_NAME.to_owned());
            }
            if cfg.args.is_empty() && apply_large_model_args {
                cfg.args = DEFAULT_QWEN36_27B_SERVE_ARGS
                    .iter()
                    .map(|s| (*s).to_owned())
                    .collect();
            }
            cfg.updated_at = now_ms();
        }
        if apply_large_model_args {
            st.config.settings.load_timeout_s = st.config.settings.load_timeout_s.max(600);
        }
        st.config.settings.default_model = Some(DEFAULT_MODEL_NAME.to_owned());
        st.config.settings.autoload = true;
        let _ = st.save_config();
    }
    app.rescan_library();
    app.emit_event(
        "default",
        format!(
            "configured {DEFAULT_MODEL_NAME} as default model ({})",
            model_path.display()
        ),
    );
    true
}
