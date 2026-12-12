//! Declarative catalog of every autotunable parameter across all 12 workspace domains.

#[path = "catalog_entries_core_ops.rs"]
mod entries_core_ops;
#[path = "catalog_entries_launcher.rs"]
mod entries_launcher;
#[path = "catalog_entries_media_models.rs"]
mod entries_media_models;
#[path = "catalog_entries_ops_data.rs"]
mod entries_ops_data;
#[path = "catalog_entries_runtime_a.rs"]
mod entries_runtime_a;
#[path = "catalog_entries_runtime_b.rs"]
mod entries_runtime_b;
#[path = "catalog_entries_serving.rs"]
mod entries_serving;
#[path = "catalog_entries_tools_scripts.rs"]
mod entries_tools_scripts;

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Top-level workspace domain owning a tunable parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuningDomain {
    Core,
    Ops,
    Artifact,
    Text,
    Media,
    Models,
    Runtime,
    Product,
    Serving,
    Launcher,
    Tools,
    Scripts,
}

impl TuningDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Ops => "ops",
            Self::Artifact => "artifact",
            Self::Text => "text",
            Self::Media => "media",
            Self::Models => "models",
            Self::Runtime => "runtime",
            Self::Product => "product",
            Self::Serving => "serving",
            Self::Launcher => "launcher",
            Self::Tools => "tools",
            Self::Scripts => "scripts",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "core" => Some(Self::Core),
            "ops" => Some(Self::Ops),
            "artifact" => Some(Self::Artifact),
            "text" => Some(Self::Text),
            "media" => Some(Self::Media),
            "models" => Some(Self::Models),
            "runtime" => Some(Self::Runtime),
            "product" => Some(Self::Product),
            "serving" => Some(Self::Serving),
            "launcher" => Some(Self::Launcher),
            "tools" => Some(Self::Tools),
            "scripts" => Some(Self::Scripts),
            _ => None,
        }
    }
}

/// Allowed domain and constraint metadata for a tunable parameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TunableBounds {
    Bool,
    IntRange { min: i64, max: i64 },
    UintRange { min: u64, max: u64 },
    FloatRange { min: f64, max: f64 },
    PowerOfTwoRange { min: u64, max: u64 },
    MultipleOfRange { step: u64, min: u64, max: u64 },
    Enum { options: &'static [&'static str] },
    FreeString,
    StringList,
}

/// Full metadata descriptor for one workspace tunable parameter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TunableDescriptor {
    pub key: &'static str,
    pub domain: TuningDomain,
    pub tuner_id: &'static str,
    pub bounds: TunableBounds,
    pub requires_recompile: bool,
    pub requires_restart: bool,
    pub description: &'static str,
}

pub(crate) const fn desc(
    key: &'static str,
    domain: TuningDomain,
    tuner_id: &'static str,
    bounds: TunableBounds,
    requires_recompile: bool,
    requires_restart: bool,
    description: &'static str,
) -> TunableDescriptor {
    TunableDescriptor {
        key,
        domain,
        tuner_id,
        bounds,
        requires_recompile,
        requires_restart,
        description,
    }
}

static ALL_DESCRIPTORS: OnceLock<Vec<TunableDescriptor>> = OnceLock::new();

/// Returns every tunable parameter descriptor registered in the workspace catalog.
pub fn all_descriptors() -> &'static [TunableDescriptor] {
    ALL_DESCRIPTORS.get_or_init(|| {
        let chunks: [&[TunableDescriptor]; 8] = [
            entries_core_ops::ENTRIES_CORE_OPS,
            entries_ops_data::ENTRIES_OPS_DATA,
            entries_media_models::ENTRIES_MEDIA_MODELS,
            entries_runtime_a::ENTRIES_RUNTIME_A,
            entries_runtime_b::ENTRIES_RUNTIME_B,
            entries_serving::ENTRIES_SERVING,
            entries_launcher::ENTRIES_LAUNCHER,
            entries_tools_scripts::ENTRIES_TOOLS_SCRIPTS,
        ];
        let total = chunks.iter().map(|s| s.len()).sum();
        let mut all = Vec::with_capacity(total);
        for chunk in chunks {
            all.extend_from_slice(chunk);
        }
        all
    })
}

/// Looks up a [`TunableDescriptor`] by its dotted key (e.g. `"ops.tiled_min_m"`).
pub fn find_descriptor(key: &str) -> Option<&'static TunableDescriptor> {
    all_descriptors().iter().find(|d| d.key == key)
}
