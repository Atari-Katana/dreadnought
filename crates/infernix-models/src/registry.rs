//! Model architecture registry matching `src/models/registry.h/.cpp`.

use crate::error::{ModelError, ModelResult};

/// Supported Infernix model architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Architecture {
    Qwen3_5,
    Qwen3_5Moe,
    Qwen4,
    Inkling2Loop,
}

/// Resolves an `(architecture, model_type)` pair from a component's JSON config.
pub fn resolve_architecture(architecture: &str, model_type: &str) -> ModelResult<Architecture> {
    match (architecture, model_type) {
        ("Qwen3_5ForCausalLM", "qwen3_5_text") => Ok(Architecture::Qwen3_5),
        ("Qwen3_5MoeForCausalLM", "qwen3_5_moe_text") => Ok(Architecture::Qwen3_5Moe),
        ("Qwen4ExpForCausalLM", "qwen4_exp_text") | ("Qwen4MoeForCausalLM", "qwen4_moe_text") => {
            Ok(Architecture::Qwen4)
        }
        ("Inkling2LoopForCausalLM", "inkling2_loop_text") => Ok(Architecture::Inkling2Loop),
        _ => Err(ModelError::UnsupportedArchitecture(format!(
            "unsupported architecture/config pair {architecture}/{model_type}"
        ))),
    }
}

/// Canonical HuggingFace architecture class string for `arch`.
pub const fn architecture_name(arch: Architecture) -> &'static str {
    match arch {
        Architecture::Qwen3_5 => "Qwen3_5ForCausalLM",
        Architecture::Qwen3_5Moe => "Qwen3_5MoeForCausalLM",
        Architecture::Qwen4 => "Qwen4ExpForCausalLM",
        Architecture::Inkling2Loop => "Inkling2LoopForCausalLM",
    }
}
