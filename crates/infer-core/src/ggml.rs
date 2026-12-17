//! Block geometry and predicates for verbatim GGML (GGUF) formats (`src/core/ggml_format.h`).

use crate::weight::{QType, QuantLayout};

/// Returns `true` if `q` is one of the 13 GGML block formats.
pub const fn is_ggml(q: QType) -> bool {
    matches!(
        q,
        QType::GgmlQ2_0
            | QType::GgmlQ4K
            | QType::GgmlQ5K
            | QType::GgmlQ6K
            | QType::GgmlIq2S
            | QType::GgmlIq3Xxs
            | QType::GgmlIq3S
            | QType::GgmlIq4Xs
            | QType::GgmlIq4Nl
            | QType::GgmlQ8_0
            | QType::GgmlIq2Xxs
            | QType::GgmlIq2Xs
            | QType::GgmlQ5_0
    )
}

/// Formats decoded in routed-expert banks only, not dense matrices.
pub const fn is_ggml_expert_only(q: QType) -> bool {
    matches!(q, QType::GgmlIq2Xxs | QType::GgmlIq2Xs | QType::GgmlQ5_0)
}

/// Valid down-projection formats in GGML expert banks.
pub const fn is_ggml_expert_down(q: QType) -> bool {
    matches!(q, QType::GgmlIq4Nl | QType::GgmlQ2_0 | QType::GgmlQ5_0)
}

/// Valid gate/up-projection formats in GGML expert banks.
pub const fn is_ggml_expert_gate_up(q: QType) -> bool {
    matches!(
        q,
        QType::GgmlIq2Xxs
            | QType::GgmlIq2Xs
            | QType::GgmlIq2S
            | QType::GgmlIq3Xxs
            | QType::GgmlIq3S
            | QType::GgmlIq4Xs
    )
}

/// Elements per block along K (`0` for non-GGML formats).
pub const fn ggml_block_elems(q: QType) -> u32 {
    match q {
        QType::GgmlQ2_0 => 64,
        QType::GgmlIq4Nl | QType::GgmlQ8_0 | QType::GgmlQ5_0 => 32,
        QType::GgmlQ4K
        | QType::GgmlQ5K
        | QType::GgmlQ6K
        | QType::GgmlIq2Xxs
        | QType::GgmlIq2Xs
        | QType::GgmlIq2S
        | QType::GgmlIq3Xxs
        | QType::GgmlIq3S
        | QType::GgmlIq4Xs => 256,
        _ => 0,
    }
}

/// Physical byte size per block (`0` for non-GGML formats).
pub const fn ggml_block_bytes(q: QType) -> u32 {
    match q {
        QType::GgmlQ2_0 | QType::GgmlIq4Nl => 18,
        QType::GgmlQ5_0 => 22,
        QType::GgmlQ8_0 => 34,
        QType::GgmlQ4K => 144,
        QType::GgmlQ5K => 176,
        QType::GgmlQ6K => 210,
        QType::GgmlIq2Xxs => 66,
        QType::GgmlIq2Xs => 74,
        QType::GgmlIq2S => 82,
        QType::GgmlIq3Xxs => 98,
        QType::GgmlIq3S => 110,
        QType::GgmlIq4Xs => 136,
        _ => 0,
    }
}

/// Down-projection format selected by a GGML expert-bank layout.
pub const fn ggml_expert_down_format(layout: QuantLayout) -> QType {
    match layout {
        QuantLayout::GgmlExpertIq4Nl => QType::GgmlIq4Nl,
        QuantLayout::GgmlExpertQ2_0 => QType::GgmlQ2_0,
        QuantLayout::GgmlExpertQ5_0 => QType::GgmlQ5_0,
        _ => QType::Fp32,
    }
}

/// True if `layout` is one of the three GGML routed-expert bank layouts.
pub const fn is_ggml_expert_layout(layout: QuantLayout) -> bool {
    matches!(
        layout,
        QuantLayout::GgmlExpertIq4Nl | QuantLayout::GgmlExpertQ2_0 | QuantLayout::GgmlExpertQ5_0
    )
}
