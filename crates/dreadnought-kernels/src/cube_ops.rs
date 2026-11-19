#[cfg(feature = "cube")]
use cubecl::prelude::*;

/// Pure-Rust CubeCL SwiGLU activation (`silu(gate) * up`) used inside Transformer MLP blocks.
#[cfg(feature = "cube")]
#[cube(launch_unchecked)]
pub fn cube_swiglu_f32(gate: &Array<f32>, up: &Array<f32>, out: &mut Array<f32>) {
    let idx = ABSOLUTE_POS;
    if idx < out.len() {
        let g = gate[idx];
        let silu = g / (1.0f32 + F32::exp(-g));
        out[idx] = silu * up[idx];
    }
}

/// Pure-Rust CubeCL packed `u32` FSM vocabulary logit mask kernel.
#[cfg(feature = "cube")]
#[cube(launch_unchecked)]
pub fn cube_vocab_bitmask_f32(
    logits: &mut Array<f32>,
    bitmask_words: &Array<u32>,
    vocab_size: u32,
) {
    let tok = ABSOLUTE_POS;
    if tok < vocab_size {
        let word_idx = tok / 32u32;
        let bit_idx = tok % 32u32;
        let word = bitmask_words[word_idx];
        let allowed = (word >> bit_idx) & 1u32;
        if allowed == 0u32 {
            logits[tok] = -3.4028235e38f32;
        }
    }
}
