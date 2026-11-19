use serde::{Deserialize, Serialize};
use smallvec::{smallvec, SmallVec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F16,
    BF16,
    FP8E4M3,
    F32,
    I8,
    Q4KM,
    Q6K,
    Q8_0,
}

impl DType {
    /// Byte width per element for uncompressed/uniform KV cache formats.
    #[inline]
    pub const fn element_size_bytes(self) -> usize {
        match self {
            DType::FP8E4M3 | DType::I8 => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 => 4,
            // Block-quantized weight formats are dequantized in registers, never stored as raw KV scalars
            DType::Q4KM | DType::Q6K | DType::Q8_0 => 2,
        }
    }

    /// Exact physical byte footprint for `numel` elements, accounting for GGUF block-quantized super-blocks.
    #[inline]
    pub const fn storage_bytes_for_numel(self, numel: usize) -> Option<usize> {
        match self {
            DType::FP8E4M3 | DType::I8 => Some(numel),
            DType::F16 | DType::BF16 => Some(numel * 2),
            DType::F32 => Some(numel * 4),
            // Q8_0: 32 elements -> 34 bytes (2B f16 scale + 32 x i8 quants)
            DType::Q8_0 => {
                if numel % 32 != 0 {
                    None
                } else {
                    Some((numel / 32) * 34)
                }
            }
            // Q4_K (Q4_K_M primary tensor format): 256 elements -> 144 bytes
            // (2B d + 2B dmin + 12B packed 6-bit scales/mins + 128B 4-bit quants)
            DType::Q4KM => {
                if numel % 256 != 0 {
                    None
                } else {
                    Some((numel / 256) * 144)
                }
            }
            // Q6_K: 256 elements -> 210 bytes (128B ql + 64B qh + 16B i8 scales + 2B f16 d)
            DType::Q6K => {
                if numel % 256 != 0 {
                    None
                } else {
                    Some((numel / 256) * 210)
                }
            }
        }
    }
}

/// Stack-allocated shape descriptor (up to 4 dimensions without heap allocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape(pub SmallVec<[usize; 4]>);

impl Shape {
    pub fn new(dims: &[usize]) -> Self {
        Self(SmallVec::from_slice(dims))
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.0.iter().copied().product()
    }

    pub fn contiguous_strides(&self) -> SmallVec<[usize; 4]> {
        let mut strides = smallvec![1usize; self.0.len()];
        for i in (0..self.0.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.0[i + 1];
        }
        strides
    }
}

/// Lightweight non-owning view over device VRAM (or host mock memory in tests).
#[derive(Debug, Clone, Copy)]
pub struct DeviceSliceView {
    pub device_ptr: u64,
    pub byte_len: usize,
    pub dtype: DType,
}
