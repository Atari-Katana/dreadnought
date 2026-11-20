use serde::{Deserialize, Serialize};
use smallvec::{smallvec, SmallVec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F16,
    BF16,
    FP8E4M3,
    F32,
    I8,
    Q2K,
    Q3K,
    Q4KM,
    Q5K,
    Q6K,
    Q8_0,
    IQ1S,
    IQ1M,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ4XS,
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
            DType::Q2K
            | DType::Q3K
            | DType::Q4KM
            | DType::Q5K
            | DType::Q6K
            | DType::Q8_0
            | DType::IQ1S
            | DType::IQ1M
            | DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ2S
            | DType::IQ3XXS
            | DType::IQ3S
            | DType::IQ4XS => 2,
        }
    }

    /// Block element count and byte size for quantized formats, or `None` for scalar dtypes.
    #[inline]
    pub const fn quant_block_spec(self) -> Option<(usize, usize)> {
        match self {
            DType::Q8_0 => Some((32, 34)),
            DType::Q2K => Some((256, 84)),
            DType::Q3K => Some((256, 110)),
            DType::Q4KM => Some((256, 144)),
            DType::Q5K => Some((256, 176)),
            DType::Q6K => Some((256, 210)),
            DType::IQ1S => Some((256, 50)),
            DType::IQ1M => Some((256, 56)),
            DType::IQ2XXS => Some((256, 66)),
            DType::IQ2XS => Some((256, 74)),
            DType::IQ2S => Some((256, 82)),
            DType::IQ3XXS => Some((256, 98)),
            DType::IQ3S => Some((256, 110)),
            DType::IQ4XS => Some((256, 136)),
            DType::F16 | DType::BF16 | DType::FP8E4M3 | DType::F32 | DType::I8 => None,
        }
    }

    /// Exact physical byte footprint for `numel` elements, accounting for GGUF block-quantized super-blocks.
    #[inline]
    pub const fn storage_bytes_for_numel(self, numel: usize) -> Option<usize> {
        match self {
            DType::FP8E4M3 | DType::I8 => Some(numel),
            DType::F16 | DType::BF16 => Some(numel * 2),
            DType::F32 => Some(numel * 4),
            other => match other.quant_block_spec() {
                Some((block_elems, block_bytes)) => {
                    if !numel.is_multiple_of(block_elems) {
                        None
                    } else {
                        Some((numel / block_elems) * block_bytes)
                    }
                }
                None => None,
            },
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
