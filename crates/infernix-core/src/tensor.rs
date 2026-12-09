//! Strided 4D tensor metadata descriptors (`ne[4]`, `nb[4]`), views, slicing, and permutation.

use crate::dtype::{DType, dtype_size};
use crate::error::{CoreError, CoreResult};

/// 4D tensor shape and byte-stride metadata (dimension 0 varies fastest, matching Infernix `Tensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorDesc {
    pub dtype: DType,
    pub ne: [i32; 4],
    pub nb: [i64; 4],
    pub byte_offset: usize,
}

impl TensorDesc {
    /// Builds a contiguous 4D descriptor from `shape` (missing trailing dims default to `1`).
    pub fn contiguous(dtype: DType, shape: &[i32]) -> CoreResult<Self> {
        if shape.is_empty() || shape.len() > 4 {
            return Err(CoreError::InvalidArgument(format!(
                "tensor rank must be 1..=4, got {}",
                shape.len()
            )));
        }
        let mut ne = [1i32; 4];
        for (i, &dim) in shape.iter().enumerate() {
            if dim <= 0 {
                return Err(CoreError::InvalidArgument(format!(
                    "tensor dimension {i} must be positive, got {dim}"
                )));
            }
            ne[i] = dim;
        }
        let elem_bytes = dtype_size(dtype) as i64;
        let nb0 = elem_bytes;
        let nb1 = nb0
            .checked_mul(ne[0] as i64)
            .ok_or(CoreError::Overflow("tensor stride nb1"))?;
        let nb2 = nb1
            .checked_mul(ne[1] as i64)
            .ok_or(CoreError::Overflow("tensor stride nb2"))?;
        let nb3 = nb2
            .checked_mul(ne[2] as i64)
            .ok_or(CoreError::Overflow("tensor stride nb3"))?;
        Ok(Self {
            dtype,
            ne,
            nb: [nb0, nb1, nb2, nb3],
            byte_offset: 0,
        })
    }

    /// Total number of logical elements.
    pub fn numel(&self) -> CoreResult<i64> {
        let mut total = 1i64;
        for &d in &self.ne {
            total = total
                .checked_mul(d as i64)
                .ok_or(CoreError::Overflow("tensor numel"))?;
        }
        Ok(total)
    }

    /// Total contiguous byte extent.
    pub fn bytes(&self) -> CoreResult<usize> {
        let elems = self.numel()?;
        let total = (elems as u64)
            .checked_mul(dtype_size(self.dtype) as u64)
            .ok_or(CoreError::Overflow("tensor bytes"))?;
        usize::try_from(total).map_err(|_| CoreError::Overflow("tensor bytes usize"))
    }

    /// True when elements are laid out contiguously in ascending `nb[0..4]` order.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = dtype_size(self.dtype) as i64;
        for i in 0..4 {
            if self.ne[i] > 1 && self.nb[i] != expected {
                return false;
            }
            let Some(next) = expected.checked_mul(self.ne[i] as i64) else {
                return false;
            };
            expected = next;
        }
        true
    }

    /// Reshapes a contiguous tensor without copying.
    pub fn reshape(&self, shape: &[i32]) -> CoreResult<Self> {
        if !self.is_contiguous() {
            return Err(CoreError::InvalidArgument(
                "reshape requires a contiguous tensor".into(),
            ));
        }
        let mut out = Self::contiguous(self.dtype, shape)?;
        if out.numel()? != self.numel()? {
            return Err(CoreError::InvalidArgument(format!(
                "reshape element count mismatch: {} vs {}",
                self.numel()?,
                out.numel()?
            )));
        }
        out.byte_offset = self.byte_offset;
        Ok(out)
    }

    /// Returns a sliced view along `dim` (`0..4`) covering `[start, start + len)`.
    pub fn slice(&self, dim: usize, start: i32, len: i32) -> CoreResult<Self> {
        if dim >= 4 {
            return Err(CoreError::InvalidArgument(format!(
                "slice dim {dim} out of range 0..4"
            )));
        }
        if start < 0 || len <= 0 || start + len > self.ne[dim] {
            return Err(CoreError::InvalidArgument(format!(
                "invalid slice [{start}, + {len}) on dim {dim} of size {}",
                self.ne[dim]
            )));
        }
        let shift = (start as i64)
            .checked_mul(self.nb[dim])
            .ok_or(CoreError::Overflow("slice offset"))?;
        let shift_usize =
            usize::try_from(shift).map_err(|_| CoreError::Overflow("slice offset"))?;
        let mut out = *self;
        out.ne[dim] = len;
        out.byte_offset = self
            .byte_offset
            .checked_add(shift_usize)
            .ok_or(CoreError::Overflow("slice byte_offset"))?;
        Ok(out)
    }

    /// Permutes axes by `order` (a permutation of `[0, 1, 2, 3]`).
    pub fn permute(&self, order: [usize; 4]) -> CoreResult<Self> {
        let mut seen = [false; 4];
        for &ax in &order {
            if ax >= 4 || seen[ax] {
                return Err(CoreError::InvalidArgument(format!(
                    "invalid permute order {order:?}"
                )));
            }
            seen[ax] = true;
        }
        let mut out = *self;
        for (i, &ax) in order.iter().enumerate() {
            out.ne[i] = self.ne[ax];
            out.nb[i] = self.nb[ax];
        }
        Ok(out)
    }
}
