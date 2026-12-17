//! Aligned linear device-memory bump arena with peak usage tracking.

use crate::cuda::{CUdeviceptr, CudaContext, DeviceBuffer};
use crate::error::{CoreError, CoreResult};

/// Fixed-capacity GPU device arena carved with explicit alignment.
pub struct DeviceArena {
    backing: DeviceBuffer,
    used: usize,
    peak_used: usize,
}

/// Slice inside a [`DeviceArena`] (non-owning device pointer + byte length).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlice {
    pub ptr: CUdeviceptr,
    pub offset: usize,
    pub bytes: usize,
}

impl DeviceArena {
    /// Allocates a contiguous GPU arena of `capacity_bytes`.
    pub fn new(ctx: &CudaContext, capacity_bytes: usize) -> CoreResult<Self> {
        let backing = DeviceBuffer::alloc(ctx, capacity_bytes)?;
        Ok(Self {
            backing,
            used: 0,
            peak_used: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.backing.bytes()
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn peak_used(&self) -> usize {
        self.peak_used
    }

    pub fn base_ptr(&self) -> CUdeviceptr {
        self.backing.as_device_ptr()
    }

    /// Reserves `bytes` aligned up to `alignment` (must be a power of two).
    pub fn allocate(&mut self, bytes: usize, alignment: usize) -> CoreResult<ArenaSlice> {
        if !alignment.is_power_of_two() {
            return Err(CoreError::InvalidArgument(format!(
                "arena alignment must be power of two, got {alignment}"
            )));
        }
        let mask = alignment - 1;
        let offset = self
            .used
            .checked_add(mask)
            .map(|v| v & !mask)
            .ok_or(CoreError::Overflow("arena alignment"))?;
        let next = offset
            .checked_add(bytes)
            .ok_or(CoreError::Overflow("arena allocation"))?;
        if next > self.backing.bytes() {
            return Err(CoreError::CapacityExhausted(format!(
                "DeviceArena out of space: need {next} B, capacity {} B",
                self.backing.bytes()
            )));
        }
        self.used = next;
        if next > self.peak_used {
            self.peak_used = next;
        }
        Ok(ArenaSlice {
            ptr: self.backing.as_device_ptr() + offset as u64,
            offset,
            bytes,
        })
    }

    /// Resets the bump cursor to zero without freeing backing VRAM.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    pub fn reset_peak(&mut self) {
        self.peak_used = self.used;
    }
}
