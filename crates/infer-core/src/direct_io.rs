//! Positional and direct (4 KiB-aligned) file I/O abstractions for artifact
//! streaming, n-gram random block reads, and unbuffered SSD KV cache tiers.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::AtomicU64;

use crate::error::{CoreError, CoreResult};

/// Required block/buffer/offset alignment for unbuffered direct I/O (4 KiB).
pub const DIRECT_IO_ALIGNMENT: usize = 4096;

/// Returns the active tuned direct I/O alignment (at least [`DIRECT_IO_ALIGNMENT`]).
pub fn direct_io_alignment() -> usize {
    let align = crate::tuning::active_tuning().core.direct_io_alignment;
    if align.is_power_of_two() && align >= DIRECT_IO_ALIGNMENT {
        align
    } else {
        DIRECT_IO_ALIGNMENT
    }
}

pub(crate) static NEXT_SCRATCH_SERIAL: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
#[path = "direct_io_unix.rs"]
mod imp;

#[cfg(windows)]
#[path = "direct_io_win.rs"]
mod imp;

pub use imp::{DirectScratchFile, ReadOnlyFile};

/// Page-aligned (`4096`-byte) heap buffer suitable for direct I/O transfers.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuffer` exclusively owns its allocated heap region.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates a zero-initialized `len`-byte buffer aligned to [`DIRECT_IO_ALIGNMENT`].
    pub fn zeroed(len: usize) -> CoreResult<Self> {
        if len == 0 {
            return Err(CoreError::InvalidArgument(
                "AlignedBuffer length must be positive".to_string(),
            ));
        }
        let align = direct_io_alignment();
        let layout = Layout::from_size_align(len, align)
            .map_err(|e| CoreError::InvalidArgument(e.to_string()))?;
        // SAFETY: `len > 0` and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            CoreError::CapacityExhausted(format!("host alloc {len} bytes failed"))
        })?;
        Ok(Self { ptr, len, layout })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid and uniquely owned for `len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is valid and mutably borrowed for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

pub(crate) fn validate_scratch_size(bytes: u64) -> CoreResult<()> {
    if bytes == 0 || !bytes.is_multiple_of(DIRECT_IO_ALIGNMENT as u64) {
        return Err(CoreError::InvalidArgument(format!(
            "scratch size {bytes} must be a positive multiple of {DIRECT_IO_ALIGNMENT}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_direct_read(offset: u64, len: usize) -> CoreResult<()> {
    if !offset.is_multiple_of(DIRECT_IO_ALIGNMENT as u64) {
        return Err(CoreError::InvalidArgument(format!(
            "read_direct offset {offset} not {DIRECT_IO_ALIGNMENT}-byte aligned"
        )));
    }
    if !len.is_multiple_of(DIRECT_IO_ALIGNMENT) {
        return Err(CoreError::InvalidArgument(format!(
            "read_direct length {len} not {DIRECT_IO_ALIGNMENT}-byte aligned"
        )));
    }
    Ok(())
}

pub(crate) fn validate_transfer(offset: u64, len: usize, total: u64) -> CoreResult<()> {
    if !offset.is_multiple_of(DIRECT_IO_ALIGNMENT as u64)
        || len == 0
        || !len.is_multiple_of(DIRECT_IO_ALIGNMENT)
    {
        return Err(CoreError::InvalidArgument(format!(
            "transfer offset={offset} len={len} must be non-empty and {DIRECT_IO_ALIGNMENT}-aligned"
        )));
    }
    let end = offset
        .checked_add(len as u64)
        .ok_or(CoreError::Overflow("scratch transfer offset"))?;
    if end > total {
        return Err(CoreError::InvalidArgument(format!(
            "transfer [{offset}, {end}) exceeds scratch size {total}"
        )));
    }
    Ok(())
}
