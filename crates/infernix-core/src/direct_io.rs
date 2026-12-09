//! POSIX positional and direct (4 KiB-aligned) file I/O abstractions for artifact
//! streaming, n-gram random block reads, and unbuffered SSD KV cache tiers.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{CoreError, CoreResult};

/// Required block/buffer/offset alignment for `O_DIRECT` I/O (4 KiB).
pub const DIRECT_IO_ALIGNMENT: usize = 4096;

static NEXT_SCRATCH_SERIAL: AtomicU64 = AtomicU64::new(0);

/// Page-aligned (`4096`-byte) heap buffer suitable for `O_DIRECT` transfers.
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
        let layout = Layout::from_size_align(len, DIRECT_IO_ALIGNMENT)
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

/// Read-only file supporting positional `pread` and aligned `O_DIRECT` block reads.
///
/// On filesystems that refuse `O_DIRECT` (e.g. `tmpfs`, FUSE), opening transparently
/// opens buffered read-only `O_RDONLY` and preserves identical positional semantics.
pub struct ReadOnlyFile {
    file: File,
    direct_file: Option<File>,
    size_bytes: u64,
}

impl ReadOnlyFile {
    /// Opens `path` with a buffered descriptor (`O_RDONLY | O_CLOEXEC`) for arbitrary positional
    /// reads (`read_exact_at`) plus an optional `O_DIRECT` descriptor for 4 KiB-aligned `read_direct`
    /// reads (falling back only when the filesystem refuses `O_DIRECT` with `EINVAL` or `EOPNOTSUPP`).
    pub fn open(path: &Path) -> CoreResult<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| CoreError::InvalidArgument("path contains interior NUL".to_string()))?;

        // SAFETY: valid C string path and valid read-only flags.
        let buf_fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if buf_fd < 0 {
            return Err(CoreError::Io(io::Error::last_os_error()));
        }
        // SAFETY: `buf_fd` was just opened exclusively and owned here.
        let file = unsafe { File::from_raw_fd(buf_fd) };
        let meta = file.metadata()?;

        // SAFETY: valid C string path and valid `O_DIRECT` flags.
        let direct_fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECT,
            )
        };
        let direct_file = if direct_fd >= 0 {
            // SAFETY: `direct_fd` was just opened exclusively and owned here.
            Some(unsafe { File::from_raw_fd(direct_fd) })
        } else {
            let err = io::Error::last_os_error();
            let raw = err.raw_os_error().unwrap_or(0);
            if raw == libc::EINVAL || raw == libc::EOPNOTSUPP {
                None
            } else {
                return Err(CoreError::Io(err));
            }
        };

        Ok(Self {
            file,
            direct_file,
            size_bytes: meta.len(),
        })
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub fn direct_enabled(&self) -> bool {
        self.direct_file.is_some()
    }

    /// Positional read at `offset` filling up to `dst.len()` bytes (loops on `EINTR`/short reads until EOF).
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> CoreResult<usize> {
        pread_all(self.file.as_raw_fd(), offset, dst)
    }

    /// Performs a 4 KiB-aligned unbuffered read into an [`AlignedBuffer`].
    pub fn read_direct(&self, offset: u64, dst: &mut AlignedBuffer) -> CoreResult<usize> {
        if !offset.is_multiple_of(DIRECT_IO_ALIGNMENT as u64) {
            return Err(CoreError::InvalidArgument(format!(
                "read_direct offset {offset} not {DIRECT_IO_ALIGNMENT}-byte aligned"
            )));
        }
        if !dst.len().is_multiple_of(DIRECT_IO_ALIGNMENT) {
            return Err(CoreError::InvalidArgument(format!(
                "read_direct length {} not {DIRECT_IO_ALIGNMENT}-byte aligned",
                dst.len()
            )));
        }
        let target = self.direct_file.as_ref().unwrap_or(&self.file);
        pread_all(target.as_raw_fd(), offset, dst.as_mut_slice())
    }
}

/// Fixed-size unbuffered scratch file for SSD KV prefix cache storage.
pub struct DirectScratchFile {
    file: File,
    path: PathBuf,
    bytes: u64,
    direct_enabled: bool,
    read_only: bool,
}

impl DirectScratchFile {
    /// Creates an ephemeral scratch file in `dir` sized to `bytes` (positive multiple of 4 KiB).
    /// Unlinks the path immediately on POSIX so disk space frees automatically even on crash.
    pub fn create_ephemeral(dir: &Path, bytes: u64) -> CoreResult<Self> {
        validate_scratch_size(bytes)?;
        let pid = std::process::id();
        let serial = NEXT_SCRATCH_SERIAL.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("infernix-context-{pid}-{serial}.bin"));
        let (file, direct_enabled) = open_rw_direct(&path, true)?;
        let _ = std::fs::remove_file(&path);
        file.set_len(bytes)?;
        Ok(Self {
            file,
            path,
            bytes,
            direct_enabled,
            read_only: false,
        })
    }

    /// Opens or creates a persistent scratch file (`kept_file`) sized to `bytes`.
    pub fn open_kept(path: &Path, bytes: u64, read_only: bool) -> CoreResult<Self> {
        validate_scratch_size(bytes)?;
        if read_only {
            let file = OpenOptions::new().read(true).open(path)?;
            let actual = file.metadata()?.len();
            if actual != bytes {
                return Err(CoreError::InvalidArgument(format!(
                    "kept scratch file {} size {actual} != expected {bytes}",
                    path.display()
                )));
            }
            return Ok(Self {
                file,
                path: path.to_path_buf(),
                bytes,
                direct_enabled: false,
                read_only: true,
            });
        }

        let existed = path.exists();
        let (file, direct_enabled) = open_rw_direct(path, !existed)?;
        if !existed || file.metadata()?.len() != bytes {
            file.set_len(bytes)?;
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            bytes,
            direct_enabled,
            read_only: false,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn direct_enabled(&self) -> bool {
        self.direct_enabled
    }

    /// Positional aligned write into the scratch file.
    pub fn write_direct(&self, offset: u64, src: &AlignedBuffer) -> CoreResult<()> {
        if self.read_only {
            return Err(CoreError::InvalidArgument(
                "cannot write to read-only scratch file".to_string(),
            ));
        }
        validate_transfer(offset, src.len(), self.bytes)?;
        pwrite_all(self.file.as_raw_fd(), offset, src.as_slice())
    }

    /// Positional aligned read from the scratch file.
    pub fn read_direct(&self, offset: u64, dst: &mut AlignedBuffer) -> CoreResult<usize> {
        validate_transfer(offset, dst.len(), self.bytes)?;
        pread_all(self.file.as_raw_fd(), offset, dst.as_mut_slice())
    }

    /// Flushes data modifications (`sync_data`).
    pub fn flush(&self) -> CoreResult<()> {
        self.file.sync_data()?;
        Ok(())
    }
}

fn validate_scratch_size(bytes: u64) -> CoreResult<()> {
    if bytes == 0 || !bytes.is_multiple_of(DIRECT_IO_ALIGNMENT as u64) {
        return Err(CoreError::InvalidArgument(format!(
            "scratch size {bytes} must be a positive multiple of {DIRECT_IO_ALIGNMENT}"
        )));
    }
    Ok(())
}

fn validate_transfer(offset: u64, len: usize, total: u64) -> CoreResult<()> {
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

fn open_rw_direct(path: &Path, create_new: bool) -> CoreResult<(File, bool)> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| CoreError::InvalidArgument("path contains interior NUL".to_string()))?;
    let mut base_flags = libc::O_RDWR | libc::O_CLOEXEC | libc::O_CREAT;
    if create_new {
        base_flags |= libc::O_EXCL;
    }

    let mut direct_enabled = true;
    // SAFETY: valid C string path and open flags.
    let mut fd = unsafe { libc::open(c_path.as_ptr(), base_flags | libc::O_DIRECT, 0o600) };
    if fd < 0 {
        let raw = io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if raw == libc::EINVAL || raw == libc::EOPNOTSUPP {
            direct_enabled = false;
            // SAFETY: fallback open without `O_DIRECT`.
            fd = unsafe { libc::open(c_path.as_ptr(), base_flags, 0o600) };
        }
    }
    if fd < 0 {
        return Err(CoreError::Io(io::Error::last_os_error()));
    }
    // SAFETY: newly acquired owned descriptor.
    Ok((unsafe { File::from_raw_fd(fd) }, direct_enabled))
}

fn pread_all(fd: RawFd, mut offset: u64, dst: &mut [u8]) -> CoreResult<usize> {
    let mut done = 0usize;
    while done < dst.len() {
        let rem = &mut dst[done..];
        let off_i64 = i64::try_from(offset).map_err(|_| CoreError::Overflow("pread offset"))?;
        // SAFETY: `fd` is valid and `rem` provides writable initialized memory of `rem.len()` bytes.
        let n = unsafe {
            libc::pread(
                fd,
                rem.as_mut_ptr().cast::<libc::c_void>(),
                rem.len(),
                off_i64,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(CoreError::Io(err));
        }
        if n == 0 {
            break;
        }
        let read_n = n as usize;
        done += read_n;
        offset = offset
            .checked_add(read_n as u64)
            .ok_or(CoreError::Overflow("pread offset advance"))?;
    }
    Ok(done)
}

fn pwrite_all(fd: RawFd, mut offset: u64, src: &[u8]) -> CoreResult<()> {
    let mut done = 0usize;
    while done < src.len() {
        let rem = &src[done..];
        let off_i64 = i64::try_from(offset).map_err(|_| CoreError::Overflow("pwrite offset"))?;
        // SAFETY: `fd` is valid and `rem` provides readable memory of `rem.len()` bytes.
        let n =
            unsafe { libc::pwrite(fd, rem.as_ptr().cast::<libc::c_void>(), rem.len(), off_i64) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(CoreError::Io(err));
        }
        if n == 0 {
            return Err(CoreError::Io(io::Error::new(
                io::ErrorKind::WriteZero,
                "pwrite wrote 0 bytes",
            )));
        }
        let wrote = n as usize;
        done += wrote;
        offset = offset
            .checked_add(wrote as u64)
            .ok_or(CoreError::Overflow("pwrite offset advance"))?;
    }
    Ok(())
}
