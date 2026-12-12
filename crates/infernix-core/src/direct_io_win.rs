//! Windows positional (`seek_read`/`seek_write`) and `FILE_FLAG_NO_BUFFERING` I/O backend.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::{
    AlignedBuffer, NEXT_SCRATCH_SERIAL, validate_direct_read, validate_scratch_size,
    validate_transfer,
};
use crate::error::{CoreError, CoreResult};

const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
const MAX_WIN_CHUNK: usize = 1usize << 30;

fn max_win_chunk() -> usize {
    let v = crate::tuning::active_tuning().core.direct_io_max_win_chunk;
    if v >= 4096 && v <= 2_147_479_552 && v.is_multiple_of(4096) {
        v
    } else {
        MAX_WIN_CHUNK
    }
}

const ERROR_INVALID_FUNCTION: i32 = 1;
const ERROR_NOT_SUPPORTED: i32 = 50;
const ERROR_INVALID_PARAMETER: i32 = 87;

fn is_no_buffering_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED | ERROR_INVALID_PARAMETER)
    )
}

/// Read-only file supporting positional `seek_read` and aligned unbuffered block reads.
///
/// Falls back transparently to buffered reads when the filesystem refuses
/// `FILE_FLAG_NO_BUFFERING`.
pub struct ReadOnlyFile {
    file: File,
    direct_file: Option<File>,
    size_bytes: u64,
}

impl ReadOnlyFile {
    /// Opens `path` with a buffered handle for arbitrary positional reads (`read_exact_at`)
    /// plus an optional `FILE_FLAG_NO_BUFFERING` handle for 4 KiB-aligned `read_direct` reads.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        let size_bytes = file.metadata()?.len();

        let direct_file = match OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
        {
            Ok(df) => Some(df),
            Err(err) if is_no_buffering_unsupported(&err) => None,
            Err(err) => return Err(CoreError::Io(err)),
        };

        Ok(Self {
            file,
            direct_file,
            size_bytes,
        })
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub fn direct_enabled(&self) -> bool {
        self.direct_file.is_some()
    }

    /// Hints sequential OS readahead (no-op on buffered Windows handles).
    pub fn advise_sequential(&self) {}

    /// Positional read at `offset` filling up to `dst.len()` bytes (loops on short reads until EOF).
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> CoreResult<usize> {
        seek_read_all(&self.file, offset, dst, dst.len())
    }

    /// Allocates and reads up to `len` bytes from `offset`, returning `(buf, bytes_read)`.
    pub fn read_vec_at(&self, offset: u64, len: usize) -> CoreResult<(Vec<u8>, usize)> {
        let mut buf = vec![0u8; len];
        let got = self.read_exact_at(offset, &mut buf)?;
        buf.truncate(got);
        Ok((buf, got))
    }

    /// Performs a 4 KiB-aligned unbuffered read into an [`AlignedBuffer`].
    pub fn read_direct(&self, offset: u64, dst: &mut AlignedBuffer) -> CoreResult<usize> {
        validate_direct_read(offset, dst.len())?;
        if offset >= self.size_bytes {
            return Ok(0);
        }
        let remaining = (self.size_bytes - offset).min(dst.len() as u64) as usize;
        let target = self.direct_file.as_ref().unwrap_or(&self.file);
        seek_read_all(target, offset, dst.as_mut_slice(), remaining)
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
    /// Marks the handle `FILE_FLAG_DELETE_ON_CLOSE` so disk space frees automatically on drop/crash.
    pub fn create_ephemeral(dir: &Path, bytes: u64) -> CoreResult<Self> {
        validate_scratch_size(bytes)?;
        let pid = std::process::id();
        let serial = NEXT_SCRATCH_SERIAL.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("infernix-context-{pid}-{serial}.bin"));
        let (file, direct_enabled) = open_rw_direct(&path, true, true)?;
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
        let (file, direct_enabled) = open_rw_direct(path, !existed, false)?;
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
        seek_write_all(&self.file, offset, src.as_slice())
    }

    /// Positional aligned read from the scratch file.
    pub fn read_direct(&self, offset: u64, dst: &mut AlignedBuffer) -> CoreResult<usize> {
        validate_transfer(offset, dst.len(), self.bytes)?;
        let len = dst.len();
        seek_read_all(&self.file, offset, dst.as_mut_slice(), len)
    }

    /// Flushes data modifications (`sync_data`).
    pub fn flush(&self) -> CoreResult<()> {
        self.file.sync_data()?;
        Ok(())
    }
}

fn open_rw_direct(
    path: &Path,
    create_new: bool,
    delete_on_close: bool,
) -> CoreResult<(File, bool)> {
    let extra = if delete_on_close {
        FILE_FLAG_DELETE_ON_CLOSE
    } else {
        0
    };
    let build_opts = |flags: u32| {
        let mut opts = OpenOptions::new();
        opts.read(true).write(true);
        if create_new {
            opts.create_new(true);
        } else {
            opts.create(true);
        }
        if flags != 0 {
            opts.custom_flags(flags);
        }
        opts
    };

    match build_opts(FILE_FLAG_NO_BUFFERING | extra).open(path) {
        Ok(f) => Ok((f, true)),
        Err(err) if is_no_buffering_unsupported(&err) => {
            let f = build_opts(extra).open(path)?;
            Ok((f, false))
        }
        Err(err) => Err(CoreError::Io(err)),
    }
}

fn seek_read_all(
    file: &File,
    mut offset: u64,
    dst: &mut [u8],
    max_read: usize,
) -> CoreResult<usize> {
    let target = dst.len().min(max_read);
    let mut done = 0usize;
    while done < target {
        let chunk_len = (dst.len() - done).min(max_win_chunk());
        match file.seek_read(&mut dst[done..done + chunk_len], offset) {
            Ok(0) => break,
            Ok(n) => {
                done += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or(CoreError::Overflow("seek_read offset advance"))?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(CoreError::Io(e)),
        }
    }
    Ok(done)
}

fn seek_write_all(file: &File, mut offset: u64, src: &[u8]) -> CoreResult<()> {
    let mut done = 0usize;
    while done < src.len() {
        let chunk_len = (src.len() - done).min(max_win_chunk());
        match file.seek_write(&src[done..done + chunk_len], offset) {
            Ok(0) => {
                return Err(CoreError::Io(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "seek_write wrote 0 bytes",
                )));
            }
            Ok(n) => {
                done += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or(CoreError::Overflow("seek_write offset advance"))?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(CoreError::Io(e)),
        }
    }
    Ok(())
}
