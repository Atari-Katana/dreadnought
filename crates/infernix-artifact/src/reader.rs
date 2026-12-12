//! Single-file and multi-part `.infernix`/`.ninfer` v3 container reader.

use std::path::{Path, PathBuf};

use infernix_core::direct_io::{AlignedBuffer, ReadOnlyFile};
use infernix_core::weight::WeightGeometry;
use std::sync::{Mutex, OnceLock};

use crate::error::{ArtifactError, ArtifactResult};
use crate::formats::describe_tensor;
use crate::framing::{
    ArtifactId, ENTRY_MAGIC, FileHeader, HEADER_BYTES, LEGACY_V2_MAGIC, PART_MAGIC,
    PAYLOAD_ALIGNMENT, align_up,
};
use crate::json_strict::parse_json;
use crate::schema::{ArtifactObject, Directory, ObjectHandle, parse_directory};

/// Physical byte range inside one artifact file mapping a logical payload request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadSegment {
    pub file_index: usize,
    pub file_offset: u64,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// Reader for Infernix v3 single-file and sharded artifact containers (`src/artifact/reader.cpp`).
pub struct ArtifactReader {
    directory: Directory,
    artifact_id: ArtifactId,
    entry_payload_start: u64,
    entry_dir: PathBuf,
    file_paths: Vec<PathBuf>,
    files: Vec<OnceLock<ReadOnlyFile>>,
    open_mu: Mutex<()>,
}

impl ArtifactReader {
    /// Opens an `.infernix` or `.ninfer` v3 entry file, rejecting legacy v2 or corrupt framing.
    pub fn open(path: &Path) -> ArtifactResult<Self> {
        let entry_file = ReadOnlyFile::open(path)?;
        let file_size = entry_file.size_bytes();
        let mut hdr_buf = [0u8; HEADER_BYTES];
        let hdr_read = entry_file.read_exact_at(0, &mut hdr_buf)?;
        if hdr_read < HEADER_BYTES {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: truncated v3 entry header ({hdr_read} bytes)",
                path.display()
            )));
        }
        let header = FileHeader::decode(&hdr_buf)?;
        if header.magic == LEGACY_V2_MAGIC {
            return Err(ArtifactError::UnsupportedVersion(
                "legacy NInfer v2 artifact format is not supported; re-convert to v3".into(),
            ));
        }
        if header.magic != ENTRY_MAGIC {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: invalid entry magic (expected NINFER v3)",
                path.display()
            )));
        }

        let json_bytes = header.field;
        let max_dir = infernix_core::tuning::active_tuning()
            .artifact
            .reader_max_dir_bytes;
        if json_bytes == 0 || json_bytes > max_dir {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: implausible directory byte length ({json_bytes})",
                path.display()
            )));
        }
        let entry_payload_start = align_up(
            (HEADER_BYTES as u64)
                .checked_add(json_bytes)
                .ok_or_else(|| {
                    ArtifactError::InvalidArtifact("directory header overflow".into())
                })?,
            PAYLOAD_ALIGNMENT,
        )?;
        if file_size < entry_payload_start {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: file truncated before directory end ({file_size} < {entry_payload_start})",
                path.display()
            )));
        }

        let mut json_raw = vec![0u8; json_bytes as usize];
        let got = entry_file.read_exact_at(HEADER_BYTES as u64, &mut json_raw)?;
        if got != json_raw.len() {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: short read reading directory JSON",
                path.display()
            )));
        }
        let json_str = std::str::from_utf8(&json_raw).map_err(|err| {
            ArtifactError::InvalidArtifact(format!(
                "{}: directory JSON is not UTF-8 ({err})",
                path.display()
            ))
        })?;
        let json_val = parse_json(json_str, &path.display().to_string())?;
        let entry_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let directory = parse_directory(&json_val, entry_name)?;

        let required_entry_bytes = entry_payload_start
            .checked_add(directory.files[0].payload_bytes)
            .ok_or_else(|| ArtifactError::InvalidArtifact("entry size overflow".into()))?;
        if file_size < required_entry_bytes {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: entry file smaller than declared payload ({file_size} < {required_entry_bytes})",
                path.display()
            )));
        }

        let entry_dir = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let mut file_paths = Vec::with_capacity(directory.files.len());
        file_paths.push(path.to_path_buf());
        for rec in &directory.files[1..] {
            let rel = rec.path.as_deref().ok_or_else(|| {
                ArtifactError::InvalidArtifact("continuation file missing path".into())
            })?;
            file_paths.push(entry_dir.join(rel));
        }

        let files: Vec<OnceLock<ReadOnlyFile>> = (0..directory.files.len())
            .map(|_| OnceLock::new())
            .collect();
        let _ = files[0].set(entry_file);

        Ok(Self {
            directory,
            artifact_id: header.artifact_id,
            entry_payload_start,
            entry_dir,
            file_paths,
            files,
            open_mu: Mutex::new(()),
        })
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    pub fn artifact_id(&self) -> &ArtifactId {
        &self.artifact_id
    }

    pub fn file_bytes(&self) -> u64 {
        self.directory.payload_bytes
    }

    /// Resolves an object identifier to its [`ObjectHandle`].
    pub fn find(&self, id: &str) -> ArtifactResult<ObjectHandle> {
        self.directory
            .object_index
            .get(id)
            .copied()
            .ok_or_else(|| ArtifactError::NotFound(format!("object '{id}'")))
    }

    /// Validates and returns the hardware geometry of tensor object `handle`.
    pub fn describe_tensor(&self, handle: ObjectHandle) -> ArtifactResult<WeightGeometry> {
        let tensor = self.directory.tensor(handle)?;
        describe_tensor(tensor)
    }

    /// Returns the filesystem path for file slot `file_index`.
    pub fn file_path(&self, file_index: usize) -> ArtifactResult<&Path> {
        self.file_paths
            .get(file_index)
            .map(PathBuf::as_path)
            .ok_or_else(|| ArtifactError::NotFound(format!("file index {file_index}")))
    }

    /// Maps logical payload interval `[offset, offset + bytes)` to physical shard segments.
    pub fn segments(&self, offset: u64, bytes: u64) -> ArtifactResult<Vec<ReadSegment>> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| ArtifactError::InvalidArtifact("logical range overflow".into()))?;
        if end > self.directory.payload_bytes {
            return Err(ArtifactError::InvalidArtifact(format!(
                "requested payload [{offset}, {end}) exceeds total bytes ({})",
                self.directory.payload_bytes
            )));
        }
        if bytes == 0 {
            return Ok(Vec::new());
        }

        let mut result = Vec::new();
        let mut cursor = offset;
        let mut dest_off = 0u64;
        for (idx, rec) in self.directory.files.iter().enumerate() {
            let rec_end = rec.logical_begin + rec.payload_bytes;
            if cursor >= rec_end {
                continue;
            }
            if cursor >= end {
                break;
            }
            let seg_end = end.min(rec_end);
            let seg_len = seg_end - cursor;
            let base = if idx == 0 {
                self.entry_payload_start
            } else {
                PAYLOAD_ALIGNMENT
            };
            let file_offset = base + (cursor - rec.logical_begin);
            result.push(ReadSegment {
                file_index: idx,
                file_offset,
                destination_offset: dest_off,
                bytes: seg_len,
            });
            cursor += seg_len;
            dest_off += seg_len;
        }
        Ok(result)
    }

    fn file_slot(&self, file_index: usize) -> ArtifactResult<&ReadOnlyFile> {
        let slot = self
            .files
            .get(file_index)
            .ok_or_else(|| ArtifactError::NotFound(format!("file index {file_index}")))?;
        if let Some(f) = slot.get() {
            return Ok(f);
        }
        let _guard = self.open_mu.lock().map_err(|_| {
            ArtifactError::InvalidArtifact("reader file table mutex poisoned".into())
        })?;
        if let Some(f) = slot.get() {
            return Ok(f);
        }
        let path = &self.file_paths[file_index];
        let file = ReadOnlyFile::open(path)?;
        let mut hdr_buf = [0u8; HEADER_BYTES];
        let got = file.read_exact_at(0, &mut hdr_buf)?;
        if got < HEADER_BYTES {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: truncated continuation header",
                path.display()
            )));
        }
        let hdr = FileHeader::decode(&hdr_buf)?;
        if hdr.magic != PART_MAGIC {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: invalid continuation magic",
                path.display()
            )));
        }
        if hdr.field != file_index as u64 {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: part index {} != expected {file_index}",
                path.display(),
                hdr.field
            )));
        }
        if hdr.artifact_id != self.artifact_id {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: continuation artifact_id does not match entry",
                path.display()
            )));
        }
        let required = PAYLOAD_ALIGNMENT + self.directory.files[file_index].payload_bytes;
        if file.size_bytes() < required {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: continuation shard smaller than declared payload ({} < {required})",
                path.display(),
                file.size_bytes()
            )));
        }
        let _ = slot.set(file);
        Ok(slot.get().expect("just populated OnceLock file slot"))
    }

    /// Opens all shard files upfront and hints OS sequential readahead (`POSIX_FADV_SEQUENTIAL`).
    pub fn prepare_sequential_read(&self) -> ArtifactResult<()> {
        for idx in 0..self.files.len() {
            self.file_slot(idx)?.advise_sequential();
        }
        Ok(())
    }

    /// Reads logical payload bytes `[offset, offset + dst.len())` into `dst`.
    pub fn read_into(&self, offset: u64, dst: &mut [u8]) -> ArtifactResult<()> {
        let segs = self.segments(offset, dst.len() as u64)?;
        for seg in segs {
            let file = self.file_slot(seg.file_index)?;
            let start = seg.destination_offset as usize;
            let end = start + seg.bytes as usize;
            let n = file.read_exact_at(seg.file_offset, &mut dst[start..end])?;
            if n != (seg.bytes as usize) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "short read on file {} at offset {}: expected {}, got {n}",
                    seg.file_index, seg.file_offset, seg.bytes
                )));
            }
        }
        Ok(())
    }

    /// Allocates and reads logical payload interval `[offset, offset + bytes)`.
    pub fn read_range(&self, offset: u64, bytes: u64) -> ArtifactResult<Vec<u8>> {
        let len = usize::try_from(bytes).map_err(|_| {
            ArtifactError::InvalidArtifact("read_range size exceeds address space".into())
        })?;
        let segs = self.segments(offset, bytes)?;
        if segs.len() == 1 {
            let seg = segs[0];
            let file = self.file_slot(seg.file_index)?;
            let (out, n) = file.read_vec_at(seg.file_offset, len)?;
            if n != len {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "short read on file {} at offset {}: expected {len}, got {n}",
                    seg.file_index, seg.file_offset
                )));
            }
            return Ok(out);
        }
        let mut out = vec![0u8; len];
        for seg in segs {
            let file = self.file_slot(seg.file_index)?;
            let start = seg.destination_offset as usize;
            let end = start + seg.bytes as usize;
            let n = file.read_exact_at(seg.file_offset, &mut out[start..end])?;
            if n != (seg.bytes as usize) {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "short read on file {} at offset {}: expected {}, got {n}",
                    seg.file_index, seg.file_offset, seg.bytes
                )));
            }
        }
        Ok(out)
    }

    /// Reads all payload bytes of declared object `handle`.
    pub fn read_object(&self, handle: ObjectHandle) -> ArtifactResult<Vec<u8>> {
        let obj = self.directory.object(handle)?;
        if let ArtifactObject::Tensor(t) = obj {
            let _ = describe_tensor(t)?;
        }
        self.read_range(obj.offset(), obj.bytes())
    }

    /// Convenience accessor reading raw bytes of resource object `id`.
    pub fn read_resource_bytes(&self, id: &str) -> ArtifactResult<Vec<u8>> {
        let handle = self.find(id)?;
        let res = self
            .directory
            .object(handle)?
            .as_resource()
            .ok_or_else(|| ArtifactError::InvalidArtifact(format!("'{id}' is not a resource")))?;
        self.read_range(res.offset, res.bytes)
    }

    /// Performs a 4 KiB-aligned `O_DIRECT` read against file slot `file_index`.
    pub fn read_direct(
        &self,
        file_index: usize,
        file_offset: u64,
        dst: &mut AlignedBuffer,
    ) -> ArtifactResult<usize> {
        let file = self.file_slot(file_index)?;
        Ok(file.read_direct(file_offset, dst)?)
    }

    /// Entry directory containing this artifact and any continuation shards.
    pub fn entry_dir(&self) -> &Path {
        &self.entry_dir
    }
}
