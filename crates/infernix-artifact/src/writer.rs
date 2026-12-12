//! Atomic, sharding `.infernix`/`.ninfer` v3 container writer matching
//! `tools/artifact/writer.py`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use infernix_core::content_hash::fast_hash64;
use infernix_core::tuning::active_tuning;
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use serde_json::{Map, Value, json};

use crate::error::{ArtifactError, ArtifactResult};
use crate::formats::{RAW_BYTES_ENCODING, format_name, layout_name};
use crate::framing::{
    ArtifactId, ENTRY_MAGIC, FileHeader, HEADER_BYTES, PART_MAGIC, PAYLOAD_ALIGNMENT, align_up,
};
use crate::json_strict::parse_json;
use crate::schema::{ArtifactObject, Directory, parse_directory};

/// Default per-shard file size ceiling (32 GB matching `tools/artifact/writer.py`).
pub const DEFAULT_MAX_FILE_BYTES: u64 = 32_000_000_000;

/// Declarative specification of one tensor or resource object to emit in a v3 container.
#[derive(Debug, Clone)]
pub enum ObjectWriteSpec {
    Tensor {
        id: String,
        shape: Vec<u64>,
        format: QType,
        layout: QuantLayout,
    },
    Resource {
        id: String,
        bytes: u64,
    },
}

/// Write-time options for [`ArtifactWriter::create`].
#[derive(Debug, Clone)]
pub struct ArtifactWriteOptions {
    pub components: Map<String, Value>,
    pub bindings: Map<String, Value>,
    pub uses: Vec<Value>,
    pub metadata: Map<String, Value>,
    pub provenance: Map<String, Value>,
    pub max_file_bytes: u64,
    pub artifact_id: Option<ArtifactId>,
}

impl Default for ArtifactWriteOptions {
    fn default() -> Self {
        Self {
            components: Map::new(),
            bindings: Map::new(),
            uses: Vec::new(),
            metadata: Map::new(),
            provenance: Map::new(),
            max_file_bytes: active_tuning().artifact.default_max_file_bytes,
            artifact_id: None,
        }
    }
}

/// Bounded streaming writer creating temporary shard files and atomically publishing
/// on [`ArtifactWriter::finish`]. Aborts and deletes temporaries on drop if unfinished.
pub struct ArtifactWriter {
    directory: Directory,
    entry_payload_start: u64,
    temp_paths: Vec<PathBuf>,
    dest_paths: Vec<PathBuf>,
    files: Vec<File>,
    written_ranges: HashMap<String, Vec<(u64, u64)>>,
    finished: bool,
}

impl ArtifactWriter {
    /// Plans aligned object offsets, resolves entry/shard splits, opens temporary files, and
    /// writes headers + padded JSON directory.
    pub fn create(
        path: &Path,
        specs: &[ObjectWriteSpec],
        opts: ArtifactWriteOptions,
    ) -> ArtifactResult<Self> {
        if specs.is_empty() {
            return Err(ArtifactError::InvalidArtifact(
                "ArtifactWriter requires at least one object".into(),
            ));
        }
        if opts.max_file_bytes == 0 {
            return Err(ArtifactError::InvalidArtifact(
                "max_file_bytes must be positive".into(),
            ));
        }
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;

        let (obj_json, total_payload) = plan_object_json(specs)?;
        let entry_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
            ArtifactError::InvalidArtifact("entry path must have UTF-8 name".into())
        })?;

        let (directory, padded_json, entry_payload_start) =
            resolve_directory_layout(entry_name, &obj_json, total_payload, &opts)?;

        let artifact_id = opts
            .artifact_id
            .unwrap_or_else(|| derive_artifact_id(entry_name, &padded_json));

        let mut dest_paths = Vec::with_capacity(directory.files.len());
        dest_paths.push(path.to_path_buf());
        for rec in &directory.files[1..] {
            dest_paths.push(parent.join(rec.path.as_deref().expect("shard path")));
        }
        for dest in &dest_paths {
            if dest.exists() {
                return Err(ArtifactError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("target already exists: {}", dest.display()),
                )));
            }
        }

        let pid = std::process::id();
        let mut temp_paths = Vec::with_capacity(dest_paths.len());
        let mut files = Vec::with_capacity(dest_paths.len());

        let init_result = (|| -> ArtifactResult<()> {
            for (idx, (dest, rec)) in dest_paths.iter().zip(directory.files.iter()).enumerate() {
                let tmp_name = format!(
                    ".{}.{pid}.{idx}.tmp",
                    dest.file_name().and_then(|s| s.to_str()).unwrap_or("part")
                );
                let tmp_path = parent.join(tmp_name);
                let mut f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)?;
                let start = if idx == 0 {
                    entry_payload_start
                } else {
                    PAYLOAD_ALIGNMENT
                };
                f.set_len(start + rec.payload_bytes)?;
                let hdr = FileHeader {
                    magic: if idx == 0 { ENTRY_MAGIC } else { PART_MAGIC },
                    field: if idx == 0 {
                        padded_json.len() as u64
                    } else {
                        idx as u64
                    },
                    artifact_id,
                };
                f.seek(SeekFrom::Start(0))?;
                f.write_all(&hdr.encode())?;
                if idx == 0 {
                    f.write_all(&padded_json)?;
                }
                temp_paths.push(tmp_path);
                files.push(f);
            }
            Ok(())
        })();

        if let Err(err) = init_result {
            drop(files);
            for p in &temp_paths {
                let _ = fs::remove_file(p);
            }
            return Err(err);
        }

        let written_ranges = directory
            .objects
            .iter()
            .map(|o| (o.id().to_owned(), Vec::new()))
            .collect();

        Ok(Self {
            directory,
            entry_payload_start,
            temp_paths,
            dest_paths,
            files,
            written_ranges,
            finished: false,
        })
    }

    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    /// Writes exact complete bytes for declared object `id`.
    pub fn write_object(&mut self, id: &str, bytes: &[u8]) -> ArtifactResult<()> {
        let &handle = self
            .directory
            .object_index
            .get(id)
            .ok_or_else(|| ArtifactError::NotFound(format!("object '{id}'")))?;
        let obj: ArtifactObject = self.directory.object(handle)?.clone();
        if bytes.len() as u64 != obj.bytes() {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{id}: expected {} bytes, got {}",
                obj.bytes(),
                bytes.len()
            )));
        }
        self.record_coverage(id, 0, obj.bytes())?;
        self.write_logical_range(obj.offset(), bytes)
    }

    fn record_coverage(&mut self, id: &str, begin: u64, end: u64) -> ArtifactResult<()> {
        let ranges = self
            .written_ranges
            .get_mut(id)
            .ok_or_else(|| ArtifactError::NotFound(format!("object '{id}'")))?;
        for &(rb, re) in ranges.iter() {
            if rb < end && begin < re {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{id}: duplicate write coverage at [{begin}, {end})"
                )));
            }
        }
        ranges.push((begin, end));
        ranges.sort_unstable();
        Ok(())
    }

    fn write_logical_range(
        &mut self,
        mut logical_offset: u64,
        mut data: &[u8],
    ) -> ArtifactResult<()> {
        while !data.is_empty() {
            let mut written = false;
            for (idx, rec) in self.directory.files.iter().enumerate() {
                let rec_end = rec.logical_begin + rec.payload_bytes;
                if logical_offset >= rec.logical_begin && logical_offset < rec_end {
                    let count = (data.len() as u64).min(rec_end - logical_offset) as usize;
                    let base = if idx == 0 {
                        self.entry_payload_start
                    } else {
                        PAYLOAD_ALIGNMENT
                    };
                    let file_off = base + (logical_offset - rec.logical_begin);
                    self.files[idx].seek(SeekFrom::Start(file_off))?;
                    self.files[idx].write_all(&data[..count])?;
                    data = &data[count..];
                    logical_offset += count as u64;
                    written = true;
                    break;
                }
            }
            if !written {
                return Err(ArtifactError::InvalidArtifact(
                    "logical write offset out of bounds".into(),
                ));
            }
        }
        Ok(())
    }

    /// Verifies complete object byte coverage, flushes/syncs data, and atomically publishes
    /// continuation shards followed by the entry file.
    pub fn finish(mut self) -> ArtifactResult<()> {
        for obj in &self.directory.objects {
            let cov = self
                .written_ranges
                .get(obj.id())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let total_covered: u64 = cov.iter().map(|(b, e)| e - b).sum();
            if total_covered != obj.bytes() {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{}: incomplete write ({total_covered}/{} bytes covered)",
                    obj.id(),
                    obj.bytes()
                )));
            }
        }
        for file in &mut self.files {
            file.flush()?;
            file.sync_data()?;
        }
        self.files.clear();

        // Publish continuation shards first, then entry file last so entry only exists once whole artifact is valid.
        for idx in (0..self.temp_paths.len()).rev() {
            fs::rename(&self.temp_paths[idx], &self.dest_paths[idx])?;
        }
        self.finished = true;
        Ok(())
    }
}

impl Drop for ArtifactWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.files.clear();
            for p in &self.temp_paths {
                let _ = fs::remove_file(p);
            }
        }
    }
}

fn plan_object_json(specs: &[ObjectWriteSpec]) -> ArtifactResult<(Vec<Value>, u64)> {
    let mut out = Vec::with_capacity(specs.len());
    let mut seen = BTreeMap::new();
    let mut offset = 0u64;

    for spec in specs {
        match spec {
            ObjectWriteSpec::Tensor {
                id,
                shape,
                format,
                layout,
            } => {
                if id.is_empty() || seen.contains_key(id) {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "invalid or duplicate object id '{id}'"
                    )));
                }
                let fmt_str = format_name(*format)?;
                let lay_str = layout_name(*layout)?;
                let geom = weight_geometry(*format, *layout, shape)?;
                let start = align_up(offset, geom.alignment)?;
                seen.insert(id.clone(), ());
                out.push(json!({
                    "id": id,
                    "kind": "tensor",
                    "shape": shape,
                    "format": fmt_str,
                    "layout": lay_str,
                    "offset": start,
                    "bytes": geom.bytes,
                }));
                offset = start.checked_add(geom.bytes).ok_or_else(|| {
                    ArtifactError::InvalidArtifact("artifact offset overflow".into())
                })?;
            }
            ObjectWriteSpec::Resource { id, bytes } => {
                if id.is_empty() || *bytes == 0 || seen.contains_key(id) {
                    return Err(ArtifactError::InvalidArtifact(format!(
                        "invalid resource spec '{id}' (bytes={bytes})"
                    )));
                }
                seen.insert(id.clone(), ());
                out.push(json!({
                    "id": id,
                    "kind": "resource",
                    "encoding": RAW_BYTES_ENCODING,
                    "offset": offset,
                    "bytes": bytes,
                }));
                offset = offset.checked_add(*bytes).ok_or_else(|| {
                    ArtifactError::InvalidArtifact("artifact offset overflow".into())
                })?;
            }
        }
    }
    Ok((out, offset))
}

fn resolve_directory_layout(
    entry_name: &str,
    objects: &[Value],
    payload_bytes: u64,
    opts: &ArtifactWriteOptions,
) -> ArtifactResult<(Directory, Vec<u8>, u64)> {
    let mut root = Map::new();
    root.insert("components".into(), Value::Object(opts.components.clone()));
    root.insert("objects".into(), Value::Array(objects.to_vec()));
    root.insert("bindings".into(), Value::Object(opts.bindings.clone()));
    root.insert("uses".into(), Value::Array(opts.uses.clone()));
    root.insert("metadata".into(), Value::Object(opts.metadata.clone()));
    root.insert("provenance".into(), Value::Object(opts.provenance.clone()));
    root.insert(
        "files".into(),
        json!([{"path": Value::Null, "payload_bytes": payload_bytes}]),
    );

    let initial_bytes = serde_json::to_vec(&root)
        .map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?
        .len() as u64;
    let mut reserve =
        align_up(HEADER_BYTES as u64 + initial_bytes, PAYLOAD_ALIGNMENT)? - HEADER_BYTES as u64;

    loop {
        let entry_start = HEADER_BYTES as u64 + reserve;
        if entry_start >= opts.max_file_bytes {
            return Err(ArtifactError::InvalidArtifact(
                "max_file_bytes cannot fit directory header and payload".into(),
            ));
        }
        let files_val = if entry_start + payload_bytes <= opts.max_file_bytes {
            vec![json!({"path": Value::Null, "payload_bytes": payload_bytes})]
        } else {
            let entry_cap =
                ((opts.max_file_bytes - entry_start) / PAYLOAD_ALIGNMENT) * PAYLOAD_ALIGNMENT;
            let part_cap =
                ((opts.max_file_bytes - PAYLOAD_ALIGNMENT) / PAYLOAD_ALIGNMENT) * PAYLOAD_ALIGNMENT;
            if entry_cap == 0 || part_cap == 0 {
                return Err(ArtifactError::InvalidArtifact(
                    "max_file_bytes cannot fit one 4096-byte aligned shard segment".into(),
                ));
            }
            let mut list = vec![json!({"path": Value::Null, "payload_bytes": entry_cap})];
            let mut rem = payload_bytes - entry_cap;
            while rem > 0 {
                let take = rem.min(part_cap);
                let idx = list.len();
                list.push(json!({
                    "path": format!("{entry_name}.part-{idx:04}"),
                    "payload_bytes": take,
                }));
                rem -= take;
            }
            list
        };
        root.insert("files".into(), Value::Array(files_val));
        let encoded =
            serde_json::to_vec(&root).map_err(|e| ArtifactError::InvalidArtifact(e.to_string()))?;
        if (encoded.len() as u64) <= reserve {
            let json_str = std::str::from_utf8(&encoded).expect("serde_json is UTF-8");
            let strict_val = parse_json(json_str, entry_name)?;
            let dir = parse_directory(&strict_val, entry_name)?;
            let mut padded = encoded;
            padded.resize(reserve as usize, b' ');
            return Ok((dir, padded, entry_start));
        }
        reserve = align_up(
            HEADER_BYTES as u64 + encoded.len() as u64,
            PAYLOAD_ALIGNMENT,
        )? - HEADER_BYTES as u64;
    }
}

fn derive_artifact_id(entry_name: &str, directory_bytes: &[u8]) -> ArtifactId {
    let mut id = [0u8; 16];
    let h1 = fast_hash64(entry_name.as_bytes());
    let h2 = fast_hash64(directory_bytes);
    id[0..8].copy_from_slice(&h1.to_le_bytes());
    id[8..16].copy_from_slice(&h2.to_le_bytes());
    id
}
