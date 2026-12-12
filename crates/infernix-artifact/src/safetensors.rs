//! Validated Safetensors reader (`src/artifact/safetensors.cpp`).

use std::collections::BTreeMap;
use std::path::Path;

use half::{bf16, f16};
use infernix_core::direct_io::ReadOnlyFile;
use serde_json::Value;

use crate::error::{ArtifactError, ArtifactResult};
use crate::json_strict::parse_json;

/// Maximum permitted Safetensors JSON header length (`100 MiB`).
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// All `15` Safetensors element data types supported by Infernix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetensorsDType {
    F64,
    I64,
    U64,
    F32,
    I32,
    U32,
    F16,
    BF16,
    I16,
    U16,
    I8,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl SafetensorsDType {
    /// Parses a Safetensors `dtype` string.
    pub fn parse(s: &str) -> ArtifactResult<Self> {
        match s {
            "F64" => Ok(Self::F64),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F32" => Ok(Self::F32),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            _ => Err(ArtifactError::InvalidArtifact(format!(
                "unsupported Safetensors dtype '{s}'"
            ))),
        }
    }

    /// Size of one scalar element in bytes.
    pub const fn byte_width(self) -> u64 {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E5M2 => 1,
        }
    }
}

/// Tensor metadata entry parsed from a Safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensor {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<u64>,
    pub data_begin: u64,
    pub data_end: u64,
}

impl SafetensorsTensor {
    pub fn byte_len(&self) -> u64 {
        self.data_end - self.data_begin
    }

    pub fn element_count(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Validated zero-trust `.safetensors` container reader.
pub struct SafetensorsFile {
    file: ReadOnlyFile,
    payload_offset: u64,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, SafetensorsTensor>,
}

impl SafetensorsFile {
    /// Opens `path`, validating framing, duplicate JSON keys, u64 shape arithmetic,
    /// and non-overlapping `data_offsets` bounds within the file payload.
    pub fn open(path: &Path) -> ArtifactResult<Self> {
        let file = ReadOnlyFile::open(path)?;
        let total_size = file.size_bytes();
        let mut len_buf = [0u8; 8];
        if file.read_exact_at(0, &mut len_buf)? < 8 {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: truncated Safetensors header size",
                path.display()
            )));
        }
        let header_len = u64::from_le_bytes(len_buf);
        let max_hdr = infernix_core::tuning::active_tuning()
            .artifact
            .safetensors_max_header_bytes;
        if header_len == 0 || header_len > max_hdr {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: invalid Safetensors header length {header_len}",
                path.display()
            )));
        }
        let payload_offset = 8u64
            .checked_add(header_len)
            .ok_or_else(|| ArtifactError::InvalidArtifact("Safetensors header overflow".into()))?;
        if total_size < payload_offset {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: file truncated inside header ({total_size} < {payload_offset})",
                path.display()
            )));
        }
        let payload_len = total_size - payload_offset;

        let mut hdr_bytes = vec![0u8; header_len as usize];
        if file.read_exact_at(8, &mut hdr_bytes)? != hdr_bytes.len() {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{}: short read reading Safetensors header",
                path.display()
            )));
        }
        let hdr_str = std::str::from_utf8(&hdr_bytes).map_err(|e| {
            ArtifactError::InvalidArtifact(format!("{}: non-UTF-8 header ({e})", path.display()))
        })?;
        let root = parse_json(hdr_str, &path.display().to_string())?;
        let obj = root.as_object().ok_or_else(|| {
            ArtifactError::InvalidArtifact("Safetensors header must be a JSON object".into())
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut spans: Vec<(u64, u64, String)> = Vec::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                let mmap = val.as_object().ok_or_else(|| {
                    ArtifactError::InvalidArtifact("__metadata__ must be an object".into())
                })?;
                for (mk, mv) in mmap {
                    let s = mv.as_str().ok_or_else(|| {
                        ArtifactError::InvalidArtifact(format!(
                            "__metadata__.{mk} must be a string"
                        ))
                    })?;
                    metadata.insert(mk.clone(), s.to_owned());
                }
                continue;
            }
            let tmap = val.as_object().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{key}: tensor descriptor must be object"))
            })?;
            let dtype_str = tmap
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{key}: missing dtype")))?;
            let dtype = SafetensorsDType::parse(dtype_str)?;

            let shape_arr = tmap
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{key}: missing shape")))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            let mut elems = 1u64;
            for d_val in shape_arr {
                let d = d_val.as_u64().ok_or_else(|| {
                    ArtifactError::InvalidArtifact(format!("{key}: invalid shape dimension"))
                })?;
                elems = elems.checked_mul(d).ok_or_else(|| {
                    ArtifactError::InvalidArtifact(format!("{key}: shape overflow"))
                })?;
                shape.push(d);
            }
            let expected_bytes = elems.checked_mul(dtype.byte_width()).ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{key}: tensor byte count overflow"))
            })?;

            let off_arr = tmap
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ArtifactError::InvalidArtifact(format!("{key}: missing data_offsets"))
                })?;
            if off_arr.len() != 2 {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{key}: data_offsets must have length 2"
                )));
            }
            let begin = off_arr[0].as_u64().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{key}: invalid begin offset"))
            })?;
            let end = off_arr[1].as_u64().ok_or_else(|| {
                ArtifactError::InvalidArtifact(format!("{key}: invalid end offset"))
            })?;
            if begin > end || end > payload_len {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{key}: data_offsets [{begin}, {end}) out of payload bounds ({payload_len})"
                )));
            }
            if end - begin != expected_bytes {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "{key}: byte span {} != shape*dtype size {expected_bytes}",
                    end - begin
                )));
            }

            spans.push((begin, end, key.clone()));
            tensors.insert(
                key.clone(),
                SafetensorsTensor {
                    name: key.clone(),
                    dtype,
                    shape,
                    data_begin: begin,
                    data_end: end,
                },
            );
        }

        spans.sort_unstable_by_key(|(b, e, _)| (*b, *e));
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(ArtifactError::InvalidArtifact(format!(
                    "overlapping Safetensors regions '{}' and '{}'",
                    pair[0].2, pair[1].2
                )));
            }
        }

        Ok(Self {
            file,
            payload_offset,
            metadata,
            tensors,
        })
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, SafetensorsTensor> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> ArtifactResult<&SafetensorsTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| ArtifactError::NotFound(format!("Safetensors tensor '{name}'")))
    }

    /// Reads raw little-endian tensor bytes for `name`.
    pub fn read_raw(&self, name: &str) -> ArtifactResult<Vec<u8>> {
        let t = self.tensor(name)?;
        let len = usize::try_from(t.byte_len())
            .map_err(|_| ArtifactError::InvalidArtifact(format!("{name}: tensor exceeds usize")))?;
        let mut out = vec![0u8; len];
        let got = self
            .file
            .read_exact_at(self.payload_offset + t.data_begin, &mut out)?;
        if got != len {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{name}: short read ({got} != {len})"
            )));
        }
        Ok(out)
    }

    /// Reads a floating-point tensor (`F32`, `BF16`, `F16`, or `F64`) converted cleanly to `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> ArtifactResult<Vec<f32>> {
        let total = self.tensor(name)?.element_count();
        self.read_f32_range(name, 0, total)
    }

    /// Reads floating-point element range `[elem_begin, elem_end)` from `name` directly from disk
    /// without buffering the entire tensor.
    pub fn read_f32_range(
        &self,
        name: &str,
        elem_begin: u64,
        elem_end: u64,
    ) -> ArtifactResult<Vec<f32>> {
        let t = self.tensor(name)?;
        let total = t.element_count();
        if elem_begin > elem_end || elem_end > total {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{name}: element range [{elem_begin}, {elem_end}) out of bounds ({total})"
            )));
        }
        if elem_begin == elem_end {
            return Ok(Vec::new());
        }
        let width = t.dtype.byte_width();
        let byte_begin = elem_begin.checked_mul(width).ok_or_else(|| {
            ArtifactError::InvalidArtifact(format!("{name}: byte offset overflow"))
        })?;
        let byte_len = (elem_end - elem_begin)
            .checked_mul(width)
            .ok_or_else(|| ArtifactError::InvalidArtifact(format!("{name}: byte span overflow")))?;
        let len = usize::try_from(byte_len)
            .map_err(|_| ArtifactError::InvalidArtifact(format!("{name}: range exceeds usize")))?;
        let mut raw = vec![0u8; len];
        let got = self
            .file
            .read_exact_at(self.payload_offset + t.data_begin + byte_begin, &mut raw)?;
        if got != len {
            return Err(ArtifactError::InvalidArtifact(format!(
                "{name}: short range read ({got} != {len})"
            )));
        }
        decode_f32_slice(name, t.dtype, &raw)
    }
}

fn decode_f32_slice(name: &str, dtype: SafetensorsDType, raw: &[u8]) -> ArtifactResult<Vec<f32>> {
    match dtype {
        SafetensorsDType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        SafetensorsDType::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        SafetensorsDType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        SafetensorsDType::F64 => Ok(raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8B")) as f32)
            .collect()),
        other => Err(ArtifactError::InvalidArtifact(format!(
            "{name}: cannot convert Safetensors dtype {other:?} to f32"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn read_f32_range_slices_and_rejects_oob() {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("infernix_st_range_{ns}.safetensors"));
        let vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let bf_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut data = Vec::new();
        data.extend_from_slice(&bf_bytes);
        let f32_off0 = data.len();
        data.extend_from_slice(&f32_bytes);
        let mut hb = json!({
            "bf": { "dtype": "BF16", "shape": [3, 4], "data_offsets": [0, f32_off0] },
            "fp": { "dtype": "F32", "shape": [3, 4], "data_offsets": [f32_off0, data.len()] }
        })
        .to_string()
        .into_bytes();
        while !hb.len().is_multiple_of(8) {
            hb.push(b' ');
        }
        let mut raw = Vec::with_capacity(8 + hb.len() + data.len());
        raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hb);
        raw.extend_from_slice(&data);
        std::fs::write(&path, raw).unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        assert_eq!(sf.read_f32_range("bf", 4, 8).unwrap(), &vals[4..8]);
        assert_eq!(sf.read_f32_range("fp", 8, 12).unwrap(), &vals[8..12]);
        assert!(sf.read_f32_range("bf", 3, 3).unwrap().is_empty());
        assert!(sf.read_f32_range("bf", 8, 13).is_err());
        assert!(sf.read_f32_range("bf", 5, 4).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
