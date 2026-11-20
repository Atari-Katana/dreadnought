use crate::error::{DreadnoughtError, Result};
use crate::tensor::{DType, Shape};
use ahash::AHashMap;
use memmap2::{Mmap, MmapOptions};
use smallvec::SmallVec;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Rich metadata value parsed from the GGUF KV header (tokenizer vocab, RoPE theta, layer counts).
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    UInt32(u32),
    Int32(i32),
    UInt64(u64),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    String(String),
    StringArray(Vec<String>),
    Int32Array(Vec<i32>),
    Float32Array(Vec<f32>),
    ArrayLen(usize),
}

/// Byte-exact descriptor pointing into the parent `Arc<Mmap>` without copying tensor weights.
#[derive(Clone, Debug)]
pub struct TensorDescriptor {
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    /// Absolute byte offset from the start of the `Mmap` file.
    pub mmap_offset: usize,
    /// Exact physical byte length on disk.
    pub byte_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerFormat {
    GgufV2,
    GgufV3,
    Safetensors,
}

/// Zero-copy memory-mapped model weight archive supporting `.gguf` and `.safetensors`.
pub struct MappedWeights {
    mmap: Arc<Mmap>,
    format: ContainerFormat,
    tensors: AHashMap<String, TensorDescriptor>,
    metadata: AHashMap<String, MetadataValue>,
    total_tensor_bytes: usize,
}

impl MappedWeights {
    /// Auto-detects `.gguf` (via `GGUF` magic bytes) vs `.safetensors` and memory-maps read-only.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        // SAFETY: Read-only file mapping of immutable model weight artifacts on local storage.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Self::from_mmap(Arc::new(mmap))
    }

    /// Parses headers directly over an existing `Arc<Mmap>` (also enables in-memory unit tests).
    pub fn from_mmap(mmap: Arc<Mmap>) -> Result<Self> {
        let bytes = &mmap[..];
        if bytes.len() >= 4 && &bytes[0..4] == GGUF_MAGIC {
            Self::parse_gguf(mmap)
        } else {
            Self::parse_safetensors(mmap)
        }
    }

    #[inline]
    pub fn format(&self) -> ContainerFormat {
        self.format
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn total_tensor_bytes(&self) -> usize {
        self.total_tensor_bytes
    }

    #[inline]
    pub fn metadata(&self) -> &AHashMap<String, MetadataValue> {
        &self.metadata
    }

    #[inline]
    pub fn descriptors(&self) -> impl Iterator<Item = &TensorDescriptor> {
        self.tensors.values()
    }

    pub fn descriptor(&self, name: &str) -> Result<&TensorDescriptor> {
        self.tensors
            .get(name)
            .ok_or_else(|| DreadnoughtError::MissingTensor(name.to_string()))
    }

    /// Zero-copy `&[u8]` slice directly into the OS page cache for `name`.
    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let desc = self.descriptor(name)?;
        Ok(&self.mmap[desc.mmap_offset..desc.mmap_offset + desc.byte_len])
    }

    /// Zero-copy typed slice for uncompressed POD formats (`F32`, `F16`, `I8`), verifying alignment.
    pub fn tensor_pod_slice<T: bytemuck::Pod>(&self, name: &str) -> Result<&[T]> {
        let raw = self.tensor_bytes(name)?;
        bytemuck::try_cast_slice(raw).map_err(|e| DreadnoughtError::WeightFormat {
            format: "POD cast",
            reason: format!("tensor '{name}' alignment/size mismatch: {e}"),
        })
    }

    // --- Safetensors Zero-Copy Parser ---
    fn parse_safetensors(mmap: Arc<Mmap>) -> Result<Self> {
        let bytes = &mmap[..];
        if bytes.len() < 8 {
            return Err(DreadnoughtError::WeightFormat {
                format: "Safetensors",
                reason: "file smaller than 8-byte header length prefix".into(),
            });
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| DreadnoughtError::WeightFormat {
                format: "Safetensors",
                reason: "header length overflow".into(),
            })?;
        let (_, st_meta) =
            safetensors::SafeTensors::read_metadata(bytes).map_err(|e| {
                DreadnoughtError::WeightFormat {
                    format: "Safetensors",
                    reason: e.to_string(),
                }
            })?;

        let mut metadata = AHashMap::new();
        if let Some(kv) = st_meta.metadata() {
            for (k, v) in kv {
                metadata.insert(k.clone(), MetadataValue::String(v.clone()));
            }
        }

        let mut tensors = AHashMap::new();
        let mut total_tensor_bytes = 0usize;
        for (name, info) in st_meta.tensors() {
            let dtype = map_safetensor_dtype(info.dtype)?;
            let shape = Shape::new(&info.shape);
            let (rel_start, rel_end) = info.data_offsets;
            let abs_start = data_base + rel_start;
            let abs_end = data_base + rel_end;
            if abs_end > bytes.len() || abs_start > abs_end {
                return Err(DreadnoughtError::WeightFormat {
                    format: "Safetensors",
                    reason: format!(
                        "tensor '{name}' offsets [{abs_start}..{abs_end}] out of bounds"
                    ),
                });
            }
            let byte_len = abs_end - abs_start;
            if let Some(expected) = dtype.storage_bytes_for_numel(shape.numel()) {
                if byte_len != expected {
                    return Err(DreadnoughtError::WeightFormat {
                        format: "Safetensors",
                        reason: format!(
                            "tensor '{name}' byte length {byte_len} != expected {expected}"
                        ),
                    });
                }
            }
            total_tensor_bytes += byte_len;
            tensors.insert(
                name.clone(),
                TensorDescriptor {
                    name,
                    dtype,
                    shape,
                    mmap_offset: abs_start,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            format: ContainerFormat::Safetensors,
            tensors,
            metadata,
            total_tensor_bytes,
        })
    }

    // --- GGUF v2 / v3 Zero-Copy Binary Parser ---
    fn parse_gguf(mmap: Arc<Mmap>) -> Result<Self> {
        let mut cur = ByteCursor::new(&mmap[..]);
        let _magic = cur.read_exact(4)?;
        let version = cur.read_u32()?;
        let format = match version {
            2 => ContainerFormat::GgufV2,
            3 => ContainerFormat::GgufV3,
            other => {
                return Err(DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!("unsupported GGUF version {other} (expected 2 or 3)"),
                })
            }
        };
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = AHashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_gguf_string()?;
            let val_type = cur.read_u32()?;
            let val = cur.read_gguf_value(val_type)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(&MetadataValue::UInt32(a)) if a.is_power_of_two() && a > 0 => a as usize,
            Some(&MetadataValue::UInt64(a)) if a.is_power_of_two() && a > 0 => a as usize,
            _ => GGUF_DEFAULT_ALIGNMENT,
        };

        struct RawGgufTensor {
            name: String,
            shape: Shape,
            dtype: DType,
            rel_offset: usize,
            byte_len: usize,
        }

        let mut raw_list = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_gguf_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!("tensor '{name}' invalid rank {n_dims}"),
                });
            }
            // GGUF stores dimensions fastest-varying first (`ne[0]` = inner dim);
            // reverse to row-major `[rows, cols]`.
            let mut gguf_dims: SmallVec<[usize; 4]> = SmallVec::new();
            for _ in 0..n_dims {
                gguf_dims.push(cur.read_u64()? as usize);
            }
            gguf_dims.reverse();
            let shape = Shape(gguf_dims);
            let ggml_type = cur.read_u32()?;
            let dtype = map_ggml_dtype(ggml_type)?;
            let rel_offset = cur.read_u64()? as usize;
            let byte_len = dtype
                .storage_bytes_for_numel(shape.numel())
                .ok_or_else(|| DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!(
                        "tensor '{name}' numel {} not divisible by {:?} block size",
                        shape.numel(),
                        dtype
                    ),
                })?;
            raw_list.push(RawGgufTensor {
                name,
                shape,
                dtype,
                rel_offset,
                byte_len,
            });
        }

        // GGUF tensor data section starts at `align_up(header_end, general.alignment)`
        let data_section_base = align_up(cur.pos, alignment);
        let file_len = mmap.len();
        let mut tensors = AHashMap::with_capacity(n_tensors);
        let mut total_tensor_bytes = 0usize;

        for raw in raw_list {
            let mmap_offset = data_section_base
                .checked_add(raw.rel_offset)
                .ok_or_else(|| DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!("tensor '{}' offset overflow", raw.name),
                })?;
            let end = mmap_offset.checked_add(raw.byte_len).ok_or_else(|| {
                DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!("tensor '{}' end overflow", raw.name),
                }
            })?;
            if end > file_len {
                return Err(DreadnoughtError::WeightFormat {
                    format: "GGUF",
                    reason: format!(
                        "tensor '{}' [{mmap_offset}..{end}] exceeds file size {file_len}",
                        raw.name
                    ),
                });
            }
            total_tensor_bytes += raw.byte_len;
            tensors.insert(
                raw.name.clone(),
                TensorDescriptor {
                    name: raw.name,
                    dtype: raw.dtype,
                    shape: raw.shape,
                    mmap_offset,
                    byte_len: raw.byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            format,
            tensors,
            metadata,
            total_tensor_bytes,
        })
    }
}

#[inline]
pub const fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

fn map_safetensor_dtype(dt: safetensors::Dtype) -> Result<DType> {
    match dt {
        safetensors::Dtype::F32 => Ok(DType::F32),
        safetensors::Dtype::F16 => Ok(DType::F16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::I8 => Ok(DType::I8),
        safetensors::Dtype::F8_E4M3 => Ok(DType::FP8E4M3),
        other => Err(DreadnoughtError::WeightFormat {
            format: "Safetensors",
            reason: format!("unsupported Safetensors dtype {other:?}"),
        }),
    }
}

fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        0 => "GGML_TYPE_F32",
        1 => "GGML_TYPE_F16",
        2 => "GGML_TYPE_Q4_0",
        3 => "GGML_TYPE_Q4_1",
        6 => "GGML_TYPE_Q5_0",
        7 => "GGML_TYPE_Q5_1",
        8 => "GGML_TYPE_Q8_0",
        9 => "GGML_TYPE_Q8_1",
        10 => "GGML_TYPE_Q2_K",
        11 => "GGML_TYPE_Q3_K",
        12 => "GGML_TYPE_Q4_K",
        13 => "GGML_TYPE_Q5_K",
        14 => "GGML_TYPE_Q6_K",
        15 => "GGML_TYPE_Q8_K",
        16 => "GGML_TYPE_IQ2_XXS",
        17 => "GGML_TYPE_IQ2_XS",
        18 => "GGML_TYPE_IQ3_XXS",
        19 => "GGML_TYPE_IQ1_S",
        20 => "GGML_TYPE_IQ4_NL",
        21 => "GGML_TYPE_IQ3_S",
        22 => "GGML_TYPE_IQ2_S",
        23 => "GGML_TYPE_IQ4_XS",
        24 => "GGML_TYPE_I8",
        25 => "GGML_TYPE_I16",
        26 => "GGML_TYPE_I32",
        27 => "GGML_TYPE_I64",
        28 => "GGML_TYPE_F64",
        29 => "GGML_TYPE_IQ1_M",
        30 => "GGML_TYPE_BF16",
        _ => "GGML_TYPE_UNKNOWN",
    }
}

fn map_ggml_dtype(ggml_type: u32) -> Result<DType> {
    match ggml_type {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        8 => Ok(DType::Q8_0),
        10 => Ok(DType::Q2K),
        11 => Ok(DType::Q3K),
        12 => Ok(DType::Q4KM),   // GGML_TYPE_Q4_K
        13 => Ok(DType::Q5K),    // GGML_TYPE_Q5_K
        14 => Ok(DType::Q6K),    // GGML_TYPE_Q6_K (210-byte super-blocks)
        16 => Ok(DType::IQ2XXS), // GGML_TYPE_IQ2_XXS
        17 => Ok(DType::IQ2XS),  // GGML_TYPE_IQ2_XS
        18 => Ok(DType::IQ3XXS), // GGML_TYPE_IQ3_XXS
        19 => Ok(DType::IQ1S),   // GGML_TYPE_IQ1_S
        21 => Ok(DType::IQ3S),   // GGML_TYPE_IQ3_S
        22 => Ok(DType::IQ2S),   // GGML_TYPE_IQ2_S
        23 => Ok(DType::IQ4XS),  // GGML_TYPE_IQ4_XS
        24 => Ok(DType::I8),
        29 => Ok(DType::IQ1M),   // GGML_TYPE_IQ1_M
        30 => Ok(DType::BF16),
        other => Err(DreadnoughtError::WeightFormat {
            format: "GGUF",
            reason: format!(
                "unsupported GGML tensor type {} (ID {other})",
                ggml_type_name(other)
            ),
        }),
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: "cursor overflow".into(),
            })?;
        if end > self.buf.len() {
            return Err(DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: "unexpected EOF while parsing GGUF header".into(),
            });
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_gguf_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|e| DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: format!("invalid UTF-8 string in GGUF header: {e}"),
            })
    }

    fn read_gguf_value(&mut self, val_type: u32) -> Result<MetadataValue> {
        match val_type {
            0 => Ok(MetadataValue::UInt32(self.read_u8()? as u32)),
            1 => Ok(MetadataValue::Int32(self.read_u8()? as i8 as i32)),
            2 => Ok(MetadataValue::UInt32(u16::from_le_bytes(
                self.read_exact(2)?.try_into().unwrap(),
            ) as u32)),
            3 => Ok(MetadataValue::Int32(i16::from_le_bytes(
                self.read_exact(2)?.try_into().unwrap(),
            ) as i32)),
            4 => Ok(MetadataValue::UInt32(self.read_u32()?)),
            5 => Ok(MetadataValue::Int32(self.read_i32()?)),
            6 => Ok(MetadataValue::Float32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_gguf_string()?)),
            9 => {
                // GGUF_METADATA_VALUE_TYPE_ARRAY: materialize tokenizer tables cleanly
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                match elem_type {
                    8 => {
                        let mut strings = Vec::with_capacity(len);
                        for _ in 0..len {
                            strings.push(self.read_gguf_string()?);
                        }
                        Ok(MetadataValue::StringArray(strings))
                    }
                    4 => {
                        let mut ints = Vec::with_capacity(len);
                        for _ in 0..len {
                            ints.push(self.read_u32()? as i32);
                        }
                        Ok(MetadataValue::Int32Array(ints))
                    }
                    5 => {
                        let mut ints = Vec::with_capacity(len);
                        for _ in 0..len {
                            ints.push(self.read_i32()?);
                        }
                        Ok(MetadataValue::Int32Array(ints))
                    }
                    6 => {
                        let mut floats = Vec::with_capacity(len);
                        for _ in 0..len {
                            floats.push(self.read_f32()?);
                        }
                        Ok(MetadataValue::Float32Array(floats))
                    }
                    _ => {
                        for _ in 0..len {
                            let _ = self.read_gguf_value(elem_type)?;
                        }
                        Ok(MetadataValue::ArrayLen(len))
                    }
                }
            }
            10 => Ok(MetadataValue::UInt64(self.read_u64()?)),
            11 => Ok(MetadataValue::Int64(self.read_i64()?)),
            12 => Ok(MetadataValue::Float64(self.read_f64()?)),
            other => Err(DreadnoughtError::WeightFormat {
                format: "GGUF",
                reason: format!("unknown GGUF metadata value type {other}"),
            }),
        }
    }
}
