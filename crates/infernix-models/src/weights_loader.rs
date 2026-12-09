//! Artifact v3 payload uploader, logical parameter resolver, LoRA term binding,
//! and GPU linear projection helper for Infernix models.

use std::collections::HashMap;
use std::sync::Arc;

use infernix_artifact::formats::describe_tensor;
use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::safetensors::SafetensorsDType;
use infernix_artifact::schema::{ActivationPolicy, Directory, ObjectHandle};
use infernix_core::cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuffer, PinnedHostBuffer};
use infernix_core::dtype::dtype_size;
use infernix_core::weight::{QType, QuantLayout, WeightGeometry, weight_geometry};
use infernix_ops::KernelCache;
use infernix_ops::adapters::{lora_add_bf16, slice_2d_bf16};
use infernix_ops::linear::{LinearOutDType, linear};

use crate::error::{ModelError, ModelResult};

/// Backing device (or host-pinned) allocation for one `TensorObject`.
pub struct LoadedTensorObject {
    pub id: String,
    pub geom: WeightGeometry,
    pub device_buf: Option<DeviceBuffer>,
    pub host_pinned: Option<PinnedHostBuffer>,
    /// Row-major host mirror if small auxiliary buffer needs CPU inspection (empty by default).
    pub raw_bytes: Option<Vec<u8>>,
}

/// Optional PEFT LoRA adapter uploaded to device memory for one logical projection.
#[derive(Clone)]
pub struct DeviceLoraTerm {
    pub rank: usize,
    pub scale: f32,
    pub a_buf: Arc<DeviceBuffer>,
    pub b_buf: Arc<DeviceBuffer>,
}

/// How a bound logical parameter maps onto its backing tensor object on device.
#[derive(Clone)]
pub enum DeviceWeightBacking {
    /// Whole tensor object or contiguous slice (`device_ptr` points directly to start).
    Direct {
        device_ptr: CUdeviceptr,
        geom: WeightGeometry,
    },
    /// Contiguous row slice `[row_offset .. row_offset + rows)` inside a quantized parent matrix.
    QuantizedRowSlice {
        parent_ptr: CUdeviceptr,
        parent_geom: WeightGeometry,
        row_offset: usize,
        rows: usize,
        cols: usize,
    },
}

/// Bound logical parameter ready for GPU execution.
#[derive(Clone)]
pub struct DeviceWeight {
    pub name: String,
    pub backing: DeviceWeightBacking,
    pub activation_policy: Option<ActivationPolicy>,
    pub lora: Option<DeviceLoraTerm>,
}

impl DeviceWeight {
    pub fn direct_ptr(&self) -> ModelResult<CUdeviceptr> {
        match &self.backing {
            DeviceWeightBacking::Direct { device_ptr, .. } => Ok(*device_ptr),
            DeviceWeightBacking::QuantizedRowSlice { .. } => Err(ModelError::ShapeMismatch {
                name: self.name.clone(),
                detail: "expected direct contiguous tensor, found quantized row slice".into(),
            }),
        }
    }

    pub fn dims_2d(&self) -> ModelResult<(usize, usize)> {
        match &self.backing {
            DeviceWeightBacking::Direct { geom, .. } => {
                if geom.shape.len() != 2 {
                    return Err(ModelError::ShapeMismatch {
                        name: self.name.clone(),
                        detail: format!("expected rank-2 matrix, got shape {:?}", geom.shape),
                    });
                }
                Ok((geom.shape[0] as usize, geom.shape[1] as usize))
            }
            DeviceWeightBacking::QuantizedRowSlice { rows, cols, .. } => Ok((*rows, *cols)),
        }
    }

    /// Executes `out[M, N] = x[M, K] @ self^T` (+ optional LoRA term when `out_dtype == Bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        cache: &KernelCache,
        ctx: &CudaContext,
        stream: &CudaStream,
        x_bf16: CUdeviceptr,
        m_rows: usize,
        y_out: CUdeviceptr,
        out_dtype: LinearOutDType,
    ) -> ModelResult<()> {
        match &self.backing {
            DeviceWeightBacking::Direct { device_ptr, geom } => {
                linear(
                    cache,
                    ctx,
                    stream,
                    x_bf16,
                    *device_ptr,
                    geom,
                    m_rows,
                    y_out,
                    out_dtype,
                )?;
            }
            DeviceWeightBacking::QuantizedRowSlice {
                parent_ptr,
                parent_geom,
                row_offset,
                rows,
                ..
            } => {
                if out_dtype != LinearOutDType::Bf16 {
                    return Err(ModelError::ShapeMismatch {
                        name: self.name.clone(),
                        detail: "quantized row slice only supports BF16 output".into(),
                    });
                }
                let parent_rows = parent_geom.shape[0] as usize;
                let scratch = DeviceBuffer::alloc(ctx, m_rows * parent_rows * 2)?;
                linear(
                    cache,
                    ctx,
                    stream,
                    x_bf16,
                    *parent_ptr,
                    parent_geom,
                    m_rows,
                    scratch.as_device_ptr(),
                    LinearOutDType::Bf16,
                )?;
                slice_2d_bf16(
                    cache,
                    ctx,
                    stream,
                    scratch.as_device_ptr(),
                    y_out,
                    m_rows,
                    parent_rows,
                    *rows,
                    *row_offset,
                )?;
                stream.synchronize()?;
            }
        }
        if let Some(lora) = &self.lora
            && out_dtype == LinearOutDType::Bf16
        {
            let (out_dim, in_dim) = self.dims_2d()?;
            let u_buf = DeviceBuffer::alloc(ctx, m_rows * lora.rank * 2)?;
            let a_geom = weight_geometry(
                QType::Bf16,
                QuantLayout::Contiguous,
                &[lora.rank as u64, in_dim as u64],
            )?;
            linear(
                cache,
                ctx,
                stream,
                x_bf16,
                lora.a_buf.as_device_ptr(),
                &a_geom,
                m_rows,
                u_buf.as_device_ptr(),
                LinearOutDType::Bf16,
            )?;
            lora_add_bf16(
                cache,
                ctx,
                stream,
                u_buf.as_device_ptr(),
                lora.b_buf.as_device_ptr(),
                y_out,
                m_rows,
                out_dim,
                lora.rank,
                lora.scale,
            )?;
            stream.synchronize()?;
        }
        Ok(())
    }
}

/// Owns all loaded GPU tensor allocations and binds logical model names against an artifact [`Directory`].
pub struct ArtifactWeightStore {
    pub objects: Vec<LoadedTensorObject>,
    lora_terms: HashMap<String, DeviceLoraTerm>,
}

impl ArtifactWeightStore {
    /// Loads every tensor object referenced by `directory` onto GPU (`ctx`).
    pub fn load_all(
        ctx: &CudaContext,
        reader: &ArtifactReader,
        keep_host_bytes_for_prefix: &[&str],
    ) -> ModelResult<Self> {
        let dir = reader.directory();
        let mut objects = Vec::with_capacity(dir.objects.len());
        for (idx, obj) in dir.objects.iter().enumerate() {
            let Some(tobj) = obj.as_tensor() else {
                objects.push(LoadedTensorObject {
                    id: obj.id().to_owned(),
                    geom: weight_geometry(QType::Int32, QuantLayout::Contiguous, &[1])?,
                    device_buf: None,
                    host_pinned: None,
                    raw_bytes: None,
                });
                continue;
            };
            let geom = describe_tensor(tobj)?;
            let raw = reader.read_object(ObjectHandle(idx))?;
            let mut dbuf = DeviceBuffer::alloc(ctx, raw.len())?;
            dbuf.copy_from_host(&raw)?;
            let keep = keep_host_bytes_for_prefix
                .iter()
                .any(|p| tobj.id.starts_with(p));
            objects.push(LoadedTensorObject {
                id: tobj.id.clone(),
                geom,
                device_buf: Some(dbuf),
                host_pinned: None,
                raw_bytes: keep.then_some(raw),
            });
        }
        Ok(Self {
            objects,
            lora_terms: HashMap::new(),
        })
    }

    /// Uploads validated PEFT LoRA modules (`BF16` or `F32` cast to `BF16`) onto GPU and maps
    /// HuggingFace module names (`model.layers.N.self_attn.o_proj`, etc.) to canonical Infernix bindings.
    pub fn attach_peft_lora(
        &mut self,
        ctx: &CudaContext,
        adapter: &PeftLoraAdapter,
    ) -> ModelResult<()> {
        let to_bf16_raw = |raw: &[u8]| -> ModelResult<Vec<u8>> {
            match adapter.dtype {
                SafetensorsDType::BF16 => Ok(raw.to_vec()),
                SafetensorsDType::F32 => Ok(raw
                    .chunks_exact(4)
                    .flat_map(|c| {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        half::bf16::from_f32(v).to_bits().to_le_bytes()
                    })
                    .collect()),
                other => Err(ModelError::InvalidConfig(format!(
                    "unsupported LoRA adapter dtype {other:?}"
                ))),
            }
        };
        for (mod_path, m) in &adapter.modules {
            let a_raw = to_bf16_raw(&m.lora_a_raw)?;
            let b_raw = to_bf16_raw(&m.lora_b_raw)?;
            let mut a_buf = DeviceBuffer::alloc(ctx, a_raw.len())?;
            a_buf.copy_from_host(&a_raw)?;
            let mut b_buf = DeviceBuffer::alloc(ctx, b_raw.len())?;
            b_buf.copy_from_host(&b_raw)?;
            let term = DeviceLoraTerm {
                rank: m.rank as usize,
                scale: m.scale as f32,
                a_buf: Arc::new(a_buf),
                b_buf: Arc::new(b_buf),
            };
            let canonical = map_peft_module_to_binding(mod_path);
            self.lora_terms.insert(canonical, term.clone());
            self.lora_terms.insert(mod_path.clone(), term);
        }
        Ok(())
    }

    /// Resolves a bound logical tensor parameter by `name`, verifying `expected_shape`.
    pub fn bind(
        &self,
        dir: &Directory,
        name: &str,
        expected_shape: &[u64],
        expected_qtype: Option<QType>,
    ) -> ModelResult<DeviceWeight> {
        let binding = dir
            .bindings
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))?;
        if binding.parts.len() != 1 {
            return Err(ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: format!(
                    "multi-part logical bindings ({}) unsupported",
                    binding.parts.len()
                ),
            });
        }
        let expected_elems: u64 = expected_shape.iter().product();
        if binding.elements != expected_elems {
            return Err(ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: format!(
                    "elements {} != expected {expected_elems} ({expected_shape:?})",
                    binding.elements
                ),
            });
        }
        let part = &binding.parts[0];
        let obj = self
            .objects
            .get(part.object.0)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))?;
        if let Some(req_qt) = expected_qtype
            && obj.geom.format != req_qt
        {
            return Err(ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: format!("expected qtype {req_qt:?}, got {:?}", obj.geom.format),
            });
        }
        let dbuf = obj
            .device_buf
            .as_ref()
            .ok_or_else(|| ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: "weight object has no device buffer".into(),
            })?;
        let obj_elems: u64 = obj.geom.shape.iter().product();
        let backing =
            if part.begin == 0 && part.end == obj_elems && obj.geom.shape == expected_shape {
                DeviceWeightBacking::Direct {
                    device_ptr: dbuf.as_device_ptr(),
                    geom: obj.geom.clone(),
                }
            } else if obj.geom.layout == QuantLayout::Contiguous {
                let elem_bytes = dtype_size_for_qtype(obj.geom.format, name)?;
                let geom =
                    weight_geometry(obj.geom.format, QuantLayout::Contiguous, expected_shape)?;
                DeviceWeightBacking::Direct {
                    device_ptr: dbuf.as_device_ptr() + part.begin * elem_bytes,
                    geom,
                }
            } else if expected_shape.len() == 2 && obj.geom.shape.len() == 2 {
                let k = obj.geom.shape[1];
                if expected_shape[1] != k
                    || !part.begin.is_multiple_of(k)
                    || !part.end.is_multiple_of(k)
                {
                    return Err(ModelError::ShapeMismatch {
                        name: name.to_owned(),
                        detail: "quantized parent slice must align to whole rows".into(),
                    });
                }
                DeviceWeightBacking::QuantizedRowSlice {
                    parent_ptr: dbuf.as_device_ptr(),
                    parent_geom: obj.geom.clone(),
                    row_offset: (part.begin / k) as usize,
                    rows: expected_shape[0] as usize,
                    cols: k as usize,
                }
            } else {
                return Err(ModelError::ShapeMismatch {
                    name: name.to_owned(),
                    detail: format!(
                        "unsupported sub-slice on object '{}' ({:?})",
                        obj.id, obj.geom.shape
                    ),
                });
            };

        let policy = dir
            .uses
            .values()
            .find(|u| u.parameter == name)
            .and_then(|u| u.activation_policy);

        Ok(DeviceWeight {
            name: name.to_owned(),
            backing,
            activation_policy: policy,
            lora: self.lora_terms.get(name).cloned(),
        })
    }

    pub fn optional(
        &self,
        dir: &Directory,
        name: &str,
        expected_shape: &[u64],
        expected_qtype: Option<QType>,
    ) -> ModelResult<Option<DeviceWeight>> {
        if !dir.bindings.contains_key(name) {
            return Ok(None);
        }
        self.bind(dir, name, expected_shape, expected_qtype)
            .map(Some)
    }
}

fn dtype_size_for_qtype(q: QType, name: &str) -> ModelResult<u64> {
    use infernix_core::dtype::DType;
    let dt = match q {
        QType::Bf16 => DType::BF16,
        QType::Fp32 => DType::FP32,
        QType::Int32 => DType::I32,
        _ => {
            return Err(ModelError::ShapeMismatch {
                name: name.to_owned(),
                detail: format!("non-element-addressable qtype {q:?}"),
            });
        }
    };
    Ok(dtype_size(dt) as u64)
}

fn map_peft_module_to_binding(mod_path: &str) -> String {
    let trimmed = mod_path
        .strip_prefix("model.language_model.")
        .or_else(|| mod_path.strip_prefix("model."))
        .unwrap_or(mod_path);
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() == 4 && parts[0] == "layers" {
        let layer = parts[1];
        let leaf = match (parts[2], parts[3]) {
            ("self_attn", "q_proj") => "attention/query",
            ("self_attn", "k_proj") => "attention/key",
            ("self_attn", "v_proj") => "attention/value",
            ("self_attn", "o_proj") => "attention/output",
            ("mlp", "gate_proj") => "mlp/gate",
            ("mlp", "up_proj") => "mlp/up",
            ("mlp", "down_proj") => "mlp/down",
            ("linear_attn", "in_proj_z") => "gdn/z",
            ("linear_attn", "in_proj_a") => "gdn/a_projection",
            ("linear_attn", "in_proj_b") => "gdn/b_projection",
            ("linear_attn", "out_proj") => "gdn/output",
            _ => return trimmed.replace('.', "/"),
        };
        return format!("text/layers/{layer}/{leaf}");
    }
    trimmed.replace('.', "/")
}
