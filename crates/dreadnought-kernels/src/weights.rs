use crate::error::{KernelError, KernelResult};
use ahash::AHashMap;
use dreadnought_core::{align_up, DType, DeviceSliceView, MappedWeights, Shape};
use half::f16;

/// CUDA global memory coalescing alignment (256 bytes satisfies TensorCore & `uint4` vectorized loads).
pub const CUDA_TENSOR_ALIGN_BYTES: usize = 256;

#[derive(Clone, Debug)]
pub struct DeviceTensorBinding {
    pub view: DeviceSliceView,
    pub shape: Shape,
}

enum ArenaBacking {
    Host(#[allow(dead_code)] Vec<u8>),
    #[cfg(feature = "cuda")]
    Cuda(#[allow(dead_code)] cudarc::driver::CudaSlice<u8>),
}

/// Contiguous single-allocation GPU weight arena holding all tensors for either the Target LLM
/// or the co-resident Speculative Draft LLM with zero dynamic per-layer fragmentation.
pub struct WeightArena {
    bindings: AHashMap<String, DeviceTensorBinding>,
    total_allocated_bytes: usize,
    backing: ArenaBacking,
}

type PackingPlanEntry = (String, usize, usize, DType, Shape);

impl WeightArena {
    pub fn upload_from_mmap(mapped: &MappedWeights) -> KernelResult<Self> {
        let (plan, total_bytes) = Self::build_packing_plan(mapped);
        let mut backing = vec![0u8; total_bytes];
        let base_ptr = backing.as_ptr() as u64;
        let mut bindings = AHashMap::with_capacity(plan.len());
        for (name, arena_offset, byte_len, dtype, shape) in plan {
            let src = mapped.tensor_bytes(&name)?;
            backing[arena_offset..arena_offset + byte_len].copy_from_slice(src);
            bindings.insert(
                name,
                DeviceTensorBinding {
                    view: DeviceSliceView {
                        device_ptr: base_ptr + (arena_offset as u64),
                        byte_len,
                        dtype,
                    },
                    shape,
                },
            );
        }
        Ok(Self {
            bindings,
            total_allocated_bytes: total_bytes,
            backing: ArenaBacking::Host(backing),
        })
    }

    #[cfg(feature = "cuda")]
    pub fn upload_from_mmap_cuda(
        mapped: &MappedWeights,
        device: &std::sync::Arc<cudarc::driver::CudaDevice>,
    ) -> KernelResult<Self> {
        use cudarc::driver::DevicePtr;
        let (plan, total_bytes) = Self::build_packing_plan(mapped);
        let device_buf = unsafe { device.alloc::<u8>(total_bytes.max(CUDA_TENSOR_ALIGN_BYTES))? };
        let base_ptr = *device_buf.device_ptr();
        let mut bindings = AHashMap::with_capacity(plan.len());
        for (name, arena_offset, byte_len, dtype, shape) in plan {
            let src = mapped.tensor_bytes(&name)?;
            let dst_ptr = base_ptr + (arena_offset as u64);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(dst_ptr, src, *device.cu_stream())?;
            }
            bindings.insert(
                name,
                DeviceTensorBinding {
                    view: DeviceSliceView {
                        device_ptr: dst_ptr,
                        byte_len,
                        dtype,
                    },
                    shape,
                },
            );
        }
        device.synchronize()?;
        Ok(Self {
            bindings,
            total_allocated_bytes: total_bytes,
            backing: ArenaBacking::Cuda(device_buf),
        })
    }

    #[inline]
    pub fn is_cuda_resident(&self) -> bool {
        match self.backing {
            ArenaBacking::Host(_) => false,
            #[cfg(feature = "cuda")]
            ArenaBacking::Cuda(_) => true,
        }
    }

    fn build_packing_plan(mapped: &MappedWeights) -> (Vec<PackingPlanEntry>, usize) {
        let mut sorted: Vec<_> = mapped.descriptors().collect();
        sorted.sort_by_key(|d| d.mmap_offset);
        let mut cursor = 0usize;
        let mut plan = Vec::with_capacity(sorted.len());
        for desc in sorted {
            cursor = align_up(cursor, CUDA_TENSOR_ALIGN_BYTES);
            plan.push((
                desc.name.clone(),
                cursor,
                desc.byte_len,
                desc.dtype,
                desc.shape.clone(),
            ));
            cursor += desc.byte_len;
        }
        (plan, cursor)
    }

    #[inline]
    pub fn total_allocated_bytes(&self) -> usize {
        self.total_allocated_bytes
    }

    #[inline]
    pub fn get(&self, name: &str) -> KernelResult<&DeviceTensorBinding> {
        self.bindings.get(name).ok_or_else(|| {
            KernelError::Core(dreadnought_core::DreadnoughtError::MissingTensor(
                name.into(),
            ))
        })
    }
}

/// Dequantizes GGUF `Q8_0` blocks (`34 bytes` = `f16` scale + `32 x i8`) into `out: &mut [f32]`.
pub fn dequantize_q8_0_to_f32(raw_blocks: &[u8], out: &mut [f32]) -> KernelResult<()> {
    if !raw_blocks.len().is_multiple_of(34) || out.len() != (raw_blocks.len() / 34) * 32 {
        return Err(KernelError::InvalidDimension(
            "Q8_0 buffer must be 34-byte blocks matching 32 output elements per block",
        ));
    }
    for (blk_bytes, dst_chunk) in raw_blocks.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([blk_bytes[0], blk_bytes[1]]).to_f32();
        for (i, &q_u8) in blk_bytes[2..34].iter().enumerate() {
            dst_chunk[i] = d * ((q_u8 as i8) as f32);
        }
    }
    Ok(())
}

/// Dequantizes GGUF `Q4_K` super-blocks (`144 bytes` per `256` elements) into `out: &mut [f32]`.
/// Matches `dequantize_row_q4_K` in `ggml-quants.c` bit-for-bit.
pub fn dequantize_q4_k_to_f32(raw_blocks: &[u8], out: &mut [f32]) -> KernelResult<()> {
    if !raw_blocks.len().is_multiple_of(144) || out.len() != (raw_blocks.len() / 144) * 256 {
        return Err(KernelError::InvalidDimension(
            "Q4_K buffer must be 144-byte super-blocks matching 256 output elements per block",
        ));
    }
    for (blk, dst) in raw_blocks.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        let mut out_idx = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = unpack_q4_k_scale_min(is, scales);
            let (sc2, m2) = unpack_q4_k_scale_min(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
            for &byte in q_slice {
                dst[out_idx] = d1 * ((byte & 0x0F) as f32) - min1;
                out_idx += 1;
            }
            for &byte in q_slice {
                dst[out_idx] = d2 * ((byte >> 4) as f32) - min2;
                out_idx += 1;
            }
            is += 2;
        }
    }
    Ok(())
}

/// Dequantizes GGUF `Q6_K` super-blocks (`210 bytes` per `256` elements:
/// `ql[0..128]`, `qh[128..192]`, `scales[192..208]`, `f16 d[208..210]`) into `out: &mut [f32]`.
/// Exact bit-level match to `dequantize_row_q6_K` in `ggml-quants.c`.
pub fn dequantize_q6_k_to_f32(raw_blocks: &[u8], out: &mut [f32]) -> KernelResult<()> {
    if !raw_blocks.len().is_multiple_of(210) || out.len() != (raw_blocks.len() / 210) * 256 {
        return Err(KernelError::InvalidDimension(
            "Q6_K buffer must be 210-byte super-blocks matching 256 output elements per block",
        ));
    }
    for (blk, dst) in raw_blocks.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        for half_idx in 0..2 {
            let ql_half = &ql[half_idx * 64..(half_idx + 1) * 64];
            let qh_half = &qh[half_idx * 32..(half_idx + 1) * 32];
            let sc_half = &scales[half_idx * 8..(half_idx + 1) * 8];
            let dst_half = &mut dst[half_idx * 128..(half_idx + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let ql0 = ql_half[l];
                let ql32 = ql_half[l + 32];
                let qh_byte = qh_half[l];

                let q1 = (((ql0 & 0x0F) | ((qh_byte & 3) << 4)) as i8) - 32;
                let q2 = (((ql32 & 0x0F) | (((qh_byte >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql0 >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql32 >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8) - 32;

                let s0 = (sc_half[is] as i8) as f32;
                let s2 = (sc_half[is + 2] as i8) as f32;
                let s4 = (sc_half[is + 4] as i8) as f32;
                let s6 = (sc_half[is + 6] as i8) as f32;

                dst_half[l] = d * s0 * (q1 as f32);
                dst_half[l + 32] = d * s2 * (q2 as f32);
                dst_half[l + 64] = d * s4 * (q3 as f32);
                dst_half[l + 96] = d * s6 * (q4 as f32);
            }
        }
    }
    Ok(())
}

#[inline]
fn unpack_q4_k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

/// Embedded NVRTC CUDA C kernels for register-level `Q8_0` & `Q4_K` dequantization.
pub const GGUF_DEQUANT_CUDA_SRC: &str = r#"
#include <cuda_fp16.h>

extern "C" __global__ void dequantize_q8_0_kernel(
    const unsigned char* __restrict__ blocks, // 34 bytes per block
    float* __restrict__ out,
    const int num_blocks)
{
    const int blk_idx = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (blk_idx >= num_blocks || lane >= 32) return;
    const unsigned char* b = blocks + ((size_t)blk_idx * 34);
    const unsigned short d_bits = ((unsigned short)b[0]) | (((unsigned short)b[1]) << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const signed char q = (signed char)(b[2 + lane]);
    out[blk_idx * 32 + lane] = d * ((float)q);
}
"#;
