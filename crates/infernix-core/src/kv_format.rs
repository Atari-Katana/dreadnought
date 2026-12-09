//! KV-cache storage profiles, physical plane schemas, and page geometry (`paged-kv-cache.md`).

use crate::dtype::{DType, dtype_size};
use crate::error::{CoreError, CoreResult};

pub const D256_KV_CACHE_HEAD_DIM: i32 = 256;
pub const PAGED_KV_PAGE_SIZE: u32 = 64;
pub const KV_WINDOW_SINK_TOKENS: i32 = 64;
pub const KV_WINDOW_RING_TOKENS: i32 = 1024;
pub const KV_WINDOW_SLOTS: i32 = KV_WINDOW_SINK_TOKENS + KV_WINDOW_RING_TOKENS;
pub const KV_WINDOW_RECENT_TOKENS: i32 = 768;
pub const KV_WINDOW_INLINE_WIDTH: i32 = KV_WINDOW_RING_TOKENS - KV_WINDOW_RECENT_TOKENS;

/// Supported KV-cache storage codecs (`include/infernix/kv_format.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KvCacheStorage {
    BFloat16 = 0,
    Int8Group64 = 1,
    Fp8E4M3Row256 = 2,
    Nvfp4Group16 = 3,
    Fp8KeyNvfp4Value = 4,
    Vq2 = 5,
    Q4KeyVq2Value = 6,
    Bf16Packed = 7,
}

impl KvCacheStorage {
    /// Canonical CLI spelling (`bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`, `bf16p`).
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::BFloat16 => "bf16",
            Self::Int8Group64 => "int8",
            Self::Fp8E4M3Row256 => "fp8",
            Self::Nvfp4Group16 => "nvfp4",
            Self::Fp8KeyNvfp4Value => "k8v4",
            Self::Vq2 => "vq2",
            Self::Q4KeyVq2Value => "k4v2",
            Self::Bf16Packed => "bf16p",
        }
    }

    pub fn parse_cli_name(name: &str) -> CoreResult<Self> {
        match name {
            "bf16" => Ok(Self::BFloat16),
            "int8" => Ok(Self::Int8Group64),
            "fp8" => Ok(Self::Fp8E4M3Row256),
            "nvfp4" => Ok(Self::Nvfp4Group16),
            "k8v4" => Ok(Self::Fp8KeyNvfp4Value),
            "vq2" => Ok(Self::Vq2),
            "k4v2" => Ok(Self::Q4KeyVq2Value),
            "bf16p" => Ok(Self::Bf16Packed),
            _ => Err(CoreError::InvalidArgument(format!(
                "unknown KV cache storage format: {name}"
            ))),
        }
    }

    pub const fn has_exact_window(self) -> bool {
        matches!(self, Self::Vq2 | Self::Q4KeyVq2Value)
    }
}

/// Physical data and optional scale planes for one K or V vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvVectorLayout {
    pub data_dtype: DType,
    pub data_leading_extent: i32,
    pub scale_dtype: DType,
    pub scale_leading_extent: i32,
}

impl PagedKvVectorLayout {
    pub const fn has_scale(&self) -> bool {
        self.scale_leading_extent != 0
    }

    pub const fn physical_bytes(&self) -> usize {
        (self.data_leading_extent as usize) * dtype_size(self.data_dtype)
            + (self.scale_leading_extent as usize) * dtype_size(self.scale_dtype)
    }
}

/// Resolved physical plane schema for one paged KV layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStorageLayout {
    pub storage: KvCacheStorage,
    pub head_dim: i32,
    pub key: PagedKvVectorLayout,
    pub value: PagedKvVectorLayout,
}

impl PagedKvStorageLayout {
    pub const fn planes_per_layer(&self) -> usize {
        2 + (self.key.has_scale() as usize) + (self.value.has_scale() as usize)
    }

    pub const fn physical_bytes_per_token_head(&self) -> usize {
        self.key.physical_bytes() + self.value.physical_bytes()
    }
}

/// Resolves physical K/V code and scale plane schemas (`src/core/paged_kv_storage.h`).
pub fn paged_kv_storage_layout(
    storage: KvCacheStorage,
    head_dim: i32,
) -> CoreResult<PagedKvStorageLayout> {
    if head_dim <= 0 {
        return Err(CoreError::InvalidArgument(
            "KV-cache head dimension must be positive".into(),
        ));
    }
    let sym = |vec: PagedKvVectorLayout| PagedKvStorageLayout {
        storage,
        head_dim,
        key: vec,
        value: vec,
    };
    match storage {
        KvCacheStorage::BFloat16 => Ok(PagedKvStorageLayout {
            storage,
            head_dim,
            key: PagedKvVectorLayout {
                data_dtype: DType::BF16,
                data_leading_extent: head_dim,
                scale_dtype: DType::U8,
                scale_leading_extent: 0,
            },
            value: PagedKvVectorLayout {
                data_dtype: DType::FP16,
                data_leading_extent: head_dim,
                scale_dtype: DType::U8,
                scale_leading_extent: 0,
            },
        }),
        KvCacheStorage::Int8Group64 if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(sym(PagedKvVectorLayout {
                data_dtype: DType::I8,
                data_leading_extent: 256,
                scale_dtype: DType::FP16,
                scale_leading_extent: 4,
            }))
        }
        KvCacheStorage::Fp8E4M3Row256 if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(sym(PagedKvVectorLayout {
                data_dtype: DType::Fp8E4M3Fn,
                data_leading_extent: 256,
                scale_dtype: DType::FP16,
                scale_leading_extent: 1,
            }))
        }
        KvCacheStorage::Nvfp4Group16 if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(sym(PagedKvVectorLayout {
                data_dtype: DType::U8,
                data_leading_extent: 128,
                scale_dtype: DType::U8,
                scale_leading_extent: 16,
            }))
        }
        KvCacheStorage::Fp8KeyNvfp4Value if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(PagedKvStorageLayout {
                storage,
                head_dim,
                key: PagedKvVectorLayout {
                    data_dtype: DType::Fp8E4M3Fn,
                    data_leading_extent: 256,
                    scale_dtype: DType::FP16,
                    scale_leading_extent: 1,
                },
                value: PagedKvVectorLayout {
                    data_dtype: DType::U8,
                    data_leading_extent: 128,
                    scale_dtype: DType::U8,
                    scale_leading_extent: 16,
                },
            })
        }
        KvCacheStorage::Vq2 if head_dim == D256_KV_CACHE_HEAD_DIM => Ok(sym(PagedKvVectorLayout {
            data_dtype: DType::U8,
            data_leading_extent: 64,
            scale_dtype: DType::FP16,
            scale_leading_extent: 1,
        })),
        KvCacheStorage::Q4KeyVq2Value if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(PagedKvStorageLayout {
                storage,
                head_dim,
                key: PagedKvVectorLayout {
                    data_dtype: DType::U8,
                    data_leading_extent: 128,
                    scale_dtype: DType::FP16,
                    scale_leading_extent: 1,
                },
                value: PagedKvVectorLayout {
                    data_dtype: DType::U8,
                    data_leading_extent: 64,
                    scale_dtype: DType::FP16,
                    scale_leading_extent: 1,
                },
            })
        }
        KvCacheStorage::Bf16Packed if head_dim == D256_KV_CACHE_HEAD_DIM => {
            Ok(sym(PagedKvVectorLayout {
                data_dtype: DType::U8,
                data_leading_extent: 384,
                scale_dtype: DType::U8,
                scale_leading_extent: 8,
            }))
        }
        _ => Err(CoreError::InvalidArgument(format!(
            "unsupported paged KV-cache storage geometry: {:?} head_dim={head_dim}",
            storage
        ))),
    }
}

/// Lossless-route BF16 KV layout (both K and V stored as BF16 bit for bit).
pub fn paged_kv_lossless_storage_layout(head_dim: i32) -> CoreResult<PagedKvStorageLayout> {
    let mut layout = paged_kv_storage_layout(KvCacheStorage::BFloat16, head_dim)?;
    layout.value.data_dtype = DType::BF16;
    Ok(layout)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedKvPlaneOrder {
    PageMajor,
    HeadMajor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPlaneGeometry {
    pub dtype: DType,
    pub leading_extent: i32,
    pub head_extent: i32,
    pub alignment: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPageGeometry {
    pub page_tokens: u32,
    pub order: PagedKvPlaneOrder,
    pub planes: Vec<KvPlaneGeometry>,
}

impl KvPageGeometry {
    /// Total payload bytes per physical page group across all planes.
    pub fn bytes_per_page_group(&self) -> CoreResult<usize> {
        let mut total = 0usize;
        for plane in &self.planes {
            let plane_bytes = (plane.leading_extent as usize)
                .checked_mul(self.page_tokens as usize)
                .and_then(|v| v.checked_mul(plane.head_extent as usize))
                .and_then(|v| v.checked_mul(dtype_size(plane.dtype)))
                .ok_or(CoreError::Overflow("kv page group bytes"))?;
            total = total
                .checked_add(plane_bytes)
                .ok_or(CoreError::Overflow("kv page group bytes"))?;
        }
        Ok(total)
    }
}
