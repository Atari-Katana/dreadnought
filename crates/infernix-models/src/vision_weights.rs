//! Logical weight bindings for shared ViT VisionTower components (`src/models/qwen3_5/load/vision.cpp`).

use half::bf16;
use infernix_artifact::schema::Directory;
use infernix_core::cuda::{CUdeviceptr, CudaDriver};
use infernix_core::weight::QType;

use crate::error::ModelResult;
use crate::qwen3_5_config::VisionConfig;
use crate::weights_loader::{ArtifactWeightStore, DeviceWeight};

pub struct VisionBlockWeights {
    pub norm1_w: DeviceWeight,
    pub norm1_b: DeviceWeight,
    pub norm2_w: DeviceWeight,
    pub norm2_b: DeviceWeight,
    pub qkv: DeviceWeight,
    pub qkv_bias: DeviceWeight,
    pub proj: DeviceWeight,
    pub proj_bias: DeviceWeight,
    pub fc1: DeviceWeight,
    pub fc1_bias: DeviceWeight,
    pub fc2: DeviceWeight,
    pub fc2_bias: DeviceWeight,
}

pub struct VisionTowerWeights {
    pub patch_proj: DeviceWeight,
    pub patch_bias: DeviceWeight,
    pub pos_embed: Vec<f32>,
    pub merger_norm_w: DeviceWeight,
    pub merger_norm_b: DeviceWeight,
    pub merger_fc1: DeviceWeight,
    pub merger_fc1_bias: DeviceWeight,
    pub merger_fc2: DeviceWeight,
    pub merger_fc2_bias: DeviceWeight,
    pub blocks: Vec<VisionBlockWeights>,
}

/// Binds Qwen3.5 / Qwen4 ViT parameters from `store`.
pub fn bind_qwen3_5_vision_weights(
    store: &ArtifactWeightStore,
    dir: &Directory,
    cfg: &VisionConfig,
    text_hidden_size: u32,
) -> ModelResult<VisionTowerWeights> {
    let h = u64::from(cfg.hidden_size);
    let ir = u64::from(cfg.intermediate_size);
    let pw = u64::from(cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * 3);
    let mw = u64::from(cfg.spatial_merge_size * cfg.spatial_merge_size * cfg.hidden_size);
    let th = u64::from(text_hidden_size);

    let patch_proj = store.bind(dir, "vision/patch_embedding", &[h, pw], None)?;
    let patch_bias = store.bind(dir, "vision/patch_embedding_bias", &[h], Some(QType::Bf16))?;
    let pos_w = store.bind(
        dir,
        "vision/position_embedding",
        &[u64::from(cfg.num_position_embeddings), h],
        Some(QType::Bf16),
    )?;
    let pos_embed = download_bf16_vec(
        pos_w.direct_ptr()?,
        (cfg.num_position_embeddings as usize) * (cfg.hidden_size as usize),
    )?;

    let mut blocks = Vec::with_capacity(cfg.depth as usize);
    for l in 0..cfg.depth {
        let p = format!("vision/layers/{l}/");
        blocks.push(VisionBlockWeights {
            norm1_w: store.bind(dir, &format!("{p}norm1/weight"), &[h], Some(QType::Bf16))?,
            norm1_b: store.bind(dir, &format!("{p}norm1/bias"), &[h], Some(QType::Bf16))?,
            norm2_w: store.bind(dir, &format!("{p}norm2/weight"), &[h], Some(QType::Bf16))?,
            norm2_b: store.bind(dir, &format!("{p}norm2/bias"), &[h], Some(QType::Bf16))?,
            qkv: store.bind(dir, &format!("{p}attention/qkv"), &[3 * h, h], None)?,
            qkv_bias: store.bind(
                dir,
                &format!("{p}attention/qkv_bias"),
                &[3 * h],
                Some(QType::Bf16),
            )?,
            proj: store.bind(dir, &format!("{p}attention/proj"), &[h, h], None)?,
            proj_bias: store.bind(
                dir,
                &format!("{p}attention/proj_bias"),
                &[h],
                Some(QType::Bf16),
            )?,
            fc1: store.bind(dir, &format!("{p}mlp/fc1"), &[ir, h], None)?,
            fc1_bias: store.bind(dir, &format!("{p}mlp/fc1_bias"), &[ir], Some(QType::Bf16))?,
            fc2: store.bind(dir, &format!("{p}mlp/fc2"), &[h, ir], None)?,
            fc2_bias: store.bind(dir, &format!("{p}mlp/fc2_bias"), &[h], Some(QType::Bf16))?,
        });
    }

    Ok(VisionTowerWeights {
        patch_proj,
        patch_bias,
        pos_embed,
        merger_norm_w: store.bind(dir, "vision/merger/norm/weight", &[h], Some(QType::Bf16))?,
        merger_norm_b: store.bind(dir, "vision/merger/norm/bias", &[h], Some(QType::Bf16))?,
        merger_fc1: store.bind(dir, "vision/merger/fc1", &[mw, mw], None)?,
        merger_fc1_bias: store.bind(dir, "vision/merger/fc1_bias", &[mw], Some(QType::Bf16))?,
        merger_fc2: store.bind(dir, "vision/merger/fc2", &[th, mw], None)?,
        merger_fc2_bias: store.bind(dir, "vision/merger/fc2_bias", &[th], Some(QType::Bf16))?,
        blocks,
    })
}

fn download_bf16_vec(ptr: CUdeviceptr, len: usize) -> ModelResult<Vec<f32>> {
    let mut raw = vec![0u8; len * 2];
    let drv = CudaDriver::global()?;
    let rc = unsafe { (drv.cu_memcpy_d_to_h)(raw.as_mut_ptr().cast(), ptr, raw.len()) };
    drv.check(rc, "cuMemcpyDtoH_v2")?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}
