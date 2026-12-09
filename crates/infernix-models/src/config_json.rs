//! Shared strict JSON config extractors and interleaved MRoPE validator across models.

use infernix_artifact::schema::{require_members, require_u64};
use serde_json::Value;

use crate::error::{ModelError, ModelResult};

pub fn req_u32(v: &Value, label: &str, positive: bool) -> ModelResult<u32> {
    let n = require_u64(v, label, positive)?;
    u32::try_from(n).map_err(|_| ModelError::InvalidConfig(format!("{label}: exceeds u32")))
}

pub fn dim(obj: &Value, key: &str) -> ModelResult<u32> {
    req_u32(&obj[key], key, true)
}

pub fn pos_f32(obj: &Value, key: &str) -> ModelResult<f32> {
    let f = obj[key]
        .as_f64()
        .ok_or_else(|| ModelError::InvalidConfig(format!("{key} must be a real value")))?
        as f32;
    if !f.is_finite() || f <= 0.0 {
        return Err(ModelError::InvalidConfig(format!(
            "{key} must be positive finite FP32"
        )));
    }
    Ok(f)
}

pub struct ParsedMrope {
    pub theta: f32,
    pub partial: f32,
    pub rotary_dim: u32,
    pub section: [u32; 3],
    pub pair_axes: Vec<u8>,
}

pub fn parse_mrope_sections(v: &Value, head_dim: u32) -> ModelResult<ParsedMrope> {
    require_members(
        v,
        &["rope_theta", "partial_rotary_factor", "mrope_section"],
        &[],
        "text RoPE",
    )?;
    let theta = pos_f32(v, "rope_theta")?;
    let partial = pos_f32(v, "partial_rotary_factor")?;
    if partial > 1.0 {
        return Err(ModelError::InvalidConfig(
            "partial_rotary_factor exceeds one".into(),
        ));
    }
    let rotary_dim = ((head_dim as f64) * (partial as f64)) as u32;
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(ModelError::InvalidConfig(
            "rotary dimension must be positive and even".into(),
        ));
    }
    let arr = v["mrope_section"]
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| ModelError::InvalidConfig("MRoPE requires three sections".into()))?;
    let mrope_section = [
        req_u32(&arr[0], "MRoPE section", false)?,
        req_u32(&arr[1], "MRoPE section", false)?,
        req_u32(&arr[2], "MRoPE section", false)?,
    ];
    let sum: u64 = mrope_section.iter().map(|&x| u64::from(x)).sum();
    if sum != u64::from(rotary_dim / 2) {
        return Err(ModelError::InvalidConfig(
            "MRoPE sections differ from rotary width".into(),
        ));
    }
    let mut pair_axes = Vec::with_capacity((rotary_dim / 2) as usize);
    let mut counts = [0u32; 3];
    for pair in 0..(rotary_dim / 2) {
        let axis = if pair % 3 == 1 && pair < 3 * mrope_section[1] {
            1u8
        } else if pair % 3 == 2 && pair < 3 * mrope_section[2] {
            2u8
        } else {
            0u8
        };
        pair_axes.push(axis);
        counts[axis as usize] += 1;
    }
    if counts != mrope_section {
        return Err(ModelError::InvalidConfig(
            "MRoPE sections exceed interleaved axis ranges".into(),
        ));
    }
    Ok(ParsedMrope {
        theta,
        partial,
        rotary_dim,
        section: mrope_section,
        pair_axes,
    })
}
