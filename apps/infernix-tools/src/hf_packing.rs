//! Fused parent tensor packing (`parts`/`range` bindings) and v3 `uses` graph builder
//! matching `<REF>/tools/convert/recipe.py` and `<REF>/tools/convert/qwen3_5.py`.

use infernix_artifact::safetensors::{SafetensorsDType, SafetensorsFile};
use infernix_artifact::writer::{ArtifactWriter, ObjectWriteSpec};
use infernix_core::dtype::bf16_bits_to_f32;
use infernix_core::weight::{QType, QuantLayout, weight_geometry};
use serde_json::{Map, Value, json};

use crate::hf_config::{LayerMixer, NormalizedQwen35};
use crate::hf_tensors::TensorInventory;
use crate::quantize::{encode_f32_as_bf16_checked, quantize_f32_2d};

#[derive(Clone)]
pub enum RowSource {
    Full {
        shard: usize,
        src: String,
    },
    RowRange {
        shard: usize,
        src: String,
        row_start: u64,
        rows: u64,
    },
    InterleavedQ {
        shard: usize,
        src: String,
        heads: usize,
        head_dim: usize,
        take_gate: bool,
    },
}

#[derive(Clone)]
pub struct FusedMember {
    pub param: String,
    pub rows: u64,
    pub source: RowSource,
}

#[derive(Clone)]
pub struct FusedParentOp {
    pub id: String,
    pub cols: u64,
    pub qtype: QType,
    pub layout: QuantLayout,
    pub members: Vec<FusedMember>,
}

/// Returns `true` when `total_rows x cols` can be packed as one contiguous or quantized parent.
pub(crate) fn can_fuse_group(
    qtype: QType,
    layout: QuantLayout,
    total_rows: u64,
    cols: u64,
    allow_quantized: bool,
) -> bool {
    if !allow_quantized && layout != QuantLayout::Contiguous {
        return false;
    }
    total_rows > 0 && cols > 0 && weight_geometry(qtype, layout, &[total_rows, cols]).is_ok()
}

/// Emits one physical tensor object + whole-object or `parts`/`range` bindings + streaming op.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fused_group(
    specs: &mut Vec<ObjectWriteSpec>,
    bindings: &mut Map<String, Value>,
    fused_ops: &mut Vec<FusedParentOp>,
    parent_id: &str,
    cols: u64,
    qtype: QType,
    layout: QuantLayout,
    members: Vec<FusedMember>,
) -> Result<(), String> {
    if members.is_empty() {
        return Err(format!("{parent_id}: fused group cannot be empty"));
    }
    let total_rows = members
        .iter()
        .try_fold(0u64, |acc, m| acc.checked_add(m.rows))
        .ok_or_else(|| format!("{parent_id}: total_rows overflow"))?;
    let is_single = members.len() == 1 && members[0].param == parent_id;

    specs.push(ObjectWriteSpec::Tensor {
        id: parent_id.to_owned(),
        shape: vec![total_rows, cols],
        format: qtype,
        layout,
    });

    let mut row_cursor = 0u64;
    for m in &members {
        let end_row = row_cursor
            .checked_add(m.rows)
            .ok_or_else(|| format!("{parent_id}: row cursor overflow"))?;
        if is_single {
            bindings.insert(m.param.clone(), json!({ "object": parent_id }));
        } else {
            let elem_begin = row_cursor
                .checked_mul(cols)
                .ok_or_else(|| format!("{parent_id}: element begin overflow"))?;
            let elem_end = end_row
                .checked_mul(cols)
                .ok_or_else(|| format!("{parent_id}: element end overflow"))?;
            bindings.insert(
                m.param.clone(),
                json!({
                    "parts": [{ "object": parent_id, "range": [elem_begin, elem_end] }]
                }),
            );
        }
        row_cursor = end_row;
    }

    fused_ops.push(FusedParentOp {
        id: parent_id.to_owned(),
        cols,
        qtype,
        layout,
        members,
    });
    Ok(())
}

fn open_cached_shard<'a>(
    cache: &'a mut Option<(usize, SafetensorsFile)>,
    inv: &TensorInventory,
    shard: usize,
) -> Result<&'a SafetensorsFile, String> {
    let needs_open = cache.as_ref().is_none_or(|(idx, _)| *idx != shard);
    if needs_open {
        let path = inv
            .st_paths
            .get(shard)
            .ok_or_else(|| format!("shard index {shard} out of bounds"))?;
        let sf = SafetensorsFile::open(path).map_err(|e| e.to_string())?;
        *cache = Some((shard, sf));
    }
    Ok(&cache.as_ref().expect("opened shard").1)
}

fn read_member_f32(
    cache: &mut Option<(usize, SafetensorsFile)>,
    inv: &TensorInventory,
    m: &FusedMember,
    cols: u64,
) -> Result<Vec<f32>, String> {
    match &m.source {
        RowSource::Full { shard, src } => {
            let sf = open_cached_shard(cache, inv, *shard)?;
            sf.read_f32(src).map_err(|e| e.to_string())
        }
        RowSource::RowRange {
            shard,
            src,
            row_start,
            rows,
        } => {
            let sf = open_cached_shard(cache, inv, *shard)?;
            let begin = row_start
                .checked_mul(cols)
                .ok_or_else(|| format!("{src}: row_start overflow"))?;
            let span = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("{src}: row span overflow"))?;
            let end = begin
                .checked_add(span)
                .ok_or_else(|| format!("{src}: range end overflow"))?;
            sf.read_f32_range(src, begin, end)
                .map_err(|e| e.to_string())
        }
        RowSource::InterleavedQ {
            shard,
            src,
            heads,
            head_dim,
            take_gate,
        } => {
            let sf = open_cached_shard(cache, inv, *shard)?;
            let vals = sf.read_f32(src).map_err(|e| e.to_string())?;
            let cols_usize =
                usize::try_from(cols).map_err(|_| format!("{src}: cols exceeds usize"))?;
            let stride = head_dim
                .checked_mul(cols_usize)
                .ok_or_else(|| format!("{src}: head stride overflow"))?;
            let mut out = Vec::with_capacity(heads * stride);
            for h in 0..*heads {
                let half_off = if *take_gate { stride } else { 0 };
                let b = h * 2 * stride + half_off;
                out.extend_from_slice(&vals[b..b + stride]);
            }
            Ok(out)
        }
    }
}

/// Streams all queued fused-parent and split-projection tensor writes into `w`.
pub fn stream_fused_parents(
    inv: &TensorInventory,
    ops: &[FusedParentOp],
    w: &mut ArtifactWriter,
) -> Result<(), String> {
    let mut cache: Option<(usize, SafetensorsFile)> = None;
    for op in ops {
        let total_rows = op
            .members
            .iter()
            .try_fold(0u64, |acc, m| acc.checked_add(m.rows))
            .ok_or_else(|| format!("{}: total_rows overflow", op.id))?;
        let total_elems = usize::try_from(
            total_rows
                .checked_mul(op.cols)
                .ok_or_else(|| format!("{}: element count overflow", op.id))?,
        )
        .map_err(|_| format!("{}: tensor exceeds usize", op.id))?;

        let raw = if op.qtype == QType::Bf16 && op.layout == QuantLayout::Contiguous {
            let cap_bytes = total_elems
                .checked_mul(2)
                .ok_or_else(|| format!("{}: BF16 byte buffer overflows usize", op.id))?;
            let mut buf = Vec::with_capacity(cap_bytes);
            for m in &op.members {
                if let RowSource::Full { shard, src } = &m.source {
                    let sf = open_cached_shard(&mut cache, inv, *shard)?;
                    if sf.tensor(src).map_err(|e| e.to_string())?.dtype == SafetensorsDType::BF16 {
                        let bytes = sf.read_raw(src).map_err(|e| e.to_string())?;
                        if !bytes
                            .chunks_exact(2)
                            .all(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])).is_finite())
                        {
                            return Err(format!("tensor '{}' contains non-finite weight", op.id));
                        }
                        buf.extend_from_slice(&bytes);
                        continue;
                    }
                }
                let vals = read_member_f32(&mut cache, inv, m, op.cols)?;
                buf.extend_from_slice(&encode_f32_as_bf16_checked(&m.param, &vals)?);
            }
            buf
        } else {
            let mut vals = Vec::with_capacity(total_elems);
            for m in &op.members {
                vals.extend_from_slice(&read_member_f32(&mut cache, inv, m, op.cols)?);
            }
            quantize_f32_2d(&op.id, &vals, total_rows, op.cols, op.qtype)?
        };
        w.write_object(&op.id, &raw).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Builds canonical Infernix v3 `uses` records for every bound Qwen3.5 projection.
pub fn build_qwen3_5_uses(cfg: &NormalizedQwen35, bindings: &Map<String, Value>) -> Vec<Value> {
    let mut uses = Vec::new();
    let mut push = |param: &str, input: &str| {
        if bindings.contains_key(param) {
            uses.push(json!({
                "parameter": param,
                "input": input,
                "activation_policy": "A16Only",
            }));
        }
    };

    push("text/output_head", "text/final_hidden");

    for (i, &mk) in cfg.layer_types.iter().enumerate() {
        let lp = format!("text/layers/{i}/");
        let mixer_in = format!("{lp}mixer_input");
        let ffn_in = format!("{lp}ffn_input");
        match mk {
            LayerMixer::FullAttention => {
                for r in ["query", "gate", "key", "value"] {
                    push(&format!("{lp}attention/{r}"), &mixer_in);
                }
                push(
                    &format!("{lp}attention/output"),
                    &format!("{lp}attention/gated_output"),
                );
            }
            LayerMixer::LinearAttention => {
                for r in ["a_projection", "b_projection", "query", "key", "value", "z"] {
                    push(&format!("{lp}gdn/{r}"), &mixer_in);
                }
                push(&format!("{lp}gdn/output"), &format!("{lp}gdn/gated_output"));
            }
        }
        if cfg.is_moe {
            push(&format!("{lp}moe/router"), &ffn_in);
            push(&format!("{lp}moe/shared_score"), &ffn_in);
            push(&format!("{lp}moe/shared/gate"), &ffn_in);
            push(&format!("{lp}moe/shared/up"), &ffn_in);
            push(
                &format!("{lp}moe/shared/down"),
                &format!("{lp}moe/shared/product"),
            );
            for e in 0..cfg.dim("num_experts") {
                push(&format!("{lp}moe/experts/{e}/gate"), &ffn_in);
                push(&format!("{lp}moe/experts/{e}/up"), &ffn_in);
                push(
                    &format!("{lp}moe/experts/{e}/down"),
                    &format!("{lp}moe/experts/{e}/product"),
                );
            }
        } else {
            push(&format!("{lp}mlp/gate"), &ffn_in);
            push(&format!("{lp}mlp/up"), &ffn_in);
            push(&format!("{lp}mlp/down"), &format!("{lp}mlp/product"));
        }
    }

    if cfg.vision_json.is_some() {
        push("vision/patch_embedding", "vision/patch_input");
        for l in 0..cfg.vdim("depth") {
            let vp = format!("vision/layers/{l}/");
            let attn_in = format!("{vp}attention_input");
            let attn_out = format!("{vp}attention_output");
            for r in ["qkv", "query", "key", "value"] {
                push(&format!("{vp}attention/{r}"), &attn_in);
            }
            for r in ["proj", "output"] {
                push(&format!("{vp}attention/{r}"), &attn_out);
            }
            push(&format!("{vp}mlp/fc1"), &format!("{vp}mlp_input"));
            push(&format!("{vp}mlp/fc2"), &format!("{vp}mlp_activation"));
        }
        push("vision/merger/fc1", "vision/merger/input");
        push("vision/merger/fc2", "vision/merger/activation");
    }

    uses
}
