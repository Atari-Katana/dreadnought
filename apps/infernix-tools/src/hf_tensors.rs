//! Hugging Face Safetensors inventory and canonical Qwen3.5 text tensor planning.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use infernix_artifact::safetensors::{SafetensorsDType, SafetensorsFile, SafetensorsTensor};
use infernix_artifact::writer::ObjectWriteSpec;
use infernix_core::weight::{QType, QuantLayout};
use serde_json::{Map, Value, json};

use crate::hf_config::{LayerMixer, NormalizedQwen35};
use crate::hf_mixers::{plan_attn, plan_gdn};
use crate::hf_moe::plan_moe;
use crate::hf_packing::{
    FusedMember, FusedParentOp, RowSource, build_qwen3_5_uses, can_fuse_group, emit_fused_group,
};
use crate::hf_vision::plan_vision;
use crate::quantize::{TargetDType, plan_tensor_spec};

pub struct TensorInventory {
    pub st_paths: Vec<PathBuf>,
    pub by_name: HashMap<String, (usize, SafetensorsTensor)>,
}

impl TensorInventory {
    pub fn scan(input_dir: &Path) -> Result<Self, String> {
        let mut st_paths: Vec<PathBuf> = fs::read_dir(input_dir)
            .map_err(|e| format!("cannot read '{}': {e}", input_dir.display()))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
            })
            .collect();
        st_paths.sort();
        if st_paths.is_empty() {
            return Err(format!(
                "no .safetensors files in '{}'",
                input_dir.display()
            ));
        }
        let mut by_name = HashMap::new();
        for (idx, p) in st_paths.iter().enumerate() {
            let sf = SafetensorsFile::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            for (name, t) in sf.tensors() {
                if by_name.insert(name.clone(), (idx, t.clone())).is_some() {
                    return Err(format!("duplicate tensor '{name}' across shards"));
                }
            }
        }
        Ok(Self { st_paths, by_name })
    }

    pub fn has_canonical(&self) -> bool {
        self.by_name.contains_key("text/token_embedding")
            || self.by_name.keys().any(|k| k.starts_with("text/layers/"))
    }

    pub fn has_vision(&self) -> bool {
        self.by_name
            .contains_key("model.visual.patch_embed.proj.weight")
            || self.by_name.keys().any(|k| k.starts_with("vision/"))
    }
}

#[derive(Clone)]
pub enum TensorOp {
    Direct {
        src: String,
        dst: String,
        shape: Vec<u64>,
        qtype: QType,
        layout: QuantLayout,
    },
    Conv1d(String, String, usize, usize),
}

pub struct PlannedModelTensors {
    pub specs: Vec<ObjectWriteSpec>,
    pub bindings: Map<String, Value>,
    pub uses: Vec<Value>,
    pub ops_by_shard: Vec<Vec<TensorOp>>,
    pub fused_ops: Vec<FusedParentOp>,
}

pub(crate) type GroupMemberPlan = (String, u64, QType, QuantLayout, RowSource);

pub(crate) struct Planner<'a> {
    pub inv: &'a TensorInventory,
    eff: TargetDType,
    specs: Vec<ObjectWriteSpec>,
    bindings: Map<String, Value>,
    pub(crate) ops: Vec<Vec<TensorOp>>,
    pub(crate) fused_ops: Vec<FusedParentOp>,
}

impl<'a> Planner<'a> {
    fn new(inv: &'a TensorInventory, target: TargetDType) -> Self {
        let eff = if target == TargetDType::Auto {
            TargetDType::Bf16
        } else {
            target
        };
        Self {
            inv,
            eff,
            specs: Vec::new(),
            bindings: Map::new(),
            ops: vec![Vec::new(); inv.st_paths.len()],
            fused_ops: Vec::new(),
        }
    }

    pub(crate) fn req(
        &self,
        name: &str,
        exp: &[u64],
    ) -> Result<(usize, &SafetensorsTensor), String> {
        let (idx, t) = self
            .inv
            .by_name
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != exp {
            return Err(format!("{name}: shape {:?} != expected {exp:?}", t.shape));
        }
        Ok((*idx, t))
    }

    pub(crate) fn plan_2d(
        &self,
        dst: &str,
        sh: &[u64],
        dtype: SafetensorsDType,
    ) -> Result<(QType, QuantLayout), String> {
        let st = SafetensorsTensor {
            name: dst.into(),
            dtype,
            shape: sh.to_vec(),
            data_begin: 0,
            data_end: 0,
        };
        plan_tensor_spec(dst, &st, self.eff)
    }

    fn push_direct(
        &mut self,
        idx: usize,
        src: &str,
        dst: &str,
        shape: Vec<u64>,
        qtype: QType,
        layout: QuantLayout,
    ) {
        self.push(dst, shape.clone(), qtype, layout);
        self.ops[idx].push(TensorOp::Direct {
            src: src.into(),
            dst: dst.into(),
            shape,
            qtype,
            layout,
        });
    }

    pub(crate) fn add_patch_embed(
        &mut self,
        src: &str,
        dst: &str,
        exp_5d: &[u64],
        dst_2d: &[u64],
    ) -> Result<(), String> {
        let (idx, t) = self
            .inv
            .by_name
            .get(src)
            .ok_or_else(|| format!("missing tensor '{src}'"))?;
        if t.shape != exp_5d && t.shape != dst_2d {
            return Err(format!(
                "{src}: shape {:?} != {exp_5d:?} or {dst_2d:?}",
                t.shape
            ));
        }
        let (qtype, layout) = self.plan_2d(dst, dst_2d, t.dtype)?;
        self.push_direct(*idx, src, dst, dst_2d.to_vec(), qtype, layout);
        Ok(())
    }

    fn one(&mut self, src: &str, dst: &str, sh: Vec<u64>, fix: u8) -> Result<(), String> {
        let (idx, t) = self.req(src, &sh)?;
        let (qtype, layout) = match fix {
            1 => (QType::Bf16, QuantLayout::Contiguous),
            2 => (QType::Fp32, QuantLayout::Contiguous),
            _ => self.plan_2d(dst, &sh, t.dtype)?,
        };
        self.push_direct(idx, src, dst, sh, qtype, layout);
        Ok(())
    }

    pub(crate) fn push(&mut self, dst: &str, shape: Vec<u64>, format: QType, layout: QuantLayout) {
        self.specs.push(ObjectWriteSpec::Tensor {
            id: dst.into(),
            shape,
            format,
            layout,
        });
        self.bindings.insert(dst.into(), json!({ "object": dst }));
    }

    pub(crate) fn plan_full_member(
        &self,
        src: &str,
        dst: &str,
        rows: u64,
        cols: u64,
    ) -> Result<GroupMemberPlan, String> {
        let (idx, t) = self.req(src, &[rows, cols])?;
        let (qtype, layout) = self.plan_2d(dst, &[rows, cols], t.dtype)?;
        Ok((
            dst.into(),
            rows,
            qtype,
            layout,
            RowSource::Full {
                shard: idx,
                src: src.into(),
            },
        ))
    }

    pub(crate) fn emit_group_or_separate(
        &mut self,
        parent_id: &str,
        cols: u64,
        allow_quantized: bool,
        items: Vec<GroupMemberPlan>,
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        let (qt0, ly0) = (items[0].2, items[0].3);
        let all_match = items.iter().all(|it| it.2 == qt0 && it.3 == ly0);
        let total_rows = items.iter().try_fold(0u64, |a, it| a.checked_add(it.1));
        if all_match
            && let Some(tr) = total_rows
            && can_fuse_group(qt0, ly0, tr, cols, allow_quantized)
        {
            let members = items
                .into_iter()
                .map(|(param, rows, _, _, source)| FusedMember {
                    param,
                    rows,
                    source,
                })
                .collect();
            return emit_fused_group(
                &mut self.specs,
                &mut self.bindings,
                &mut self.fused_ops,
                parent_id,
                cols,
                qt0,
                ly0,
                members,
            );
        }
        for (param, rows, qtype, layout, source) in items {
            let member = FusedMember {
                param: param.clone(),
                rows,
                source,
            };
            emit_fused_group(
                &mut self.specs,
                &mut self.bindings,
                &mut self.fused_ops,
                &param,
                cols,
                qtype,
                layout,
                vec![member],
            )?;
        }
        Ok(())
    }

    pub(crate) fn emit_4_2_1(
        &mut self,
        p4_id: &str,
        p2a_id: &str,
        p2b_id: &str,
        cols: u64,
        allow_quantized: bool,
        items: [GroupMemberPlan; 4],
    ) -> Result<(), String> {
        let [a, b, c, d] = items;
        let all_match = [(b.2, b.3), (c.2, c.3), (d.2, d.3)]
            .into_iter()
            .all(|pair| pair == (a.2, a.3));
        if all_match
            && let Some(sum4) = [b.1, c.1, d.1]
                .into_iter()
                .try_fold(a.1, |acc, r| acc.checked_add(r))
            && can_fuse_group(a.2, a.3, sum4, cols, allow_quantized)
        {
            return self.emit_group_or_separate(p4_id, cols, allow_quantized, vec![a, b, c, d]);
        }
        self.emit_group_or_separate(p2a_id, cols, allow_quantized, vec![a, b])?;
        self.emit_group_or_separate(p2b_id, cols, allow_quantized, vec![c, d])
    }

    pub(crate) fn scope<'b>(&'b mut self, sp: &'b str, lp: &'b str) -> Scope<'a, 'b> {
        Scope { p: self, sp, lp }
    }
}

pub(crate) struct Scope<'a, 'b> {
    p: &'b mut Planner<'a>,
    sp: &'b str,
    lp: &'b str,
}

impl<'a, 'b> Scope<'a, 'b> {
    fn go(&mut self, s: &str, d: &str, sh: Vec<u64>, fix: u8) -> Result<(), String> {
        let (src, dst) = (format!("{}{s}", self.sp), format!("{}{d}", self.lp));
        self.p.one(&src, &dst, sh, fix)
    }
    pub(crate) fn bf1(&mut self, s: &str, d: &str, n: u64) -> Result<(), String> {
        self.go(s, d, vec![n], 1)
    }
    pub(crate) fn f32_1(&mut self, s: &str, d: &str, n: u64) -> Result<(), String> {
        self.go(s, d, vec![n], 2)
    }
    pub(crate) fn bf2(&mut self, s: &str, d: &str, r: u64, c: u64) -> Result<(), String> {
        self.go(s, d, vec![r, c], 1)
    }
    pub(crate) fn mat(&mut self, s: &str, d: &str, r: u64, c: u64) -> Result<(), String> {
        self.go(s, d, vec![r, c], 0)
    }
    pub(crate) fn swiglu(
        &mut self,
        sp_sub: &str,
        lp_sub: &str,
        ir: u64,
        h: u64,
    ) -> Result<(), String> {
        let gate = self.p.plan_full_member(
            &format!("{}{sp_sub}gate_proj.weight", self.sp),
            &format!("{}{lp_sub}gate", self.lp),
            ir,
            h,
        )?;
        let up = self.p.plan_full_member(
            &format!("{}{sp_sub}up_proj.weight", self.sp),
            &format!("{}{lp_sub}up", self.lp),
            ir,
            h,
        )?;
        let parent_id = format!("{}{lp_sub}gate+up", self.lp);
        self.p
            .emit_group_or_separate(&parent_id, h, true, vec![gate, up])?;
        self.mat(
            &format!("{sp_sub}down_proj.weight"),
            &format!("{lp_sub}down"),
            h,
            ir,
        )
    }
}

pub fn plan_qwen3_5_tensors(
    cfg: &NormalizedQwen35,
    inv: &TensorInventory,
    target: TargetDType,
) -> Result<PlannedModelTensors, String> {
    let mut p = Planner::new(inv, target);
    if inv.has_canonical() {
        let mut names: Vec<&String> = inv.by_name.keys().collect();
        names.sort();
        for name in names {
            let (idx, t) = &inv.by_name[name];
            let dt = if name.ends_with("/a_log") || name.ends_with("/dt_bias") {
                TargetDType::Fp32
            } else if name == "text/token_embedding"
                || name.contains("norm")
                || name.ends_with("/convolution")
                || name.ends_with("_bias")
                || name == "vision/position_embedding"
            {
                TargetDType::Bf16
            } else {
                p.eff
            };
            let (qtype, layout) = plan_tensor_spec(name, t, dt)?;
            p.push_direct(*idx, name, name, t.shape.clone(), qtype, layout);
        }
        if cfg.text_json["tie_word_embeddings"] == Value::Bool(true)
            && !inv.by_name.contains_key("text/output_head")
        {
            p.bindings.insert(
                "text/output_head".into(),
                json!({ "object": "text/token_embedding" }),
            );
        }
        let uses = build_qwen3_5_uses(cfg, &p.bindings);
        return Ok(PlannedModelTensors {
            specs: p.specs,
            bindings: p.bindings,
            uses,
            ops_by_shard: p.ops,
            fused_ops: p.fused_ops,
        });
    }

    let sp0 = if inv
        .by_name
        .keys()
        .any(|k| k.starts_with("model.language_model."))
    {
        "model.language_model."
    } else {
        "model."
    };
    let (h, v) = (
        u64::from(cfg.dim("hidden_size")),
        u64::from(cfg.dim("vocab_size")),
    );
    p.one(
        &format!("{sp0}embed_tokens.weight"),
        "text/token_embedding",
        vec![v, h],
        1,
    )?;
    if cfg.text_json["tie_word_embeddings"] == Value::Bool(true) {
        p.bindings.insert(
            "text/output_head".into(),
            json!({ "object": "text/token_embedding" }),
        );
    } else if inv.by_name.contains_key("lm_head.weight") {
        p.one("lm_head.weight", "text/output_head", vec![v, h], 0)?;
    } else {
        return Err("missing 'lm_head.weight' (tie_word_embeddings=false)".into());
    }
    p.one(&format!("{sp0}norm.weight"), "text/final_norm", vec![h], 1)?;

    for (i, &mk) in cfg.layer_types.iter().enumerate() {
        let (lp, sp) = (format!("text/layers/{i}/"), format!("{sp0}layers.{i}."));
        {
            let mut sc = p.scope(&sp, &lp);
            sc.bf1("input_layernorm.weight", "input_norm", h)?;
            sc.bf1("post_attention_layernorm.weight", "post_attention_norm", h)?;
        }
        match mk {
            LayerMixer::FullAttention => plan_attn(&mut p, cfg, &lp, &sp, h)?,
            LayerMixer::LinearAttention => plan_gdn(&mut p, cfg, &lp, &sp, h)?,
        }
        if cfg.is_moe {
            plan_moe(&mut p, cfg, &lp, &sp, h)?;
        } else {
            let ir = u64::from(cfg.dim("intermediate_size"));
            p.scope(&sp, &lp).swiglu("mlp.", "mlp/", ir, h)?;
        }
    }
    if cfg.vision_json.is_some() {
        plan_vision(&mut p, cfg, h)?;
    }
    let uses = build_qwen3_5_uses(cfg, &p.bindings);
    Ok(PlannedModelTensors {
        specs: p.specs,
        bindings: p.bindings,
        uses,
        ops_by_shard: p.ops,
        fused_ops: p.fused_ops,
    })
}
