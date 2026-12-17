//! Vision tower tensor planning (`model.visual.*` -> `vision/*`) for Qwen3.5 VLM artifacts.

use crate::hf_config::NormalizedQwen35;
use crate::hf_tensors::Planner;

pub(crate) fn plan_vision(
    p: &mut Planner<'_>,
    cfg: &NormalizedQwen35,
    th: u64,
) -> Result<(), String> {
    let vd = |k| u64::from(cfg.vdim(k));
    let (h, ir, ps, pt, sm, np) = (
        vd("hidden_size"),
        vd("intermediate_size"),
        vd("patch_size"),
        vd("temporal_patch_size"),
        vd("spatial_merge_size"),
        vd("num_position_embeddings"),
    );
    let pw = 3u64
        .checked_mul(pt)
        .and_then(|v| v.checked_mul(ps))
        .and_then(|v| v.checked_mul(ps))
        .ok_or("vision patch_width overflow")?;
    let mw = sm
        .checked_mul(sm)
        .and_then(|v| v.checked_mul(h))
        .ok_or("vision merge_width overflow")?;

    p.add_patch_embed(
        "model.visual.patch_embed.proj.weight",
        "vision/patch_embedding",
        &[h, 3, pt, ps, ps],
        &[h, pw],
    )?;
    {
        let mut sc = p.scope("model.visual.", "vision/");
        sc.bf1("patch_embed.proj.bias", "patch_embedding_bias", h)?;
        sc.bf2("pos_embed.weight", "position_embedding", np, h)?;
        sc.bf1("merger.norm.weight", "merger/norm/weight", h)?;
        sc.bf1("merger.norm.bias", "merger/norm/bias", h)?;
        sc.mat("merger.linear_fc1.weight", "merger/fc1", mw, mw)?;
        sc.bf1("merger.linear_fc1.bias", "merger/fc1_bias", mw)?;
        sc.mat("merger.linear_fc2.weight", "merger/fc2", th, mw)?;
        sc.bf1("merger.linear_fc2.bias", "merger/fc2_bias", th)?;
    }
    for l in 0..cfg.vdim("depth") {
        let (vp, vsp) = (
            format!("vision/layers/{l}/"),
            format!("model.visual.blocks.{l}."),
        );
        let mut sc = p.scope(&vsp, &vp);
        for n in ["norm1", "norm2"] {
            sc.bf1(&format!("{n}.weight"), &format!("{n}/weight"), h)?;
            sc.bf1(&format!("{n}.bias"), &format!("{n}/bias"), h)?;
        }
        sc.mat("attn.qkv.weight", "attention/qkv", 3 * h, h)?;
        sc.bf1("attn.qkv.bias", "attention/qkv_bias", 3 * h)?;
        sc.mat("attn.proj.weight", "attention/proj", h, h)?;
        sc.bf1("attn.proj.bias", "attention/proj_bias", h)?;
        sc.mat("mlp.linear_fc1.weight", "mlp/fc1", ir, h)?;
        sc.bf1("mlp.linear_fc1.bias", "mlp/fc1_bias", ir)?;
        sc.mat("mlp.linear_fc2.weight", "mlp/fc2", h, ir)?;
        sc.bf1("mlp.linear_fc2.bias", "mlp/fc2_bias", h)?;
    }
    Ok(())
}
