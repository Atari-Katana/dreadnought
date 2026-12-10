//! Attention and Gated DeltaNet (GDN) mixer tensor planning and fused-projection grouping
//! for Hugging Face Qwen3.5 conversions.

use infernix_core::weight::{QType, QuantLayout};

use crate::hf_config::NormalizedQwen35;
use crate::hf_packing::RowSource;
use crate::hf_tensors::{GroupMemberPlan, Planner, TensorOp};

pub(crate) fn plan_attn(
    p: &mut Planner<'_>,
    cfg: &NormalizedQwen35,
    lp: &str,
    sp: &str,
    h: u64,
) -> Result<(), String> {
    let (nh, nkv, hd) = (
        u64::from(cfg.dim("num_attention_heads")),
        u64::from(cfg.dim("num_key_value_heads")),
        u64::from(cfg.dim("head_dim")),
    );
    let (q, k) = (nh * hd, nkv * hd);
    let q_src = format!("{sp}self_attn.q_proj.weight");
    let (idx, t) = p.req(&q_src, &[2 * q, h])?;
    let q_dt = t.dtype;
    let (q_dst, g_dst) = (
        format!("{lp}attention/query"),
        format!("{lp}attention/gate"),
    );
    let (q_qt, q_ly) = p.plan_2d(&q_dst, &[q, h], q_dt)?;
    let (g_qt, g_ly) = p.plan_2d(&g_dst, &[q, h], q_dt)?;
    let key = p.plan_full_member(
        &format!("{sp}self_attn.k_proj.weight"),
        &format!("{lp}attention/key"),
        k,
        h,
    )?;
    let value = p.plan_full_member(
        &format!("{sp}self_attn.v_proj.weight"),
        &format!("{lp}attention/value"),
        k,
        h,
    )?;
    let query = (
        q_dst,
        q,
        q_qt,
        q_ly,
        RowSource::InterleavedQ {
            shard: idx,
            src: q_src.clone(),
            heads: nh as usize,
            head_dim: hd as usize,
            take_gate: false,
        },
    );
    let gate = (
        g_dst,
        q,
        g_qt,
        g_ly,
        RowSource::InterleavedQ {
            shard: idx,
            src: q_src,
            heads: nh as usize,
            head_dim: hd as usize,
            take_gate: true,
        },
    );
    p.emit_4_2_1(
        &format!("{lp}attention/query+key+gate+value"),
        &format!("{lp}attention/query+key"),
        &format!("{lp}attention/gate+value"),
        h,
        false,
        [query, key, gate, value],
    )?;
    let mut sc = p.scope(sp, lp);
    sc.bf1("self_attn.q_norm.weight", "attention/query_norm", hd)?;
    sc.bf1("self_attn.k_norm.weight", "attention/key_norm", hd)?;
    sc.mat("self_attn.o_proj.weight", "attention/output", h, q)
}

pub(crate) fn plan_gdn(
    p: &mut Planner<'_>,
    cfg: &NormalizedQwen35,
    lp: &str,
    sp: &str,
    h: u64,
) -> Result<(), String> {
    let (kh, kd) = (
        u64::from(cfg.dim("linear_num_key_heads")),
        u64::from(cfg.dim("linear_key_head_dim")),
    );
    let (vh, vd, ck) = (
        u64::from(cfg.dim("linear_num_value_heads")),
        u64::from(cfg.dim("linear_value_head_dim")),
        u64::from(cfg.dim("linear_conv_kernel_dim")),
    );
    let (kw, vw) = (kh * kd, vh * vd);
    let cc = 2 * kw + vw;
    let csrc = format!("{sp}linear_attn.conv1d.weight");
    let (ci, _) = p.req(&csrc, &[cc, 1, ck])?;
    let cdst = format!("{lp}gdn/convolution");
    p.push(&cdst, vec![ck, cc], QType::Bf16, QuantLayout::Contiguous);
    p.ops[ci].push(TensorOp::Conv1d(csrc, cdst, ck as usize, cc as usize));
    let qsrc = format!("{sp}linear_attn.in_proj_qkv.weight");
    let (qi, q_dt) = {
        let (i, t) = p.req(&qsrc, &[cc, h])?;
        (i, t.dtype)
    };
    let make_qkv = |r: &str, row_start: u64, rows: u64| -> Result<GroupMemberPlan, String> {
        let dst = format!("{lp}gdn/{r}");
        let (q, l) = p.plan_2d(&dst, &[rows, h], q_dt)?;
        Ok((
            dst,
            rows,
            q,
            l,
            RowSource::RowRange {
                shard: qi,
                src: qsrc.clone(),
                row_start,
                rows,
            },
        ))
    };
    let query = make_qkv("query", 0, kw)?;
    let key = make_qkv("key", kw, kw)?;
    let value = make_qkv("value", 2 * kw, vw)?;
    let z = p.plan_full_member(
        &format!("{sp}linear_attn.in_proj_z.weight"),
        &format!("{lp}gdn/z"),
        vw,
        h,
    )?;
    p.emit_4_2_1(
        &format!("{lp}gdn/query+key+value+z"),
        &format!("{lp}gdn/query+key"),
        &format!("{lp}gdn/value+z"),
        h,
        false,
        [query, key, value, z],
    )?;
    let a_proj = p.plan_full_member(
        &format!("{sp}linear_attn.in_proj_a.weight"),
        &format!("{lp}gdn/a_projection"),
        vh,
        h,
    )?;
    let b_proj = p.plan_full_member(
        &format!("{sp}linear_attn.in_proj_b.weight"),
        &format!("{lp}gdn/b_projection"),
        vh,
        h,
    )?;
    p.emit_group_or_separate(
        &format!("{lp}gdn/a_projection+b_projection"),
        h,
        false,
        vec![a_proj, b_proj],
    )?;
    let mut sc = p.scope(sp, lp);
    sc.f32_1("linear_attn.A_log", "gdn/a_log", vh)?;
    sc.f32_1("linear_attn.dt_bias", "gdn/dt_bias", vh)?;
    sc.bf1("linear_attn.norm.weight", "gdn/norm", vd)?;
    sc.mat("linear_attn.out_proj.weight", "gdn/output", h, vw)
}
