//! Sparse MoE layer tensor planning (`router+shared_score`, routed & shared experts)
//! for Qwen3.5 MoE models.

use crate::hf_config::NormalizedQwen35;
use crate::hf_packing::RowSource;
use crate::hf_tensors::Planner;

pub(crate) fn plan_moe(
    p: &mut Planner<'_>,
    cfg: &NormalizedQwen35,
    lp: &str,
    sp: &str,
    h: u64,
) -> Result<(), String> {
    let ne = u64::from(cfg.dim("num_experts"));
    let ir = u64::from(cfg.dim("moe_intermediate_size"));
    let sh = u64::from(cfg.dim("shared_expert_intermediate_size"));

    let router = p.plan_full_member(
        &format!("{sp}mlp.gate.weight"),
        &format!("{lp}moe/router"),
        ne,
        h,
    )?;
    let shared_score = p.plan_full_member(
        &format!("{sp}mlp.shared_expert_gate.weight"),
        &format!("{lp}moe/shared_score"),
        1,
        h,
    )?;
    p.emit_group_or_separate(
        &format!("{lp}moe/router+shared_score"),
        h,
        false,
        vec![router, shared_score],
    )?;
    p.scope(sp, lp)
        .swiglu("mlp.shared_expert.", "moe/shared/", sh, h)?;

    let gu = format!("{sp}mlp.experts.gate_up_proj");
    if p.inv.by_name.contains_key(&gu) {
        let (idx, t) = p.req(&gu, &[ne, 2 * ir, h])?;
        let gu_dt = t.dtype;
        let dn = format!("{sp}mlp.experts.down_proj");
        let (di, dt) = p.req(&dn, &[ne, h, ir])?;
        let dn_dt = dt.dtype;

        for e in 0..ne {
            let g_dst = format!("{lp}moe/experts/{e}/gate");
            let u_dst = format!("{lp}moe/experts/{e}/up");
            let (g_qt, g_ly) = p.plan_2d(&g_dst, &[ir, h], gu_dt)?;
            let (u_qt, u_ly) = p.plan_2d(&u_dst, &[ir, h], gu_dt)?;
            p.emit_group_or_separate(
                &format!("{lp}moe/experts/{e}/gate+up"),
                h,
                true,
                vec![
                    (
                        g_dst,
                        ir,
                        g_qt,
                        g_ly,
                        RowSource::RowRange {
                            shard: idx,
                            src: gu.clone(),
                            row_start: (2 * e) * ir,
                            rows: ir,
                        },
                    ),
                    (
                        u_dst,
                        ir,
                        u_qt,
                        u_ly,
                        RowSource::RowRange {
                            shard: idx,
                            src: gu.clone(),
                            row_start: (2 * e + 1) * ir,
                            rows: ir,
                        },
                    ),
                ],
            )?;

            let d_dst = format!("{lp}moe/experts/{e}/down");
            let (d_qt, d_ly) = p.plan_2d(&d_dst, &[h, ir], dn_dt)?;
            p.emit_group_or_separate(
                &d_dst.clone(),
                ir,
                false,
                vec![(
                    d_dst,
                    h,
                    d_qt,
                    d_ly,
                    RowSource::RowRange {
                        shard: di,
                        src: dn.clone(),
                        row_start: e * h,
                        rows: h,
                    },
                )],
            )?;
        }
    } else {
        for e in 0..ne {
            p.scope(sp, lp).swiglu(
                &format!("mlp.experts.{e}."),
                &format!("moe/experts/{e}/"),
                ir,
                h,
            )?;
        }
    }
    Ok(())
}
