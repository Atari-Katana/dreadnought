//! Sparse MoE layer tensor planning (`router`, `shared_score`, routed & shared experts)
//! for Qwen3.5 MoE models.

use crate::hf_config::NormalizedQwen35;
use crate::hf_tensors::{Planner, TensorOp};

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
    {
        let mut sc = p.scope(sp, lp);
        sc.mat("mlp.gate.weight", "moe/router", ne, h)?;
        sc.mat("mlp.shared_expert_gate.weight", "moe/shared_score", 1, h)?;
        sc.swiglu("mlp.shared_expert.", "moe/shared/", sh, h)?;
    }
    let gu = format!("{sp}mlp.experts.gate_up_proj");
    if p.inv.by_name.contains_key(&gu) {
        let (idx, t) = p.req(&gu, &[ne, 2 * ir, h])?;
        let (qt, ly) = p.plan_2d(&format!("{lp}moe/experts/0/gate"), &[ir, h], t.dtype)?;
        for e in 0..ne {
            p.push(&format!("{lp}moe/experts/{e}/gate"), vec![ir, h], qt, ly);
            p.push(&format!("{lp}moe/experts/{e}/up"), vec![ir, h], qt, ly);
        }
        let (nu, iu, hu) = (ne as usize, ir as usize, h as usize);
        p.ops[idx].push(TensorOp::FusedExp(gu, lp.into(), nu, iu, hu, false, qt));

        let dn = format!("{sp}mlp.experts.down_proj");
        let (di, dt) = p.req(&dn, &[ne, h, ir])?;
        let (dq, dl) = p.plan_2d(&format!("{lp}moe/experts/0/down"), &[h, ir], dt.dtype)?;
        for e in 0..ne {
            p.push(&format!("{lp}moe/experts/{e}/down"), vec![h, ir], dq, dl);
        }
        p.ops[di].push(TensorOp::FusedExp(dn, lp.into(), nu, hu, iu, true, dq));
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
