//! Tap-aware target forward implementations for Inkling2 and Qwen4 models.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::{hc_gates_bf16, hc_mix_collapse_bf16, init_streams_bf16};

use crate::drafter_kernels::stream_mean;
use crate::drafter_taps::{TapRun, TargetTapOutput, ink_mix, ink_msg, moe_opt};
use crate::error::{ModelError, ModelResult};
use crate::gdn_layer::GdnRunDims;
use crate::inkling2_config::AttentionKind;
use crate::inkling2_forward::{Inkling2Model, Inkling2State};
use crate::kv_state::PagedKvLayer;
use crate::qwen3_5_config::AttentionConfig;
use crate::qwen4_config::GateActivation;
use crate::qwen4_forward::{Qwen4Model, Qwen4State};
use crate::qwen4_weights::{HyperConnectionWeights, PleWeights, Qwen4MixerWeights};
use crate::weights_loader::DeviceWeight;

type Qkv<'a> = [&'a DeviceWeight; 4];

#[allow(clippy::too_many_arguments)]
fn ink_attn(
    r: &TapRun<'_>,
    kv: &mut PagedKvLayer,
    w: Qkv<'_>,
    ow: &DeviceWeight,
    x: &DeviceBuffer,
    o: &DeviceBuffer,
    n: [usize; 4],
    sk: Option<&DeviceWeight>,
) -> ModelResult<()> {
    let ([nh, nkv, hd, win], [qw, kw]) = (n, [n[0] * n[2], n[1] * n[2]]);
    let ([q, g, ra], [k, vv]) = (r.bsafe(r.t * qw)?, r.bsafe(r.t * kw)?);
    for (wt, d) in [(w[0], &q), (w[1], &k), (w[2], &g), (w[3], &vv)] {
        r.ex.project(wt, x, r.t, d)?;
    }
    r.ex.apply_rope(
        &r.pos,
        None,
        &q,
        &k,
        r.t,
        nh,
        nkv,
        hd,
        hd,
        10_000.0,
        [hd as u32 / 2, 0, 0],
    )?;
    let sp = sk.map(|s| s.direct_ptr()).transpose()?;
    kv.append_and_attend(
        r.ex.cache,
        r.ex.ctx,
        r.ex.stream,
        q.as_device_ptr(),
        k.as_device_ptr(),
        vv.as_device_ptr(),
        ra.as_device_ptr(),
        r.past,
        r.t,
        nh,
        1.0 / (hd as f32).sqrt(),
        win,
        sp,
    )?;
    r.ex.sigmoid_mul(&ra, &g, &ra, r.t * qw)?;
    r.ex.project(ow, &ra, r.t, o)
}

pub fn inkling2_forward_with_taps(
    m: &Inkling2Model,
    ctx: &CudaContext,
    stream: &CudaStream,
    st: &mut Inkling2State,
    toks: &[i32],
    taps: &[u32],
) -> ModelResult<TargetTapOutput> {
    if toks.is_empty() {
        return Err(ModelError::InvalidInput("empty token slice".into()));
    }
    let (c, t) = (&m.config.text, toks.len());
    let (h, voc, cap) = (
        c.hidden_size as usize,
        c.vocab_size as usize,
        (c.visits() / c.residual_block + 3) as usize,
    );
    let r = TapRun::open(
        &m.cache,
        ctx,
        stream,
        [st.past_len, t, h, voc],
        c.rms_norm_eps,
    )?;
    let ([mut cur, prev, norm, ao, mo, xa, xm], bl) = (r.ths()?, r.b(cap * t * h)?);
    r.emb(&m.weights.token_embedding, toks, &mut cur)?;
    r.sc(&cur, &bl, 1, t * h, cap * t * h, 0)?;
    let (mut nb, mut tp) = (
        1usize,
        (!taps.is_empty())
            .then(|| r.b(t * taps.len() * h))
            .transpose()?,
    );
    let (nh, nkv, hd) = (c.heads as usize, c.kv_heads as usize, c.head_dim as usize);
    let opt = moe_opt(
        c.experts,
        c.top_k,
        h,
        c.intermediate,
        true,
        c.route_scale,
        c.gate_softcap,
        c.up_softcap,
    );
    for v in 0..c.visits() {
        r.tap(&cur, &mut tp, taps, v)?;
        let (l, pass) = (c.visit_layer(v) as usize, c.visit_pass(v));
        let lw = &m.weights.layers[l];
        match &lw.attention_mix_query {
            Some(qm) => ink_mix(&r, &bl, nb, cap, &cur, qm, &xa)?,
            None => r.cp1(&cur, &xa)?,
        }
        r.rms(&xa, &lw.attention_norm, &norm, false)?;
        let win = if lw.kind == AttentionKind::Sliding {
            c.sliding_window as usize
        } else {
            0
        };
        let a = &lw.attention;
        ink_attn(
            &r,
            &mut st.kv_layers[v as usize],
            [&a.query, &a.key, &a.gate, &a.value],
            &a.output,
            &norm,
            &ao,
            [nh, nkv, hd, win],
            a.sink.as_ref(),
        )?;
        r.ex.residual_add(&cur, &ao, &cur, t * h)?;
        ink_mix(&r, &bl, nb, cap, &cur, &lw.mlp_mix_query, &xm)?;
        let min_b = r.th()?;
        let has_mg = pass >= 1 && lw.mlp_gate_msg.is_some();
        if let Some(mg) = &lw.mlp_gate_msg
            && pass >= 1
        {
            ink_msg(&r, mg, &xm, &prev, &min_b, c.loop_cfg.message_rank as usize)?;
        }
        r.rms(
            if has_mg { &min_b } else { &xm },
            &lw.mlp_norm,
            &norm,
            false,
        )?;
        r.smoe(
            &norm,
            &lw.router,
            lw.router_bias.as_ref(),
            &lw.experts,
            None,
            opt,
            &mo,
        )?;
        r.ex.residual_add(&cur, &mo, &cur, t * h)?;
        if ((v + 1) % c.residual_block == 0) && (v + 1 < c.visits()) {
            r.sc(&cur, &bl, 1, t * h, cap * t * h, nb * t * h)?;
            nb += 1;
        }
        if c.in_core(l as u32)
            && (l as u32 + 1 == c.loop_cfg.core_end || c.loop_cfg.core_layers() == 1)
        {
            r.cp1(&cur, &prev)?;
        }
    }
    r.rms(&cur, &m.weights.final_norm, &norm, false)?;
    r.tap(&norm, &mut tp, taps, c.visits())?;
    r.fin(
        &norm,
        &m.weights.output_head,
        &mut st.past_len,
        c.final_logit_softcap,
        tp,
    )
}

fn q4_ple(
    m: &Qwen4Model,
    r: &TapRun<'_>,
    ple: &PleWeights,
    st: &Qwen4State,
    toks: &[i32],
    sts: &DeviceBuffer,
    s: usize,
) -> ModelResult<()> {
    let Some(tb) = &ple.ngram_table else {
        return Ok(());
    };
    let mut hist = vec![m.config.eos_token_id; m.config.ple.ngram.ngram_size as usize - 1];
    hist.extend_from_slice(&st.token_history);
    hist.extend_from_slice(toks);
    let rows = m.ngram_hash.row_ids(&hist, r.t)?;
    let (nh, hw, ed, (tr, _)) = (
        m.ngram_hash.heads(),
        m.config.ple.head_width() as usize,
        m.config.ple.embed_dim as usize,
        tb.dims_2d()?,
    );
    let (eb, ht, vp, tp) = (r.b(r.t * ed)?, r.b(r.t * hw)?, r.th()?, tb.direct_ptr()?);
    for hd in 0..nh {
        let id = r.ex.upload_i32(
            &(0..r.t)
                .map(|tk| rows[tk * nh + hd] as i32)
                .collect::<Vec<_>>(),
        )?;
        embed_gather_bf16(
            r.ex.cache,
            r.ex.ctx,
            r.ex.stream,
            tp,
            id.as_device_ptr(),
            ht.as_device_ptr(),
            r.t,
            hw,
            tr,
        )?;
        r.sc(&ht, &eb, r.t, hw, ed, hd * hw)?;
    }
    r.ex.project(&ple.value_projection, &eb, r.t, &vp)?;
    let ones: Vec<u8> = (0..r.t * s).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let mut inj = DeviceBuffer::alloc(r.ex.ctx, ones.len())?;
    inj.copy_from_host(&ones)?;
    r.bcast(&vp, &inj, sts, s)
}

fn q4_hc(
    m: &Qwen4Model,
    r: &TapRun<'_>,
    hc: &HyperConnectionWeights,
    sts: &DeviceBuffer,
    xo: &DeviceBuffer,
    io: Option<&DeviceBuffer>,
) -> ModelResult<()> {
    let (h, s, rk, t) = (
        r.h,
        m.config.hc.streams as usize,
        m.config.hc.rank as usize,
        r.t,
    );
    let (sh, zr) = (s * h, rk + if io.is_some() { s } else { 0 });
    let (rn, sb, nb, z, db, mix, up) = (
        r.b(t * sh)?,
        r.th()?,
        hc.norm.direct_ptr()?,
        r.b(t * zr)?,
        r.b(t * rk)?,
        r.b(t * rk)?,
        r.b(t * sh)?,
    );
    for si in 0..s {
        r.ex.slice_2d(sts, &sb, t, sh, h, si * h)?;
        r.ex.rmsnorm(
            &sb,
            nb + ((si * h * 2) as u64),
            &sb,
            t,
            h,
            r.eps,
            RmsEpilogue::Offset,
        )?;
        r.sc(&sb, &rn, t, h, sh, si * h)?;
    }
    r.ex.project(&hc.down, &rn, t, &db)?;
    r.sc(&db, &z, t, rk, zr, 0)?;
    if let Some(iw) = &hc.inject
        && io.is_some()
    {
        let ir = r.b(t * s)?;
        r.ex.project(iw, &rn, t, &ir)?;
        r.sc(&ir, &z, t, s, zr, rk)?;
    }
    hc_gates_bf16(
        r.ex.cache,
        r.ex.ctx,
        r.ex.stream,
        z.as_device_ptr(),
        mix.as_device_ptr(),
        io.map(|b| b.as_device_ptr()),
        t,
        rk,
        s,
    )?;
    r.ex.project(&hc.up, &mix, t, &up)?;
    Ok(hc_mix_collapse_bf16(
        r.ex.cache,
        r.ex.ctx,
        r.ex.stream,
        up.as_device_ptr(),
        rn.as_device_ptr(),
        xo.as_device_ptr(),
        t,
        s,
        h,
    )?)
}

pub fn qwen4_forward_with_taps(
    m: &Qwen4Model,
    ctx: &CudaContext,
    stream: &CudaStream,
    st: &mut Qwen4State,
    toks: &[i32],
    taps: &[u32],
) -> ModelResult<TargetTapOutput> {
    if toks.is_empty() {
        return Err(ModelError::InvalidInput("empty token slice".into()));
    }
    let t = toks.len();
    let (h, s, v, nt) = (
        m.config.hidden_size as usize,
        m.config.hc.streams as usize,
        m.config.vocab_size as usize,
        taps.len(),
    );
    let mut r = TapRun::open(
        &m.cache,
        ctx,
        stream,
        [st.past_len, t, h, v],
        m.config.rms_norm_eps,
    )?;
    let ([xi, yo, mut h0, mb], sts, inj) = (r.ths()?, r.b(t * s * h)?, r.ex.alloc_f32(t * s)?);
    r.emb(&m.weights.token_embedding, toks, &mut h0)?;
    init_streams_bf16(
        r.ex.cache,
        ctx,
        stream,
        h0.as_device_ptr(),
        sts.as_device_ptr(),
        t,
        s,
        h,
    )?;
    let mut tp = (nt > 0).then(|| r.b(t * nt * h)).transpose()?;
    let ac = AttentionConfig {
        num_attention_heads: m.config.attention.heads,
        num_key_value_heads: m.config.attention.kv_heads,
        head_dim: m.config.attention.head_dim,
    };
    let rop = (
        ac,
        m.config.rope.rotary_dim as usize,
        m.config.rope.theta,
        m.config.rope.mrope_section,
    );
    let opt = moe_opt(
        m.config.moe.experts,
        m.config.moe.top_k,
        h,
        m.config.moe.intermediate,
        false,
        1.0,
        0.0,
        0.0,
    );
    for (li, l) in m.weights.layers.iter().enumerate() {
        if let Some(ple) = &l.ple {
            q4_ple(m, &r, ple, st, toks, &sts, s)?;
        }
        q4_hc(m, &r, &l.attn_hc, &sts, &xi, Some(&inj))?;
        let cp = m.config.compact_layer_indices[li] as usize;
        match &l.mixer {
            Qwen4MixerWeights::Attention(a) => r.ga(
                [
                    &a.query,
                    &a.key,
                    &a.gate,
                    &a.value,
                    &a.query_norm,
                    &a.key_norm,
                    &a.output,
                ],
                &mut st.kv_layers[cp],
                &xi,
                rop,
                &yo,
            )?,
            Qwen4MixerWeights::Gdn(gw) => {
                let g = m.config.gdn;
                let dm = GdnRunDims {
                    key_heads: g.key_heads as usize,
                    key_dim: g.key_head_dim as usize,
                    value_heads: g.value_heads as usize,
                    value_dim: g.value_head_dim as usize,
                    rms_norm_eps: m.config.rms_norm_eps,
                    a_direct: g.a_direct,
                    sigmoid_gate: g.output_gate == GateActivation::Sigmoid,
                };
                r.gdn(&mut st.gdn_layers[cp], gw, &xi, dm, &yo)?;
            }
        }
        r.bcast(&yo, &inj, &sts, s)?;
        q4_hc(m, &r, &l.mlp_hc, &sts, &xi, Some(&inj))?;
        let mut sh = l.moe.shared.clone();
        sh.score_gate = Some(l.moe.shared_score.clone());
        r.smoe(
            &xi,
            &l.moe.router,
            None,
            &l.moe.experts,
            Some(&sh),
            opt,
            &yo,
        )?;
        r.bcast(&yo, &inj, &sts, s)?;
        if nt > 0 && taps.contains(&(li as u32)) {
            stream_mean(r.ex, &sts, &mb, t, s, h)?;
            r.tap(&mb, &mut tp, taps, li as u32)?;
        }
    }
    q4_hc(m, &r, &m.weights.final_mixer, &sts, &xi, None)?;
    r.tap(&xi, &mut tp, taps, m.config.num_hidden_layers)?;
    st.token_history.extend_from_slice(toks);
    r.fin(&xi, &m.weights.output_head, &mut st.past_len, 0.0, tp)
}
