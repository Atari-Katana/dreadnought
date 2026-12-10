//! Block-parallel neural drafter execution for DFlash2, DSpark, and DSpine.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_core::kv_format::PAGED_KV_PAGE_SIZE;
use infernix_ops::attention_kv::kv_cache_append_bf16;
use infernix_ops::elementwise::embed_gather_bf16;
use infernix_ops::norm_rope::{RmsEpilogue, rope_1d_bf16};

use crate::drafter_config::{DraftBackboneConfig, DrafterKind};
use crate::drafter_forward::DraftOutput;
use crate::drafter_kernels::krun;
use crate::drafter_tail::run_tail;
use crate::drafter_weights::{BlockDrafterWeights, DrafterModel, DrafterState, DrafterTailWeights};
use crate::error::{ModelError, ModelResult};
use crate::gpu_exec::GpuExec;
use crate::kv_state::PagedKvLayer;
use crate::moe_dispatch::run_swiglu_mlp;
use crate::weights_loader::DeviceWeight;

#[derive(Debug, Clone)]
pub struct DrafterHostSnapshot {
    pub ctx_len: usize,
    pub kv_layers: Vec<(Vec<u8>, Vec<u8>)>,
    pub last_target_hidden: Option<Vec<u8>>,
    pub f_ring: Option<Vec<u8>>,
}

pub fn copy_buf_host(b: &DeviceBuffer) -> ModelResult<Vec<u8>> {
    let mut v = vec![0u8; b.bytes()];
    if !v.is_empty() {
        b.copy_to_host(&mut v)?;
    }
    Ok(v)
}

pub fn capture_kv_layers(
    kvs: &[PagedKvLayer],
    past_len: usize,
) -> ModelResult<Vec<(Vec<u8>, Vec<u8>)>> {
    let pgs = PAGED_KV_PAGE_SIZE as usize;
    let mut out = Vec::with_capacity(kvs.len());
    for l in kvs {
        let pgs_n = if past_len == 0 {
            0
        } else {
            past_len.div_ceil(pgs).min(l.max_pages)
        };
        let n = pgs_n * l.n_kv_heads * pgs * l.head_dim * 2;
        let (mut kb, mut vb) = (vec![0u8; n], vec![0u8; n]);
        if n > 0 {
            l.k_cache.copy_to_host(&mut kb)?;
            l.v_cache.copy_to_host(&mut vb)?;
        }
        out.push((kb, vb));
    }
    Ok(out)
}

pub fn restore_kv_layers(kvs: &mut [PagedKvLayer], src: &[(Vec<u8>, Vec<u8>)]) -> ModelResult<()> {
    if kvs.len() != src.len() {
        return Err(ModelError::InvalidInput("KV layer count mismatch".into()));
    }
    for (dst, (kb, vb)) in kvs.iter_mut().zip(src.iter()) {
        if !kb.is_empty() {
            dst.k_cache.copy_from_host(kb)?;
            dst.v_cache.copy_from_host(vb)?;
        }
    }
    Ok(())
}

impl DrafterState {
    pub fn capture_host(&self) -> ModelResult<DrafterHostSnapshot> {
        let kv_layers = capture_kv_layers(&self.kv_layers, self.ctx_len)?;
        let last_target_hidden = self
            .last_target_hidden
            .as_ref()
            .map(copy_buf_host)
            .transpose()?;
        let f_ring = self
            .f_ring
            .as_ref()
            .map(|fr| {
                let mut v = vec![0u8; self.ctx_len * self.hidden_size * 2];
                if !v.is_empty() {
                    fr.copy_to_host(&mut v)?;
                }
                Ok::<_, ModelError>(v)
            })
            .transpose()?;
        Ok(DrafterHostSnapshot {
            ctx_len: self.ctx_len,
            kv_layers,
            last_target_hidden,
            f_ring,
        })
    }

    pub fn restore_host(
        &mut self,
        ctx: &CudaContext,
        src: &DrafterHostSnapshot,
    ) -> ModelResult<()> {
        restore_kv_layers(&mut self.kv_layers, &src.kv_layers)?;
        self.ctx_len = src.ctx_len;
        self.last_target_hidden = src
            .last_target_hidden
            .as_ref()
            .map(|bytes| {
                let mut b = DeviceBuffer::alloc(ctx, bytes.len())?;
                b.copy_from_host(bytes)?;
                Ok::<_, ModelError>(b)
            })
            .transpose()?;
        if let (Some(fr), Some(bytes)) = (&mut self.f_ring, &src.f_ring)
            && !bytes.is_empty()
        {
            fr.copy_from_host(bytes)?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ingest_tap_prefix(
    dm: &DrafterModel,
    ctx: &CudaContext,
    stream: &CudaStream,
    ds: &mut DrafterState,
    tokens: &[i32],
    taps: Option<&DeviceBuffer>,
    last_h: &DeviceBuffer,
    commit: usize,
    temb: &DeviceWeight,
) -> ModelResult<()> {
    if commit == 0 {
        return Ok(());
    }
    let (total, h) = (tokens.len(), dm.target_meta.hidden_size as usize);
    if commit >= total {
        return dm.ingest_context(ctx, stream, ds, tokens, taps, last_h, temb);
    }
    let ex = GpuExec {
        cache: &dm.cache,
        ctx,
        stream,
    };
    let (lh, nt) = (ex.alloc_bf16(commit * h)?, dm.target_layer_ids().len());
    ex.slice_2d(last_h, &lh, 1, total * h, commit * h, 0)?;
    let sub_t = taps
        .map(|tb| {
            let d = ex.alloc_bf16(commit * nt * h)?;
            ex.slice_2d(tb, &d, 1, total * nt * h, commit * nt * h, 0)?;
            Ok::<_, ModelError>(d)
        })
        .transpose()?;
    dm.ingest_context(
        ctx,
        stream,
        ds,
        &tokens[..commit],
        sub_t.as_ref(),
        &lh,
        temb,
    )
}

fn rms(
    ex: GpuExec<'_>,
    x: &DeviceBuffer,
    w: &DeviceWeight,
    o: &DeviceBuffer,
    r: usize,
    d: usize,
    eps: f32,
) -> ModelResult<()> {
    ex.rmsnorm(x, w.direct_ptr()?, o, r, d, eps, RmsEpilogue::Plain)
}
fn rp1(
    ex: GpuExec<'_>,
    pos: &DeviceBuffer,
    q: &DeviceBuffer,
    k: Option<u64>,
    r: usize,
    n: [usize; 3],
    th: f32,
) -> ModelResult<()> {
    Ok(rope_1d_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        pos.as_device_ptr(),
        q.as_device_ptr(),
        k,
        r,
        n[0],
        n[1],
        n[2],
        n[2],
        th,
    )?)
}
fn emb(
    ex: GpuExec<'_>,
    w: &DeviceWeight,
    ids: &[i32],
    o: &DeviceBuffer,
    hv: [usize; 2],
) -> ModelResult<()> {
    let (td, wp) = (ex.upload_i32(ids)?, w.direct_ptr()?);
    Ok(embed_gather_bf16(
        ex.cache,
        ex.ctx,
        ex.stream,
        wp,
        td.as_device_ptr(),
        o.as_device_ptr(),
        ids.len(),
        hv[0],
        hv[1],
    )?)
}
fn bfs<const N: usize>(ex: GpuExec<'_>, n: usize) -> ModelResult<[DeviceBuffer; N]> {
    let mut v = Vec::with_capacity(N);
    for _ in 0..N {
        v.push(ex.alloc_bf16(n)?);
    }
    Ok(v.try_into().ok().unwrap())
}
fn swg(
    ex: GpuExec<'_>,
    x: &DeviceBuffer,
    m: &crate::moe_dispatch::ExpertWeights,
    r: usize,
    ir: usize,
    o: &DeviceBuffer,
) -> ModelResult<()> {
    run_swiglu_mlp(
        ex.cache,
        ex.ctx,
        ex.stream,
        x.as_device_ptr(),
        m,
        r,
        ir,
        0.0,
        0.0,
        o.as_device_ptr(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ingest_block_context(
    m: &DrafterModel,
    ex: GpuExec<'_>,
    c: &DraftBackboneConfig,
    bw: &BlockDrafterWeights,
    st: &mut DrafterState,
    taps: &DeviceBuffer,
    t: usize,
) -> ModelResult<()> {
    let h = m.target_meta.hidden_size as usize;
    let cap = st.max_seq_len.min(st.kv_layers[0].max_pages * 64);
    if st.ctx_len + t > cap {
        return Err(ModelError::InvalidInput(
            "drafter context capacity exceeded".into(),
        ));
    }
    let (nkv, hd, nt) = (
        c.attention.num_key_value_heads as usize,
        c.attention.head_dim as usize,
        c.target_layer_ids.len(),
    );
    let kw = nkv * hd;
    let pos = ex.upload_i32(&(st.ctx_len as i32..(st.ctx_len + t) as i32).collect::<Vec<_>>())?;
    let (ctx_b, ck, cv) = (
        ex.alloc_bf16(t * h)?,
        ex.alloc_bf16(t * kw)?,
        ex.alloc_bf16(t * kw)?,
    );
    if let (Some(fp), Some(cn)) = (&bw.feature_projection, &bw.context_norm) {
        ex.project(fp, taps, t, &ctx_b)?;
        rms(ex, &ctx_b, cn, &ctx_b, t, h, c.rms_norm_eps)?;
    }
    for (li, l) in bw.layers.iter().enumerate() {
        if let DrafterTailWeights::DSpark {
            feature_weights, ..
        } = &bw.tail
        {
            let pn = l.context_norm.as_ref().unwrap().direct_ptr()?;
            let pw = feature_weights.direct_ptr()? + ((li * nt * 2) as u64);
            krun!(ex, "dspark_ctx_mix_bf16", t as u32, 256; pf = taps.as_device_ptr(), pw = pw, pn = pn, po = ctx_b.as_device_ptr(), ti = t as i32, tp = nt as i32, hi = h as i32, eps = c.rms_norm_eps);
        }
        ex.project(&l.attention.context_key, &ctx_b, t, &ck)?;
        ex.project(&l.attention.context_value, &ctx_b, t, &cv)?;
        let kn = l.context_key_norm.as_ref().unwrap_or(&l.attention.key_norm);
        rms(ex, &ck, kn, &ck, t * nkv, hd, c.rms_norm_eps)?;
        rp1(ex, &pos, &ck, None, t, [nkv, 0, hd], c.rope_theta)?;
        let kv = &mut st.kv_layers[li];
        let (ckp, cvp, kcp, vcp, ptp) = (
            ck.as_device_ptr(),
            cv.as_device_ptr(),
            kv.k_cache.as_device_ptr(),
            kv.v_cache.as_device_ptr(),
            kv.page_table_i32.as_device_ptr(),
        );
        kv_cache_append_bf16(
            ex.cache, ex.ctx, ex.stream, ckp, cvp, kcp, vcp, ptp, st.ctx_len, t, nkv, hd,
        )?;
    }
    if let (
        DrafterTailWeights::DSpark {
            feature_weights,
            markov_ctx_norm,
            ..
        },
        Some(fr),
    ) = (&bw.tail, &mut st.f_ring)
    {
        let pw = feature_weights.direct_ptr()? + ((bw.layers.len() * nt * 2) as u64);
        krun!(ex, "dspark_ctx_mix_bf16", t as u32, 256; pf = taps.as_device_ptr(), pw = pw, pn = markov_ctx_norm.direct_ptr()?, po = ctx_b.as_device_ptr(), ti = t as i32, tp = nt as i32, hi = h as i32, eps = c.rms_norm_eps);
        ex.scatter_2d(&ctx_b, fr, 1, t * h, st.max_seq_len * h, st.ctx_len * h)?;
    }
    st.ctx_len += t;
    ex.stream.synchronize()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn propose_block(
    m: &DrafterModel,
    ex: GpuExec<'_>,
    st: &DrafterState,
    c: &DraftBackboneConfig,
    bw: &BlockDrafterWeights,
    anchor: i32,
    k: usize,
    temb: &DeviceWeight,
    thead: &DeviceWeight,
    ret_logits: bool,
) -> ModelResult<DraftOutput> {
    let (h, v, w, ir) = (
        m.target_meta.hidden_size as usize,
        m.target_meta.vocab_size as usize,
        1 + k,
        c.intermediate_size as usize,
    );
    let cap = st.max_seq_len.min(st.kv_layers[0].max_pages * 64);
    if st.ctx_len + w > cap {
        return Err(ModelError::InvalidInput(
            "drafter sequence capacity exceeded".into(),
        ));
    }
    let (nh, nkv, hd) = (
        c.attention.num_attention_heads as usize,
        c.attention.num_key_value_heads as usize,
        c.attention.head_dim as usize,
    );
    let (qw, kw, br, cs) = (
        nh * hd,
        nkv * hd,
        c.bridge_rank.max(1) as usize,
        c.code_size.max(1) as usize,
    );
    let [res, norm, att_in, out_b, bn] = bfs(ex, w * h)?;
    let ([q, ao], [kb, vb]) = (bfs(ex, w * qw)?, bfs(ex, w * kw)?);
    if let DrafterTailWeights::DSpark { mask_embedding, .. } = &bw.tail {
        let r0 = ex.alloc_bf16(h)?;
        emb(ex, temb, &[anchor], &r0, [h, v])?;
        ex.scatter_2d(&r0, &res, 1, h, w * h, 0)?;
        krun!(ex, "dspark_fill_mask_bf16", (w * h).div_ceil(256) as u32, 256; pm = mask_embedding.direct_ptr()?, pr = res.as_device_ptr(), wi = w as i32, hi = h as i32);
    } else {
        let mut ids = vec![c.mask_token_id as i32; w];
        ids[0] = anchor;
        emb(ex, temb, &ids, &res, [h, v])?;
    }
    let pos = ex.upload_i32(&(st.ctx_len as i32..(st.ctx_len + w) as i32).collect::<Vec<_>>())?;
    if m.kind == DrafterKind::DSpine {
        rms(
            ex,
            &res,
            &bw.layers[0].input_norm,
            &norm,
            w,
            h,
            c.rms_norm_eps,
        )?;
    }
    let ([rms_d, den_d], [p_b, codes]) = ([ex.alloc_f32(w)?, ex.alloc_f32(w)?], bfs(ex, w * cs)?);
    let (packed, msg) = (ex.alloc_bf16(w * 3 * br)?, ex.alloc_bf16(w * br)?);
    let (kc, groups) = (
        c.conv_kernel_size as usize,
        h / c.conv_group_size.max(1) as usize,
    );
    let (d_b, eps) = (ex.alloc_bf16(w * 2 * kc.max(1) * groups)?, c.rms_norm_eps);
    for (li, l) in bw.layers.iter().enumerate() {
        let a = &l.attention;
        if let Some(cv) = &l.attention_conv {
            rms(ex, &res, &l.input_norm, &norm, w, h, eps)?;
            ex.project(&cv.kernel_projection, &norm, w, &d_b)?;
            krun!(ex, "dflash_conv_op_bf16", (w * h).div_ceil(256) as u32, 256; px = norm.as_device_ptr(), pb = cv.base_kernel.direct_ptr()?, pd = d_b.as_device_ptr(), py = att_in.as_device_ptr(), wi = w as i32, hi = h as i32, kci = kc as i32, gi = groups as i32, md = 0i32);
        } else if m.kind != DrafterKind::DSpine {
            rms(ex, &res, &l.input_norm, &att_in, w, h, eps)?;
        }
        let a_src = if m.kind == DrafterKind::DSpine {
            &norm
        } else {
            &att_in
        };
        ex.project(&a.query, a_src, w, &q)?;
        ex.project(&a.key, a_src, w, &kb)?;
        ex.project(&a.value, a_src, w, &vb)?;
        rms(ex, &q, &a.query_norm, &q, w * nh, hd, eps)?;
        rms(ex, &kb, &a.key_norm, &kb, w * nkv, hd, eps)?;
        rp1(
            ex,
            &pos,
            &q,
            Some(kb.as_device_ptr()),
            w,
            [nh, nkv, hd],
            c.rope_theta,
        )?;
        let win = if c.layer_sliding[li] {
            c.sliding_window
        } else {
            0
        };
        let kv = &st.kv_layers[li];
        krun!(ex, "paged_block_attend_bf16", (w * nh * 32).div_ceil(256) as u32, 256; pq = q.as_device_ptr(), pkc = kv.k_cache.as_device_ptr(), pvc = kv.v_cache.as_device_ptr(), ppt = kv.page_table_i32.as_device_ptr(), pkb = kb.as_device_ptr(), pvb = vb.as_device_ptr(), po = ao.as_device_ptr(), cl = st.ctx_len as u32, wu = w as u32, nhu = nh as u32, nkvu = nkv as u32, hdu = hd as u32, sc = 1.0f32 / (hd as f32).sqrt(), wiu = win, csl = i32::from(c.causal));
        ex.project(&a.output, &ao, w, &out_b)?;
        if let (Some(acv), Some(mcv)) = (&l.attention_conv, &l.mlp_conv) {
            krun!(ex, "dflash_conv_op_bf16", (w * h).div_ceil(256) as u32, 256; px = out_b.as_device_ptr(), pb = acv.base_kernel.direct_ptr()?, pd = d_b.as_device_ptr(), py = res.as_device_ptr(), wi = w as i32, hi = h as i32, kci = kc as i32, gi = groups as i32, md = 1i32);
            rms(ex, &res, &l.post_attention_norm, &norm, w, h, eps)?;
            ex.project(&mcv.kernel_projection, &norm, w, &d_b)?;
            krun!(ex, "dflash_conv_op_bf16", (w * h).div_ceil(256) as u32, 256; px = norm.as_device_ptr(), pb = mcv.base_kernel.direct_ptr()?, pd = d_b.as_device_ptr(), py = att_in.as_device_ptr(), wi = w as i32, hi = h as i32, kci = kc as i32, gi = groups as i32, md = 0i32);
            swg(ex, &att_in, &l.mlp, w, ir, &out_b)?;
            krun!(ex, "dflash_conv_op_bf16", (w * h).div_ceil(256) as u32, 256; px = out_b.as_device_ptr(), pb = mcv.base_kernel.direct_ptr()?, pd = d_b.as_device_ptr(), py = res.as_device_ptr(), wi = w as i32, hi = h as i32, kci = kc as i32, gi = groups as i32, md = 1i32);
        } else {
            ex.residual_add(&res, &out_b, &res, w * h)?;
            rms(ex, &res, &l.post_attention_norm, &norm, w, h, eps)?;
            swg(ex, &norm, &l.mlp, w, ir, &out_b)?;
            ex.residual_add(&res, &out_b, &res, w * h)?;
        }
        if let DrafterTailWeights::DSpine {
            bridge_proj,
            gate_bias,
            sender_table,
            ..
        } = &bw.tail
        {
            krun!(ex, "dspine_rms_norm_bn_bf16", w as u32, 256; pr = res.as_device_ptr(), pro = rms_d.as_device_ptr(), pbn = bn.as_device_ptr(), wi = w as i32, hi = h as i32, eps = c.bridge_eps, dm = 0i32);
            ex.project(l.bridge_read.as_ref().unwrap(), &bn, w, &p_b)?;
            krun!(ex, "dspine_l2_scale_bf16", w as u32, 256; pp = p_b.as_device_ptr(), pc = codes.as_device_ptr(), wi = w as i32, ci = cs as i32, eps = c.bridge_eps);
            ex.project(bridge_proj, &codes, w, &packed)?;
            krun!(ex, "dspine_gate_msg_bf16", w as u32, 256; pp = packed.as_device_ptr(), pgb = gate_bias.direct_ptr()?, pst = sender_table.direct_ptr()?, pmg = msg.as_device_ptr(), anc = anchor, wi = w as i32, ri = br as i32, vi = v as i32);
            ex.project(l.bridge_write.as_ref().unwrap(), &msg, w, &out_b)?;
            krun!(ex, "dspine_add_scaled_bf16", (w * h).div_ceil(256) as u32, 256; pr = res.as_device_ptr(), prm = rms_d.as_device_ptr(), pd = out_b.as_device_ptr(), wi = w as i32, hi = h as i32);
            let nxt = if li + 1 == bw.layers.len() {
                &bw.final_norm
            } else {
                &bw.layers[li + 1].input_norm
            };
            rms(ex, &res, nxt, &norm, w, h, eps)?;
            if li + 1 == bw.layers.len() {
                krun!(ex, "dspine_rms_norm_bn_bf16", w as u32, 256; pr = res.as_device_ptr(), pro = den_d.as_device_ptr(), pbn = 0u64, wi = w as i32, hi = h as i32, eps = eps, dm = 1i32);
            }
        }
    }
    let hidden = ex.alloc_bf16(k * h)?;
    if m.kind == DrafterKind::DSpine {
        ex.slice_2d(&norm, &hidden, 1, w * h, k * h, h)?;
    } else {
        ex.slice_2d(&res, &att_in, 1, w * h, k * h, h)?;
        rms(ex, &att_in, &bw.final_norm, &hidden, k, h, c.rms_norm_eps)?;
    }
    let base_l = ex.alloc_f32(k * v)?;
    ex.project_f32(thead, &hidden, k, &base_l)?;
    run_tail(
        ex, st, c, bw, &hidden, &base_l, &rms_d, &den_d, &packed, &msg, anchor, k, h, v, ret_logits,
    )
}
