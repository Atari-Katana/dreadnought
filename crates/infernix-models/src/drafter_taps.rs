//! Target-model GPU forward helpers extracting intermediate hidden taps and
//! final unmasked/normed hidden states for neural drafter ingestion.

use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer};
use infernix_ops::KernelCache;
use infernix_ops::adapters::{direction_cut_bf16, tanh_softcap_f32};
use infernix_ops::norm_rope::RmsEpilogue;
use infernix_ops::stream_mix::{block_residual_mix_bf16, broadcast_streams_bf16, gated_blend_bf16};

use crate::drafter_kernels::run_gated_attn;
pub use crate::drafter_taps_ext::{inkling2_forward_with_taps, qwen4_forward_with_taps};
use crate::error::{ModelError, ModelResult};
use crate::forward_scratch::ForwardScratch;
use crate::gdn_layer::{GdnLayerState, GdnRunDims, GdnWeights, run_gdn_layer};
use crate::gpu_exec::GpuExec;
use crate::inkling2_weights::MessageGateWeights;
use crate::kv_state::PagedKvLayer;
use crate::moe_dispatch::{
    ExpertWeights, MoeDispatchOptions, SharedMoeBranch, run_sparse_moe, run_swiglu_mlp,
};
use crate::qwen3_5_config::{AttentionConfig, FfnConfig};
use crate::qwen3_5_forward::{Qwen3_5Model, Qwen3_5State};
use crate::qwen3_5_weights::{FfnWeights, MixerWeights};
use crate::weight_placement::gather_embeddings_bf16;
use crate::weights_loader::DeviceWeight;

pub struct TargetTapOutput {
    pub logits: Vec<f32>,
    pub last_hidden: DeviceBuffer,
    pub tapped: Option<DeviceBuffer>,
}

pub(crate) struct TapRun<'a> {
    pub(crate) ex: GpuExec<'a>,
    pub(crate) pos: DeviceBuffer,
    pub(crate) scratch: ForwardScratch,
    pub(crate) past: usize,
    pub(crate) t: usize,
    pub(crate) h: usize,
    pub(crate) v: usize,
    pub(crate) eps: f32,
}

pub(crate) type Rop = (AttentionConfig, usize, f32, [u32; 3]);

impl<'a> TapRun<'a> {
    pub(crate) fn open(
        cache: &'a KernelCache,
        ctx: &'a CudaContext,
        stream: &'a CudaStream,
        dims: [usize; 4],
        eps: f32,
    ) -> ModelResult<Self> {
        let ex = GpuExec { cache, ctx, stream };
        let [past, t, h, v] = dims;
        let pos_v: Vec<i32> = (past as i32..(past + t) as i32).collect();
        Ok(Self {
            ex,
            pos: ex.upload_i32(&pos_v)?,
            scratch: ForwardScratch::new(ctx)?,
            past,
            t,
            h,
            v,
            eps,
        })
    }

    pub(crate) fn b(&self, n: usize) -> ModelResult<DeviceBuffer> {
        self.ex.alloc_bf16(n)
    }

    pub(crate) fn bsafe<const N: usize>(&self, n: usize) -> ModelResult<[DeviceBuffer; N]> {
        let mut v = Vec::with_capacity(N);
        for _ in 0..N {
            v.push(self.b(n)?);
        }
        Ok(v.try_into().ok().unwrap())
    }

    pub(crate) fn th(&self) -> ModelResult<DeviceBuffer> {
        self.b(self.t * self.h)
    }

    pub(crate) fn ths<const N: usize>(&self) -> ModelResult<[DeviceBuffer; N]> {
        self.bsafe(self.t * self.h)
    }

    pub(crate) fn sc(
        &self,
        s: &DeviceBuffer,
        d: &DeviceBuffer,
        r: usize,
        c: usize,
        ds: usize,
        off: usize,
    ) -> ModelResult<()> {
        self.ex.scatter_2d(s, d, r, c, ds, off)
    }

    pub(crate) fn cp1(&self, s: &DeviceBuffer, d: &DeviceBuffer) -> ModelResult<()> {
        self.sc(s, d, 1, self.t * self.h, self.t * self.h, 0)
    }

    pub(crate) fn emb(
        &self,
        w: &DeviceWeight,
        tk: &[i32],
        o: &mut DeviceBuffer,
    ) -> ModelResult<()> {
        let mut tok_buf = DeviceBuffer::alloc(self.ex.ctx, tk.len() * 4)?;
        gather_embeddings_bf16(
            self.ex.cache,
            self.ex.ctx,
            self.ex.stream,
            w,
            tk,
            &mut tok_buf,
            o,
            self.h,
            self.v,
        )
    }

    pub(crate) fn rms(
        &self,
        x: &DeviceBuffer,
        w: &DeviceWeight,
        o: &DeviceBuffer,
        off: bool,
    ) -> ModelResult<()> {
        let ep = if off {
            RmsEpilogue::Offset
        } else {
            RmsEpilogue::Plain
        };
        self.ex
            .rmsnorm(x, w.direct_ptr()?, o, self.t, self.h, self.eps, ep)
    }

    pub(crate) fn tap(
        &self,
        s: &DeviceBuffer,
        d: &mut Option<DeviceBuffer>,
        ids: &[u32],
        id: u32,
    ) -> ModelResult<()> {
        if let Some(tb) = d {
            for (j, &tid) in ids.iter().enumerate() {
                if tid == id {
                    self.sc(s, tb, self.t, self.h, ids.len() * self.h, j * self.h)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn ga(
        &self,
        w: [&DeviceWeight; 7],
        kv: &mut PagedKvLayer,
        x: &DeviceBuffer,
        r: Rop,
        o: &DeviceBuffer,
    ) -> ModelResult<()> {
        run_gated_attn(
            self.ex, w, kv, x, &self.pos, None, self.past, self.t, r.0, r.1, r.2, r.3, self.eps, o,
        )
    }

    pub(crate) fn gdn(
        &mut self,
        kv: &mut GdnLayerState,
        gw: &GdnWeights,
        x: &DeviceBuffer,
        d: GdnRunDims,
        o: &DeviceBuffer,
    ) -> ModelResult<()> {
        run_gdn_layer(
            self.ex,
            gw,
            kv,
            &mut self.scratch,
            d,
            x.as_device_ptr(),
            self.t,
            o.as_device_ptr(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn smoe(
        &self,
        x: &DeviceBuffer,
        r: &DeviceWeight,
        rb: Option<&DeviceWeight>,
        e: &[ExpertWeights],
        sh: Option<&SharedMoeBranch>,
        opt: MoeDispatchOptions,
        o: &DeviceBuffer,
    ) -> ModelResult<()> {
        let (ex, bp) = (self.ex, rb.map(|b| b.direct_ptr()).transpose()?);
        run_sparse_moe(
            ex.cache,
            ex.ctx,
            ex.stream,
            x.as_device_ptr(),
            r,
            bp,
            e,
            sh,
            opt,
            self.t,
            o.as_device_ptr(),
        )
    }

    pub(crate) fn bcast(
        &self,
        y: &DeviceBuffer,
        inj: &DeviceBuffer,
        st: &DeviceBuffer,
        s: usize,
    ) -> ModelResult<()> {
        let ex = self.ex;
        Ok(broadcast_streams_bf16(
            ex.cache,
            ex.ctx,
            ex.stream,
            y.as_device_ptr(),
            inj.as_device_ptr(),
            st.as_device_ptr(),
            self.t,
            s,
            self.h,
        )?)
    }

    pub(crate) fn fin(
        &self,
        h: &DeviceBuffer,
        hd: &DeviceWeight,
        past: &mut usize,
        cap: f32,
        tp: Option<DeviceBuffer>,
    ) -> ModelResult<TargetTapOutput> {
        let (x, lb, lh) = (self.ex, self.ex.alloc_f32(self.t * self.v)?, self.th()?);
        x.project_f32(hd, h, self.t, &lb)?;
        if cap > 0.0 {
            let p = lb.as_device_ptr();
            tanh_softcap_f32(x.cache, x.ctx, x.stream, p, p, self.t * self.v, cap)?;
        }
        *past += self.t;
        self.cp1(h, &lh)?;
        Ok(TargetTapOutput {
            logits: x.download_f32(&lb, self.t * self.v)?,
            last_hidden: lh,
            tapped: tp,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_opt(
    ne: u32,
    tk: u32,
    h: usize,
    ir: u32,
    sig: bool,
    rs: f32,
    gs: f32,
    us: f32,
) -> MoeDispatchOptions {
    MoeDispatchOptions {
        num_experts: ne as usize,
        top_k: tk as usize,
        hidden_size: h,
        intermediate_size: ir as usize,
        use_sigmoid: sig,
        renorm: true,
        route_scale: rs,
        gate_softcap: gs,
        up_softcap: us,
    }
}

pub fn qwen3_5_forward_with_taps(
    m: &Qwen3_5Model,
    ctx: &CudaContext,
    stream: &CudaStream,
    st: &mut Qwen3_5State,
    toks: &[i32],
    taps: &[u32],
    ablate: bool,
) -> ModelResult<TargetTapOutput> {
    if toks.is_empty() {
        return Err(ModelError::InvalidInput("empty token slice".into()));
    }
    let (c, t) = (&m.config.text, toks.len());
    let (h, v) = (c.hidden_size as usize, c.vocab_size as usize);
    let mut r = TapRun::open(
        &m.cache,
        ctx,
        stream,
        [st.past_len, t, h, v],
        c.rms_norm_eps,
    )?;
    let [mut hid, norm, out] = r.ths()?;
    r.emb(&m.weights.token_embedding, toks, &mut hid)?;
    let mut tp = (!taps.is_empty())
        .then(|| r.b(t * taps.len() * h))
        .transpose()?;
    let rp = c
        .rope_parameters
        .as_ref()
        .map_or((0, 10_000.0, [0; 3]), |p| {
            (p.rotary_dim as usize, p.rope_theta, p.mrope_section)
        });
    let rop = (c.attention.unwrap(), rp.0, rp.1, rp.2);
    for (li, l) in m.weights.layers.iter().enumerate() {
        r.rms(&hid, &l.input_norm, &norm, true)?;
        let cp = c.compact_layer_indices[li] as usize;
        match &l.mixer {
            MixerWeights::Attention(a) => r.ga(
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
                &norm,
                rop,
                &out,
            )?,
            MixerWeights::Gdn(gw) => {
                let g = c.gdn.unwrap();
                let dm = GdnRunDims {
                    key_heads: g.linear_num_key_heads as usize,
                    key_dim: g.linear_key_head_dim as usize,
                    value_heads: g.linear_num_value_heads as usize,
                    value_dim: g.linear_value_head_dim as usize,
                    rms_norm_eps: c.rms_norm_eps,
                    a_direct: false,
                    sigmoid_gate: false,
                };
                r.gdn(&mut st.gdn_layers[cp], gw, &norm, dm, &out)?;
            }
        }
        r.ex.residual_add(&hid, &out, &hid, t * h)?;
        if ablate && let Some(cut) = &l.ablate_cut {
            direction_cut_bf16(
                r.ex.cache,
                ctx,
                stream,
                hid.as_device_ptr(),
                cut.unit_dir_f32.as_device_ptr(),
                t,
                h,
                cut.alpha,
            )?;
        }
        r.rms(&hid, &l.post_attention_norm, &norm, true)?;
        match (&l.ffn, c.ffn) {
            (FfnWeights::Dense(mlp), FfnConfig::Dense(dc)) => run_swiglu_mlp(
                r.ex.cache,
                ctx,
                stream,
                norm.as_device_ptr(),
                mlp,
                t,
                dc.intermediate_size as usize,
                0.0,
                0.0,
                out.as_device_ptr(),
            )?,
            (FfnWeights::Moe(mw), FfnConfig::Moe(mc)) => {
                let sh = SharedMoeBranch {
                    mlp: mw.shared.mlp.clone(),
                    score_gate: Some(mw.shared_score.clone()),
                };
                let opt = moe_opt(
                    mc.num_experts,
                    mc.num_experts_per_tok,
                    h,
                    mc.moe_intermediate_size,
                    false,
                    1.0,
                    0.0,
                    0.0,
                );
                r.smoe(&norm, &mw.router, None, &mw.experts, Some(&sh), opt, &out)?;
            }
            _ => unreachable!(),
        }
        r.ex.residual_add(&hid, &out, &hid, t * h)?;
        r.tap(&hid, &mut tp, taps, li as u32)?;
    }
    r.rms(&hid, &m.weights.final_norm, &norm, true)?;
    r.tap(&norm, &mut tp, taps, c.num_hidden_layers)?;
    r.fin(&norm, &m.weights.output_head, &mut st.past_len, 0.0, tp)
}

pub(crate) fn ink_mix(
    r: &TapRun<'_>,
    bl: &DeviceBuffer,
    nb: usize,
    cap: usize,
    cur: &DeviceBuffer,
    q: &DeviceWeight,
    o: &DeviceBuffer,
) -> ModelResult<()> {
    r.sc(cur, bl, 1, r.t * r.h, cap * r.t * r.h, nb * r.t * r.h)?;
    Ok(block_residual_mix_bf16(
        r.ex.cache,
        r.ex.ctx,
        r.ex.stream,
        bl.as_device_ptr(),
        q.direct_ptr()?,
        o.as_device_ptr(),
        r.t,
        nb + 1,
        r.h,
        r.eps,
    )?)
}

pub(crate) fn ink_msg(
    r: &TapRun<'_>,
    g: &MessageGateWeights,
    x: &DeviceBuffer,
    msg: &DeviceBuffer,
    o: &DeviceBuffer,
    rk: usize,
) -> ModelResult<()> {
    let raw: Vec<u8> = vec![half::bf16::from_f32(1.0).to_bits(); r.h]
        .into_iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let mut ones = DeviceBuffer::alloc(r.ex.ctx, raw.len())?;
    ones.copy_from_host(&raw)?;
    let ([xn, mn, fb, gb], cat, z) = (r.ths()?, r.b(r.t * 2 * r.h)?, r.b(r.t * rk)?);
    for (s, d, off) in [(x, &xn, 0), (msg, &mn, r.h)] {
        r.ex.rmsnorm(
            s,
            ones.as_device_ptr(),
            d,
            r.t,
            r.h,
            r.eps,
            RmsEpilogue::Plain,
        )?;
        r.sc(d, &cat, r.t, r.h, 2 * r.h, off)?;
    }
    r.ex.project(&g.down, &cat, r.t, &z)?;
    r.ex.project(&g.forget, &z, r.t, &fb)?;
    r.ex.project(&g.gain, &z, r.t, &gb)?;
    Ok(gated_blend_bf16(
        r.ex.cache,
        r.ex.ctx,
        r.ex.stream,
        x.as_device_ptr(),
        msg.as_device_ptr(),
        fb.as_device_ptr(),
        gb.as_device_ptr(),
        o.as_device_ptr(),
        r.t * r.h,
    )?)
}
