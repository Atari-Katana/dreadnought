//! RTX 5060 Ti GPU validation tests for MTP, DFlash2, DSpark, and DSpine neural drafters
//! plus end-to-end speculative propose + verify + GDN/KV/drafter rollback parity.

mod fixtures;
mod oracle;

use infernix_models::drafter_block::{copy_buf_host, ingest_tap_prefix};
use infernix_models::drafter_taps::qwen3_5_forward_with_taps;
use infernix_models::drafter_weights::DrafterState;
use infernix_models::load_options::SpeculativeBackend;
use serde_json::json;

use fixtures::{
    EPS, H, HD, IR, NH, NKV, Tb, V, add_block_weights, add_in, add_q35_target, argmax, bf16_rows,
    build_dspine_art, check_rejections_and_capacity, load_and_tap, max_diff, tmp_art,
};
use oracle::{
    attend, mv, rms, rms_heads, rope, run_dflash2_ref, run_dspark_ref, run_dspine_ref,
    run_dspine_ref_cfg, sig, swiglu,
};

#[test]
fn test_mtp_gpu_matches_fp64_reference() {
    let mut tb = Tb::new();
    let text = add_q35_target(&mut tb);
    tb.bf(
        "mtp/input_projection",
        vec![H as u64, (2 * H) as u64],
        101,
        0.3,
    );
    for (k, sd) in [
        ("embedding_norm", 102),
        ("hidden_norm", 103),
        ("final_norm", 104),
        ("layers/0/input_norm", 105),
        ("layers/0/post_attention_norm", 106),
    ] {
        tb.bf(&format!("mtp/{k}"), vec![H as u64], sd, 0.1);
    }
    for (k, r, sd) in [
        ("query", 16, 107),
        ("key", 8, 108),
        ("gate", 16, 109),
        ("value", 8, 110),
        ("output", 16, 111),
    ] {
        tb.bf(
            &format!("mtp/layers/0/attention/{k}"),
            vec![r, H as u64],
            sd,
            0.3,
        );
    }
    tb.bf(
        "mtp/layers/0/attention/query_norm",
        vec![HD as u64],
        112,
        0.1,
    );
    tb.bf("mtp/layers/0/attention/key_norm", vec![HD as u64], 113, 0.1);
    for (k, r, c, sd) in [
        ("gate", IR, H, 114),
        ("up", IR, H, 115),
        ("down", H, IR, 116),
    ] {
        tb.bf(
            &format!("mtp/layers/0/mlp/{k}"),
            vec![r as u64, c as u64],
            sd,
            0.25,
        );
    }
    let path = tmp_art("mtp");
    tb.write(
        &path,
        text,
        ("mtp", json!({ "architectures": ["Qwen3_5Mtp"] })),
    );

    let toks = [1, 5, 9];
    let (ctx, stream, tgt, dm, mut dst, tap) = load_and_tap(&path, SpeculativeBackend::Mtp, &toks);
    let h_rows = bf16_rows(&tap.last_hidden, toks.len());
    let out = dm
        .propose(
            &ctx,
            &stream,
            &mut dst,
            11,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();

    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    let mut step = |tok: i32, ph: &[f64], pos: usize| -> (Vec<f64>, Vec<f64>) {
        let mut cat = rms(
            &tb.w("text/token_embedding")[(tok as usize) * H..(tok as usize + 1) * H],
            tb.w("mtp/embedding_norm"),
            true,
        );
        cat.extend(rms(ph, tb.w("mtp/hidden_norm"), true));
        let mut x = mv(tb.w("mtp/input_projection"), &cat, H, 2 * H);
        let n = rms(&x, tb.w("mtp/layers/0/input_norm"), true);
        let (mut q, mut k, g, v) = (
            mv(tb.w("mtp/layers/0/attention/query"), &n, NH * HD, H),
            mv(tb.w("mtp/layers/0/attention/key"), &n, NKV * HD, H),
            mv(tb.w("mtp/layers/0/attention/gate"), &n, NH * HD, H),
            mv(tb.w("mtp/layers/0/attention/value"), &n, NKV * HD, H),
        );
        rms_heads(&mut q, tb.w("mtp/layers/0/attention/query_norm"), NH, true);
        rms_heads(&mut k, tb.w("mtp/layers/0/attention/key_norm"), NKV, true);
        rope(&mut q, NH, pos);
        rope(&mut k, NKV, pos);
        ks.push(k);
        vs.push(v);
        let att: Vec<f64> = attend(&q, &ks, &vs)
            .into_iter()
            .zip(g)
            .map(|(a, gv)| a * sig(gv))
            .collect();
        add_in(
            &mut x,
            &mv(tb.w("mtp/layers/0/attention/output"), &att, H, NH * HD),
        );
        let mn = rms(&x, tb.w("mtp/layers/0/post_attention_norm"), true);
        add_in(&mut x, &swiglu(&tb, "mtp/layers/0/mlp", &mn));
        let hn = rms(&x, tb.w("mtp/final_norm"), true);
        (mv(tb.w("text/output_head"), &hn, V, H), hn)
    };
    for (p, &tk) in [5, 9].iter().enumerate() {
        let _ = step(tk, &h_rows[p], p);
    }
    let (l0, h0) = step(11, &h_rows[2], 2);
    let t0 = argmax(&l0);
    let (l1, _) = step(t0, &h0, 3);
    assert_eq!(out.tokens, vec![t0, argmax(&l1)]);
    assert!(max_diff(&[l0, l1].concat(), &out.logits) < 0.08);
}

#[test]
fn test_dflash2_gpu_matches_fp64_reference() {
    let mut tb = Tb::new();
    let text = add_q35_target(&mut tb);
    add_block_weights(&mut tb, "dflash2", 200, false, true);
    tb.bf(
        "dflash2/candidate_selector/hidden_projection",
        vec![8, H as u64],
        230,
        0.3,
    );
    tb.bf(
        "dflash2/candidate_selector/predecessor_codebook",
        vec![V as u64, 8],
        231,
        0.3,
    );
    tb.bf(
        "dflash2/candidate_selector/successor_codebook",
        vec![V as u64, 8],
        232,
        0.3,
    );
    let cfg = json!({
        "num_hidden_layers": 1, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "intermediate_size": IR, "rms_norm_eps": EPS, "rope_theta": 10000.0, "layer_types": ["sliding_attention"],
        "dflash_config": { "mask_token_id": 0, "target_layer_ids": [0, 2], "block_size": 3, "conv_kernel_size": 2, "conv_group_size": 4, "selector_rank": 8, "selector_top_k": 6, "final_logit_softcapping": 0.0 }
    });
    let path = tmp_art("dflash2");
    tb.write(&path, text, ("dflash2", cfg));

    let toks = [1, 5];
    let (ctx, stream, tgt, dm, mut dst, tap) =
        load_and_tap(&path, SpeculativeBackend::DFlash2, &toks);
    let taps = bf16_rows(tap.tapped.as_ref().unwrap(), toks.len());
    let out = dm
        .propose(
            &ctx,
            &stream,
            &mut dst,
            7,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();
    let (bl, ref_toks, ref_edges) = run_dflash2_ref(&tb, &taps);
    assert!(max_diff(&bl, &out.logits) < 0.08);
    assert_eq!(out.tokens, ref_toks);
    assert!(max_diff(&ref_edges, &out.edge_scores) < 0.08);
}

#[test]
fn test_dspark_gpu_matches_fp64_reference() {
    let mut tb = Tb::new();
    let text = add_q35_target(&mut tb);
    add_block_weights(&mut tb, "dspark", 300, true, false);
    tb.bf("dspark/feature_weights", vec![2, 2], 330, 0.5);
    tb.bf("dspark/mask_embedding", vec![H as u64], 331, 0.3);
    tb.bf("dspark/markov/embedding", vec![V as u64, 8], 332, 0.3);
    tb.bf(
        "dspark/markov/projection",
        vec![24, (16 + 2 * H) as u64],
        333,
        0.25,
    );
    tb.bf("dspark/markov/projection_bias", vec![24], 334, 0.1);
    tb.bf("dspark/markov/fold", vec![V as u64, 8], 335, 0.25);
    tb.bf("dspark/markov/fold_bias", vec![V as u64], 336, 0.1);
    let cfg = json!({
        "num_hidden_layers": 1, "hidden_size": H, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "intermediate_size": IR, "rms_norm_eps": EPS, "rope_theta": 10000.0, "layer_types": ["full_attention"],
        "target_layer_ids": [0, 2], "block_size": 3, "markov_rank": 8
    });
    let path = tmp_art("dspark");
    tb.write(&path, text, ("dspark", cfg));

    let toks = [2, 6];
    let (ctx, stream, tgt, dm, mut dst, tap) =
        load_and_tap(&path, SpeculativeBackend::DSpark, &toks);
    let taps = bf16_rows(tap.tapped.as_ref().unwrap(), toks.len());
    let out = dm
        .propose(
            &ctx,
            &stream,
            &mut dst,
            4,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();
    let (ref_l, ref_t) = run_dspark_ref(&tb, &taps);
    assert_eq!(out.tokens, ref_t);
    assert!(max_diff(&ref_l, &out.logits) < 0.08);
}

#[test]
fn test_dspine_gpu_matches_fp64_reference_and_e2e_rollback() {
    let mut tb = Tb::new();
    let text = add_q35_target(&mut tb);
    add_block_weights(&mut tb, "dspine", 400, false, false);
    tb.bf("dspine/bridge/layers/0/read", vec![8, H as u64], 430, 0.3);
    tb.bf("dspine/bridge/layers/0/write", vec![H as u64, 4], 431, 0.3);
    tb.bf("dspine/bridge/projection", vec![12, 8], 432, 0.3);
    tb.bf("dspine/bridge/gate_bias", vec![4], 433, 0.1);
    tb.bf("dspine/bridge/sender_table", vec![V as u64, 8], 434, 0.3);
    tb.bf("dspine/bridge/head_write", vec![4, H as u64], 435, 0.3);
    let cfg = json!({
        "num_hidden_layers": 1, "hidden_size": H, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "intermediate_size": IR, "rms_norm_eps": EPS, "rope_theta": 10000.0, "layer_types": ["full_attention"],
        "dspine_config": { "mask_token_id": 0, "target_layer_ids": [0, 1], "block_size": 3, "head_top_k": 6, "code_size": 8, "rank": 4, "bridge_eps": EPS }
    });
    let path = tmp_art("dspine");
    tb.write(&path, text, ("dspine", cfg));

    let toks = [3, 8];
    let (ctx, stream, tgt, dm, mut dst, tap) =
        load_and_tap(&path, SpeculativeBackend::DSpine, &toks);
    let taps = bf16_rows(tap.tapped.as_ref().unwrap(), toks.len());
    let out = dm
        .propose(
            &ctx,
            &stream,
            &mut dst,
            6,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();

    let (bl, ref_toks, ref_edges) = run_dspine_ref(&tb, &taps);
    assert!(max_diff(&bl, &out.logits) < 0.08);
    assert_eq!(out.tokens, ref_toks);
    assert!(max_diff(&ref_edges, &out.edge_scores) < 0.08);

    let (mut base_t, mut spec_t) = (
        tgt.new_state(&ctx, 64).unwrap(),
        tgt.new_state(&ctx, 64).unwrap(),
    );
    let (mut base_d, mut spec_d) = (
        DrafterState::alloc(&ctx, &dm, 64).unwrap(),
        DrafterState::alloc(&ctx, &dm, 64).unwrap(),
    );
    for (ts, ds) in [(&mut base_t, &mut base_d), (&mut spec_t, &mut spec_d)] {
        let tp = qwen3_5_forward_with_taps(
            &tgt,
            &ctx,
            &stream,
            ts,
            &[3, 8],
            dm.target_layer_ids(),
            false,
        )
        .unwrap();
        ingest_tap_prefix(
            &dm,
            &ctx,
            &stream,
            ds,
            &[3, 8],
            tp.tapped.as_ref(),
            &tp.last_hidden,
            2,
            &tgt.weights.token_embedding,
        )
        .unwrap();
    }
    let snap = spec_d.capture_host().unwrap();
    let _draft = dm
        .propose(
            &ctx,
            &stream,
            &mut spec_d,
            6,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            false,
        )
        .unwrap();
    let vtap = qwen3_5_forward_with_taps(
        &tgt,
        &ctx,
        &stream,
        &mut spec_t,
        &[6, 1, 2],
        dm.target_layer_ids(),
        false,
    )
    .unwrap();
    spec_t.past_len = 2;
    spec_t.gdn_layers[0]
        .conv_bf16
        .copy_from_host(&copy_buf_host(&base_t.gdn_layers[0].conv_bf16).unwrap())
        .unwrap();
    spec_t.gdn_layers[0]
        .recurrent_f32
        .copy_from_host(&copy_buf_host(&base_t.gdn_layers[0].recurrent_f32).unwrap())
        .unwrap();
    spec_d.restore_host(&ctx, &snap).unwrap();
    let bt = qwen3_5_forward_with_taps(
        &tgt,
        &ctx,
        &stream,
        &mut base_t,
        &[6],
        dm.target_layer_ids(),
        false,
    )
    .unwrap();
    let stp = qwen3_5_forward_with_taps(
        &tgt,
        &ctx,
        &stream,
        &mut spec_t,
        &[6],
        dm.target_layer_ids(),
        false,
    )
    .unwrap();
    ingest_tap_prefix(
        &dm,
        &ctx,
        &stream,
        &mut base_d,
        &[6],
        bt.tapped.as_ref(),
        &bt.last_hidden,
        1,
        &tgt.weights.token_embedding,
    )
    .unwrap();
    ingest_tap_prefix(
        &dm,
        &ctx,
        &stream,
        &mut spec_d,
        &[6],
        stp.tapped.as_ref(),
        &stp.last_hidden,
        1,
        &tgt.weights.token_embedding,
    )
    .unwrap();
    assert!(
        vtap.logits.len() == 3 * V
            && max_diff(
                &bt.logits.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                &stp.logits
            ) < 1e-6
    );
    let po_b = dm
        .propose(
            &ctx,
            &stream,
            &mut base_d,
            9,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();
    let po_s = dm
        .propose(
            &ctx,
            &stream,
            &mut spec_d,
            9,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();
    assert_eq!(po_b.tokens, po_s.tokens);
}

#[test]
fn test_dspine_r512_cl_gt_win_and_rejections() {
    let (path, tb) = build_dspine_art("dspine_r512_w2", 512, 2);
    let toks = [3, 8, 1, 5];
    let (ctx, stream, tgt, dm, mut dst, tap) =
        load_and_tap(&path, SpeculativeBackend::DSpine, &toks);
    let taps = bf16_rows(tap.tapped.as_ref().unwrap(), toks.len());
    let out = dm
        .propose(
            &ctx,
            &stream,
            &mut dst,
            6,
            2,
            &tgt.weights.token_embedding,
            &tgt.weights.output_head,
            true,
        )
        .unwrap();
    let (bl, ref_toks, ref_edges) = run_dspine_ref_cfg(&tb, &taps, 512, 2, toks.len());
    assert_eq!(out.tokens, ref_toks);
    assert!(
        out.probs
            .iter()
            .all(|&p| p.is_finite() && p > 0.0 && p < 1.0)
    );
    assert!(max_diff(&bl, &out.logits) < 0.08);
    assert!(max_diff(&ref_edges, &out.edge_scores) < 0.25);
    check_rejections_and_capacity(&path, &tgt, &ctx, &stream, &dm, &tap);
}
