//! Integration tests verifying v3 `uses`, fused-parent `parts`/`range` packing,
//! `ArtifactWeightStore::bind` pointer alignment, and fused `linear_swiglu` GPU equivalence.

mod fixtures;

use std::fs;
use std::process::Command;

use fixtures::{assert_part, assert_use, build_dense_vlm, pat, unique_tmp};
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer, device_count};
use infernix_core::dtype::{bf16_bits_to_f32, f32_to_bf16_bits};
use infernix_core::weight::QType;
use infernix_models::moe_dispatch::{ExpertWeights, run_swiglu_mlp_fused};
use infernix_models::weights_loader::{ArtifactWeightStore, DeviceWeightBacking};
use infernix_ops::KernelCache;
use infernix_ops::elementwise::silu_and_mul_bf16;
use infernix_ops::linear::LinearOutDType;
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, GenerationRequest, KvCapacityPolicy, ScoreOptions};

fn art_str_or(p: &std::path::Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn v3_uses_fused_parent_packing_and_gpu_swiglu_equivalence() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("all");
    let hf = tmp.join("hf");
    fs::create_dir_all(&hf).unwrap();
    build_dense_vlm(&hf);

    let bf16_art = tmp.join("dense_bf16.infernix");
    let c = Command::new(bin)
        .args([
            "convert-safetensors",
            "--input-dir",
            hf.to_str().unwrap(),
            "--output",
            bf16_art.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));

    let r = ArtifactReader::open(&bf16_art).unwrap();
    let dir = r.directory();
    assert_use(dir, "text/output_head", "text/final_hidden");
    for role in ["query", "key", "value", "z", "a_projection", "b_projection"] {
        assert_use(
            dir,
            &format!("text/layers/0/gdn/{role}"),
            "text/layers/0/mixer_input",
        );
    }
    assert_use(
        dir,
        "text/layers/0/gdn/output",
        "text/layers/0/gdn/gated_output",
    );
    for role in ["query", "gate", "key", "value"] {
        assert_use(
            dir,
            &format!("text/layers/1/attention/{role}"),
            "text/layers/1/mixer_input",
        );
    }
    assert_use(
        dir,
        "text/layers/1/attention/output",
        "text/layers/1/attention/gated_output",
    );
    for l in 0..2 {
        assert_use(
            dir,
            &format!("text/layers/{l}/mlp/gate"),
            &format!("text/layers/{l}/ffn_input"),
        );
        assert_use(
            dir,
            &format!("text/layers/{l}/mlp/up"),
            &format!("text/layers/{l}/ffn_input"),
        );
        assert_use(
            dir,
            &format!("text/layers/{l}/mlp/down"),
            &format!("text/layers/{l}/mlp/product"),
        );
    }
    assert_use(dir, "vision/patch_embedding", "vision/patch_input");
    assert_use(
        dir,
        "vision/layers/0/attention/qkv",
        "vision/layers/0/attention_input",
    );
    assert_use(
        dir,
        "vision/layers/0/attention/proj",
        "vision/layers/0/attention_output",
    );
    assert_use(dir, "vision/layers/0/mlp/fc1", "vision/layers/0/mlp_input");
    assert_use(
        dir,
        "vision/layers/0/mlp/fc2",
        "vision/layers/0/mlp_activation",
    );
    assert_use(dir, "vision/merger/fc1", "vision/merger/input");
    assert_use(dir, "vision/merger/fc2", "vision/merger/activation");

    let (h, ir) = (128u64, 256u64);
    for (p, o, b, e) in [
        (
            "text/layers/0/mlp/gate",
            "text/layers/0/mlp/gate+up",
            0,
            ir * h,
        ),
        (
            "text/layers/0/mlp/up",
            "text/layers/0/mlp/gate+up",
            ir * h,
            2 * ir * h,
        ),
        (
            "text/layers/1/attention/query",
            "text/layers/1/attention/query+key+gate+value",
            0,
            128 * h,
        ),
        (
            "text/layers/1/attention/key",
            "text/layers/1/attention/query+key+gate+value",
            128 * h,
            256 * h,
        ),
        (
            "text/layers/1/attention/gate",
            "text/layers/1/attention/query+key+gate+value",
            256 * h,
            384 * h,
        ),
        (
            "text/layers/1/attention/value",
            "text/layers/1/attention/query+key+gate+value",
            384 * h,
            512 * h,
        ),
        (
            "text/layers/0/gdn/query",
            "text/layers/0/gdn/query+key+value+z",
            0,
            64 * h,
        ),
        (
            "text/layers/0/gdn/key",
            "text/layers/0/gdn/query+key+value+z",
            64 * h,
            128 * h,
        ),
        (
            "text/layers/0/gdn/value",
            "text/layers/0/gdn/query+key+value+z",
            128 * h,
            256 * h,
        ),
        (
            "text/layers/0/gdn/z",
            "text/layers/0/gdn/query+key+value+z",
            256 * h,
            384 * h,
        ),
        (
            "text/layers/0/gdn/a_projection",
            "text/layers/0/gdn/a_projection+b_projection",
            0,
            2 * h,
        ),
        (
            "text/layers/0/gdn/b_projection",
            "text/layers/0/gdn/a_projection+b_projection",
            2 * h,
            4 * h,
        ),
    ] {
        assert_part(dir, p, o, b, e);
    }

    if !device_count().is_ok_and(|n| n > 0) {
        let _ = fs::remove_dir_all(&tmp);
        return;
    }

    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();
    let x_vals = pat(12 * 128, 1.0);
    let mut x_dev = DeviceBuffer::alloc(&ctx, x_vals.len() * 2).unwrap();
    let x_bytes: Vec<u8> = x_vals
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    x_dev.copy_from_host(&x_bytes).unwrap();

    for dt in ["bf16", "fp8", "q8", "q4", "nvfp4"] {
        let art = if dt == "bf16" {
            bf16_art.clone()
        } else {
            let p = tmp.join(format!("dense_{dt}.infernix"));
            let out = Command::new(bin)
                .args([
                    "convert-safetensors",
                    "--input-dir",
                    hf.to_str().unwrap(),
                    "--output",
                    p.to_str().unwrap(),
                    "--dtype",
                    dt,
                ])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{dt}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            p
        };
        let rd = ArtifactReader::open(&art).unwrap();
        let d = rd.directory();
        assert_part(
            d,
            "text/layers/1/mlp/gate",
            "text/layers/1/mlp/gate+up",
            0,
            ir * h,
        );
        assert_part(
            d,
            "text/layers/1/mlp/up",
            "text/layers/1/mlp/gate+up",
            ir * h,
            2 * ir * h,
        );
        if dt != "bf16" {
            assert_eq!(
                d.objects[d.bindings["text/layers/1/attention/query"].parts[0]
                    .object
                    .0]
                    .id(),
                "text/layers/1/attention/query"
            );
            assert_eq!(
                d.objects[d.bindings["text/layers/0/gdn/query"].parts[0].object.0].id(),
                if dt == "nvfp4" {
                    "text/layers/0/gdn/query+key"
                } else {
                    "text/layers/0/gdn/query"
                }
            );
            assert_eq!(
                d.objects[d.bindings["text/layers/0/gdn/z"].parts[0].object.0].id(),
                "text/layers/0/gdn/z"
            );
        }
        let store = ArtifactWeightStore::load_all(&ctx, &rd, &[]).unwrap();
        let gate = store
            .bind(d, "text/layers/1/mlp/gate", &[ir, h], None)
            .unwrap();
        let up = store
            .bind(d, "text/layers/1/mlp/up", &[ir, h], None)
            .unwrap();
        let down = store
            .bind(d, "text/layers/1/mlp/down", &[h, ir], None)
            .unwrap();
        match (&gate.backing, &up.backing) {
            (
                DeviceWeightBacking::Direct { device_ptr: g, .. },
                DeviceWeightBacking::Direct { device_ptr: u, .. },
            ) => assert_eq!(*u, *g + ir * h * 2),
            (
                DeviceWeightBacking::QuantizedRowSlice {
                    parent_ptr: gp,
                    row_offset: go,
                    ..
                },
                DeviceWeightBacking::QuantizedRowSlice {
                    parent_ptr: up_p,
                    row_offset: uo,
                    ..
                },
            ) => {
                assert_eq!(gp, up_p);
                assert_eq!((*go, *uo), (0, ir as usize));
            }
            other => panic!(
                "unexpected backing for {dt}: {:?}",
                std::mem::discriminant(other.0)
            ),
        }

        let expert = ExpertWeights {
            gate: gate.clone(),
            up: up.clone(),
            down: down.clone(),
        };
        for tokens in [1usize, 12usize] {
            let (mut gb, mut ub, mut ab) = (
                DeviceBuffer::alloc(&ctx, 0).unwrap(),
                DeviceBuffer::alloc(&ctx, 0).unwrap(),
                DeviceBuffer::alloc(&ctx, 0).unwrap(),
            );
            let fused_out = DeviceBuffer::alloc(&ctx, tokens * 128 * 2).unwrap();
            let added = run_swiglu_mlp_fused(
                &cache,
                &ctx,
                &stream,
                x_dev.as_device_ptr(),
                &expert,
                tokens,
                ir as usize,
                0.0,
                0.0,
                &mut gb,
                &mut ub,
                &mut ab,
                fused_out.as_device_ptr(),
                None,
            )
            .unwrap();
            assert!(!added);
            let (g_ref, u_ref, a_ref, un_out) = (
                DeviceBuffer::alloc(&ctx, tokens * 256 * 2).unwrap(),
                DeviceBuffer::alloc(&ctx, tokens * 256 * 2).unwrap(),
                DeviceBuffer::alloc(&ctx, tokens * 256 * 2).unwrap(),
                DeviceBuffer::alloc(&ctx, tokens * 128 * 2).unwrap(),
            );
            gate.project(
                &cache,
                &ctx,
                &stream,
                x_dev.as_device_ptr(),
                tokens,
                g_ref.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .unwrap();
            up.project(
                &cache,
                &ctx,
                &stream,
                x_dev.as_device_ptr(),
                tokens,
                u_ref.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .unwrap();
            silu_and_mul_bf16(
                &cache,
                &ctx,
                &stream,
                g_ref.as_device_ptr(),
                u_ref.as_device_ptr(),
                a_ref.as_device_ptr(),
                tokens * 256,
            )
            .unwrap();
            down.project(
                &cache,
                &ctx,
                &stream,
                a_ref.as_device_ptr(),
                tokens,
                un_out.as_device_ptr(),
                LinearOutDType::Bf16,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let (mut fb, mut rb) = (vec![0u8; tokens * 256], vec![0u8; tokens * 256]);
            fused_out.copy_to_host(&mut fb).unwrap();
            un_out.copy_to_host(&mut rb).unwrap();
            let max_diff = fb
                .chunks_exact(2)
                .zip(rb.chunks_exact(2))
                .map(|(a, b)| {
                    let fa = bf16_bits_to_f32(u16::from_le_bytes([a[0], a[1]]));
                    let fb = bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    (fa - fb).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(max_diff < 2e-2, "{dt} t={tokens}: max_diff={max_diff}");
        }
        let eng = Engine::start(EngineOptions {
            artifact_path: art,
            kv_capacity: KvCapacityPolicy::explicit_capacity(64),
            ..EngineOptions::default()
        })
        .unwrap();
        let res = eng
            .generate(GenerationRequest::greedy(vec![1, 2], 3))
            .unwrap();
        assert_eq!(res.tokens.len(), 3);
        let sc = eng
            .score(vec![1, 2, 3], 1, ScoreOptions::default())
            .unwrap();
        assert!(sc.mean_nll.is_finite() && sc.perplexity.is_finite());
        eng.shutdown();
        if dt == "bf16" {
            let b_out = Command::new(bin)
                .args([
                    "bench-infer",
                    art_str_or(&bf16_art),
                    "--prompt-tokens",
                    "16",
                    "--max-new",
                    "8",
                    "--warmup",
                    "1",
                    "--iters",
                    "2",
                    "--json",
                ])
                .output()
                .unwrap();
            assert!(
                b_out.status.success(),
                "{}",
                String::from_utf8_lossy(&b_out.stderr)
            );
            let bj: serde_json::Value = serde_json::from_slice(&b_out.stdout).unwrap();
            assert!(bj["ttft_ms"].as_f64().unwrap() > 0.0);
            assert!(bj["prefill_tok_s"].as_f64().unwrap() > 0.0);
            assert!(bj["decode_tps"].as_f64().unwrap() > 0.0);
            assert!(bj["e2e_tps"].as_f64().unwrap() > 0.0);
        }
        if dt == "nvfp4" {
            assert_ne!(
                rd.describe_tensor(
                    rd.directory().bindings["text/layers/1/mlp/gate"].parts[0].object
                )
                .unwrap()
                .format,
                QType::Fp32
            );
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}
