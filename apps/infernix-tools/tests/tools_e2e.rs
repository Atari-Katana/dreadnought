//! End-to-end integration tests for `infernix-tools`: Safetensors conversion,
//! container inspection/validation, and GPU microbenchmark execution.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use half::bf16;
use infernix_artifact::codec_decode::{
    decode_fp8_row_scale_f64, decode_nvfp4_block_scale_f64, decode_row_split_f64,
};
use infernix_artifact::reader::ArtifactReader;
use infernix_core::cuda::{CudaContext, CudaStream, DeviceBuffer, device_count};
use infernix_core::weight::{QType, QuantLayout};
use infernix_ops::kernel_cache::KernelCache;
use infernix_ops::linear::{LinearOutDType, linear};
use serde_json::{Map, Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infernix_tools_test_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn write_st_dir(
    dir: &Path,
    tensors: &[(&str, &str, Vec<u64>, &[u8])],
    hidden: usize,
    vocab: usize,
    layers: usize,
) {
    fs::create_dir_all(dir).unwrap();
    let mut data = Vec::<u8>::new();
    let mut hdr = Map::new();
    hdr.insert("__metadata__".into(), json!({ "format": "pt" }));
    for (name, dtype, shape, bytes) in tensors {
        let off0 = data.len();
        data.extend_from_slice(bytes);
        hdr.insert(
            (*name).into(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [off0, data.len()] }),
        );
    }
    let mut hb = Value::Object(hdr).to_string().into_bytes();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut st = Vec::with_capacity(8 + hb.len() + data.len());
    st.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    st.extend_from_slice(&hb);
    st.extend_from_slice(&data);
    fs::write(dir.join("model.safetensors"), st).unwrap();
    fs::write(
        dir.join("config.json"),
        json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_hidden_layers": layers,
            "max_position_embeddings": 256
        })
        .to_string(),
    )
    .unwrap();
}

fn write_minimal_safetensors(dir: &Path) {
    let w_data: Vec<u8> = (0..(4 * 8))
        .flat_map(|i| bf16::from_f32((i as f32) * 0.01).to_bits().to_le_bytes())
        .collect();
    write_st_dir(dir, &[("weight", "BF16", vec![4, 8], &w_data)], 8, 4, 0);
}

#[test]
fn convert_safetensors_inspect_validate_and_bench_gpu() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("e2e");
    let src_dir = tmp.join("hf");
    fs::create_dir_all(&src_dir).unwrap();
    write_minimal_safetensors(&src_dir);
    let out_art = tmp.join("converted.infernix");

    let (src_s, out_s) = (src_dir.to_string_lossy(), out_art.to_string_lossy());
    let c = run_bin(
        bin,
        &[
            "convert-safetensors",
            "--input-dir",
            &src_s,
            "--output",
            &out_s,
        ],
    );
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let ins = run_bin(bin, &["inspect", &out_s, "--json"]);
    assert!(ins.status.success());
    let j: Value = serde_json::from_slice(&ins.stdout).unwrap();
    assert_eq!(j["format_version"], 3);
    assert_eq!(j["objects"], 1);
    assert_eq!(j["tensor_formats"]["bf16"], 1);
    let val = run_bin(bin, &["validate", &out_s]);
    assert!(
        val.status.success(),
        "{}",
        String::from_utf8_lossy(&val.stderr)
    );
    if device_count().is_ok_and(|n| n > 0) {
        let b = run_bin(
            bin,
            &[
                "bench-gpu",
                "--m",
                "4",
                "--n",
                "256",
                "--k",
                "256",
                "--iters",
                "5",
            ],
        );
        assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
        let txt = String::from_utf8_lossy(&b.stdout);
        assert!(
            txt.contains("eff_bw=") && txt.contains("eff_tflops="),
            "{txt}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

fn run_bin(bin: &str, args: &[&str]) -> std::process::Output {
    Command::new(bin).args(args).output().unwrap()
}

#[test]
fn negative_nonfinite_and_sharded_conversion_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("neg_shard");

    // 1. Non-finite weights must be rejected by every quantized --dtype
    let nan_dir = tmp.join("nan_hf");
    let mut vals = vec![0.25_f32; 128 * 128];
    vals[7] = f32::NAN;
    vals[19] = f32::INFINITY;
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_st_dir(
        &nan_dir,
        &[(
            "model.layers.0.mlp.down_proj.weight",
            "F32",
            vec![128, 128],
            &raw,
        )],
        128,
        128,
        1,
    );

    let nan_s = nan_dir.to_string_lossy();
    for dt in ["fp8", "q8", "q4", "nvfp4"] {
        let out = tmp.join(format!("bad_{dt}.infernix"));
        let res = run_bin(
            bin,
            &[
                "convert-safetensors",
                "--input-dir",
                &nan_s,
                "--output",
                &out.to_string_lossy(),
                "--dtype",
                dt,
            ],
        );
        assert!(!res.status.success(), "{dt} accepted NaN/Inf weights");
        let err = String::from_utf8_lossy(&res.stderr);
        assert!(err.contains("non-finite weight"), "{dt}: {err}");
    }

    // 2. Sharded --shard-mib 1 conversion + validate + CLI edge rejections
    let sh_dir = tmp.join("shard_hf");
    let big: Vec<u8> = (0..(1024 * 1024))
        .map(|i| ((i % 13) as u8).wrapping_mul(3))
        .collect();
    write_st_dir(
        &sh_dir,
        &[
            ("w0.weight", "BF16", vec![1024, 512], &big),
            ("w1.weight", "BF16", vec![1024, 512], &big),
        ],
        512,
        1024,
        1,
    );

    let sh_out = tmp.join("sharded.infernix");
    let (sh_s, out_s) = (sh_dir.to_string_lossy(), sh_out.to_string_lossy());
    let ok = run_bin(
        bin,
        &[
            "convert-safetensors",
            "--input-dir",
            &sh_s,
            "--output",
            &out_s,
            "--shard-mib",
            "1",
            "--dtype",
            "q8",
        ],
    );
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let val = run_bin(bin, &["validate", &out_s]);
    assert!(
        val.status.success(),
        "{}",
        String::from_utf8_lossy(&val.stderr)
    );

    for bad in [
        vec![
            "convert-safetensors",
            "--input-dir",
            &sh_s,
            "--output",
            &out_s,
            "--shard-mib",
            "0",
        ],
        vec![
            "convert-safetensors",
            "--input-dir",
            &sh_s,
            "--output",
            &out_s,
            "--shard-mib",
            "17592186044416",
        ],
        vec!["validate", &out_s, "--bogus"],
    ] {
        assert!(
            !run_bin(bin, &bad).status.success(),
            "expected fail: {bad:?}"
        );
    }
    let _ = fs::remove_dir_all(&tmp);
}

fn write_quant_safetensors(dir: &Path) -> Vec<f32> {
    let mut w_f32 = Vec::with_capacity(128 * 128);
    let mut w_bytes = Vec::with_capacity(128 * 128 * 4);
    for r in 0..128usize {
        for c in 0..128usize {
            let v = if r == 127 {
                0.0_f32
            } else {
                (((r * 13 + c * 7) % 41) as f32 - 20.0) * 0.04
            };
            w_f32.push(v);
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let small: Vec<u8> = (0..60)
        .flat_map(|i| {
            bf16::from_f32((i as f32) * 0.02 - 0.5)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let norm: Vec<u8> = (0..128)
        .flat_map(|i| (1.0_f32 + (i as f32) * 0.001).to_le_bytes())
        .collect();
    let emb: Vec<u8> = (0..(128 * 128))
        .flat_map(|i| {
            bf16::from_f32(((i % 19) as f32 - 9.0) * 0.01)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    write_st_dir(
        dir,
        &[
            (
                "model.layers.0.mlp.down_proj.weight",
                "F32",
                vec![128, 128],
                &w_bytes,
            ),
            (
                "model.layers.0.unaligned.weight",
                "BF16",
                vec![6, 10],
                &small,
            ),
            (
                "model.layers.0.input_layernorm.weight",
                "F32",
                vec![128],
                &norm,
            ),
            ("model.embed_tokens.weight", "BF16", vec![128, 128], &emb),
        ],
        128,
        128,
        1,
    );
    w_f32
}

fn verify_gpu_linear(
    geom: &infernix_core::weight::WeightGeometry,
    w_payload: &[u8],
    w_decoded: &[f64],
) {
    let (m, n, k) = (4usize, 128usize, 128usize);
    let x_bf16: Vec<bf16> = (0..(m * k))
        .map(|i| bf16::from_f32(((i * 11 % 23) as f32 - 11.0) * 0.05))
        .collect();
    let x_bytes: Vec<u8> = x_bf16
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();

    let ctx = CudaContext::new(0).unwrap();
    let stream = CudaStream::new(&ctx).unwrap();
    let cache = KernelCache::new();
    let mut d_x = DeviceBuffer::alloc(&ctx, x_bytes.len()).unwrap();
    let mut d_w = DeviceBuffer::alloc(&ctx, w_payload.len()).unwrap();
    let d_y = DeviceBuffer::alloc(&ctx, m * n * 4).unwrap();
    d_x.copy_from_host(&x_bytes).unwrap();
    d_w.copy_from_host(w_payload).unwrap();

    linear(
        &cache,
        &ctx,
        &stream,
        d_x.as_device_ptr(),
        d_w.as_device_ptr(),
        geom,
        m,
        d_y.as_device_ptr(),
        LinearOutDType::F32,
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut y_bytes = vec![0u8; m * n * 4];
    d_y.copy_to_host(&mut y_bytes).unwrap();

    for r in 0..m {
        for c in 0..n {
            let off = (r * n + c) * 4;
            let got = f32::from_le_bytes(y_bytes[off..off + 4].try_into().unwrap());
            assert!(got.is_finite(), "non-finite GPU output at ({r},{c}): {got}");
            let mut ref_sum = 0.0_f64;
            for l in 0..k {
                ref_sum += f64::from(x_bf16[r * k + l].to_f32()) * w_decoded[c * k + l];
            }
            assert!(
                (f64::from(got) - ref_sum).abs() < 2e-2,
                "GPU linear mismatch ({r},{c}) {:?}: {got} vs {ref_sum}",
                geom.format
            );
        }
    }
}

#[test]
fn quantize_safetensors_codecs_and_gpu_linear_e2e() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("quant");
    let src_dir = tmp.join("hf");
    fs::create_dir_all(&src_dir).unwrap();
    let orig_w = write_quant_safetensors(&src_dir);
    let has_gpu = device_count().is_ok_and(|n| n > 0);

    for (dtype_arg, exp_q, exp_layout, exp_unaligned_q, max_err) in [
        (
            "fp8",
            QType::Fp8E4M3FnRowBf16,
            QuantLayout::RowScale,
            QType::Fp8E4M3FnRowBf16,
            0.15_f64,
        ),
        (
            "q8",
            QType::Q8G32Fp16,
            QuantLayout::RowSplit,
            QType::Q8G32Fp16,
            0.02_f64,
        ),
        (
            "q4",
            QType::Q4G64Fp16,
            QuantLayout::RowSplit,
            QType::Q4G64Fp16,
            0.25_f64,
        ),
        (
            "nvfp4",
            QType::Nvfp4Mul,
            QuantLayout::BlockScaleK16M128x4,
            QType::Bf16,
            0.45_f64,
        ),
    ] {
        let out_art = tmp.join(format!("model_{dtype_arg}.infernix"));
        let (src_s, out_s) = (src_dir.to_string_lossy(), out_art.to_string_lossy());
        let c = run_bin(
            bin,
            &[
                "convert-safetensors",
                "--input-dir",
                &src_s,
                "--output",
                &out_s,
                "--dtype",
                dtype_arg,
            ],
        );
        assert!(
            c.status.success(),
            "{dtype_arg}: {}",
            String::from_utf8_lossy(&c.stderr)
        );
        let v = run_bin(bin, &["validate", &out_s]);
        assert!(
            v.status.success(),
            "validate {dtype_arg}: {}",
            String::from_utf8_lossy(&v.stderr)
        );

        let reader = ArtifactReader::open(&out_art).unwrap();
        let norm_h = reader
            .find("model.layers.0.input_layernorm.weight")
            .unwrap();
        assert_eq!(reader.describe_tensor(norm_h).unwrap().format, QType::Fp32);
        let emb_h = reader.find("model.embed_tokens.weight").unwrap();
        assert_eq!(reader.describe_tensor(emb_h).unwrap().format, QType::Bf16);
        let un_h = reader.find("model.layers.0.unaligned.weight").unwrap();
        assert_eq!(
            reader.describe_tensor(un_h).unwrap().format,
            exp_unaligned_q
        );

        let dp_h = reader.find("model.layers.0.mlp.down_proj.weight").unwrap();
        let geom = reader.describe_tensor(dp_h).unwrap();
        assert_eq!(geom.format, exp_q);
        assert_eq!(geom.layout, exp_layout);
        let payload = reader.read_object(dp_h).unwrap();
        assert_eq!(payload.len() as u64, geom.bytes);

        let decoded = match exp_layout {
            QuantLayout::RowScale => decode_fp8_row_scale_f64(exp_q, 128, 128, &payload).unwrap(),
            QuantLayout::RowSplit => decode_row_split_f64(exp_q, 128, 128, &payload).unwrap(),
            QuantLayout::BlockScaleK16M128x4 => {
                decode_nvfp4_block_scale_f64(exp_q, 128, 128, &payload).unwrap()
            }
            other => panic!("unexpected layout {other:?}"),
        };
        assert_eq!(decoded.len(), orig_w.len());
        for (idx, (&dec, &orig)) in decoded.iter().zip(&orig_w).enumerate() {
            assert!(dec.is_finite(), "non-finite decode at {idx}");
            assert!(
                (dec - f64::from(orig)).abs() <= max_err,
                "{dtype_arg} idx {idx}: {dec} vs {orig}"
            );
        }
        if has_gpu {
            verify_gpu_linear(&geom, &payload, &decoded);
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}
