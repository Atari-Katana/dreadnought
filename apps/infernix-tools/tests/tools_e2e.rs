//! End-to-end integration tests for `infernix-tools`: Safetensors conversion,
//! container inspection/validation, and GPU microbenchmark execution.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("infernix_tools_test_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn write_minimal_safetensors(dir: &std::path::Path) {
    let w_data: Vec<u8> = (0..(4 * 8))
        .flat_map(|i| {
            half::bf16::from_f32((i as f32) * 0.01)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let header = json!({
        "__metadata__": { "format": "pt" },
        "weight": {
            "dtype": "BF16",
            "shape": [4, 8],
            "data_offsets": [0, w_data.len()]
        }
    })
    .to_string();
    let mut hdr_bytes = header.into_bytes();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut st = Vec::new();
    st.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hdr_bytes);
    st.extend_from_slice(&w_data);
    fs::write(dir.join("model.safetensors"), st).unwrap();

    fs::write(
        dir.join("config.json"),
        json!({
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": 8,
            "vocab_size": 4,
            "num_hidden_layers": 0,
            "max_position_embeddings": 256
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn convert_safetensors_inspect_validate_and_bench_gpu() {
    let bin = env!("CARGO_BIN_EXE_infernix-tools");
    let tmp = unique_tmp("e2e");
    let src_dir = tmp.join("hf");
    fs::create_dir_all(&src_dir).unwrap();
    write_minimal_safetensors(&src_dir);
    let out_art = tmp.join("converted.infernix");

    let c = Command::new(bin)
        .args([
            "convert-safetensors",
            "--input-dir",
            &src_dir.to_string_lossy(),
            "--output",
            &out_art.to_string_lossy(),
        ])
        .output()
        .unwrap();
    assert!(
        c.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    let ins = Command::new(bin)
        .args(["inspect", &out_art.to_string_lossy(), "--json"])
        .output()
        .unwrap();
    assert!(ins.status.success());
    let j: Value = serde_json::from_slice(&ins.stdout).unwrap();
    assert_eq!(j["format_version"], 3);
    assert_eq!(j["objects"], 1);
    assert_eq!(j["tensor_formats"]["bf16"], 1);

    let val = Command::new(bin)
        .args(["validate", &out_art.to_string_lossy()])
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val.stderr)
    );

    if infernix_core::cuda::device_count().is_ok_and(|n| n > 0) {
        let b = Command::new(bin)
            .args([
                "bench-gpu",
                "--m",
                "4",
                "--n",
                "256",
                "--k",
                "256",
                "--iters",
                "5",
            ])
            .output()
            .unwrap();
        assert!(
            b.status.success(),
            "bench-gpu failed: {}",
            String::from_utf8_lossy(&b.stderr)
        );
        let txt = String::from_utf8_lossy(&b.stdout);
        assert!(
            txt.contains("eff_bw=") && txt.contains("eff_tflops="),
            "{txt}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}
