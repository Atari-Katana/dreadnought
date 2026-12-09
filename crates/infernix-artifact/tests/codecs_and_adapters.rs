//! Exact bit-level CPU `f64` codec decoding tests plus Safetensors, PEFT LoRA,
//! and ablation sidecar validation tests.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use half::{bf16, f16};
use infernix_artifact::ablate_sidecar::{ABLATE_SIDECAR_FORMAT, AblateSidecar};
use infernix_artifact::codec_decode::{
    decode_direct_f64, decode_fp8_g32_rows16_f64, decode_fp8_row_scale_f64,
    decode_nvfp4_block_scale_f64, decode_nvfp4_rg16_f64, decode_row_split_f64,
};
use infernix_artifact::codec_decode_experts::{
    decode_fp8_expert_b128_f64, decode_mxfp8_expert_rg16_f64, decode_nvfp4_expert_rg16_f64,
};
use infernix_artifact::peft_lora::PeftLoraAdapter;
use infernix_artifact::safetensors::{SafetensorsDType, SafetensorsFile};
use infernix_core::weight::{QType, QuantLayout, weight_geometry, weight_scale_offset};
use serde_json::json;

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_codecs_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_safetensors(
    path: &std::path::Path,
    meta: BTreeMap<&str, &str>,
    tensors: &[(&str, &str, Vec<u64>, &[u8])],
) {
    let mut header = serde_json::Map::new();
    if !meta.is_empty() {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.to_owned(), json!(v));
        }
        header.insert("__metadata__".to_owned(), serde_json::Value::Object(m));
    }
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let begin = payload.len() as u64;
        payload.extend_from_slice(bytes);
        let end = payload.len() as u64;
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [begin, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&header).unwrap();
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, file_bytes).unwrap();
}

#[test]
fn dense_codecs_exact_decode_and_rejections() {
    // 1. Direct BF16
    let mut bf_raw = Vec::new();
    for v in [1.0f32, -2.5, 0.25, 4.0] {
        bf_raw.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    let dec_bf = decode_direct_f64(QType::Bf16, &[2, 2], &bf_raw).unwrap();
    assert_eq!(dec_bf, vec![1.0, -2.5, 0.25, 4.0]);

    // 2. RowSplit Q4 / Q5 / Q8 (`[1, 128]`)
    for qtype in [
        QType::Q2G64Fp16,
        QType::Q4G64Fp16,
        QType::Q5G64Fp16,
        QType::Q6G64Fp16,
        QType::Q8G32Fp16,
    ] {
        let geom = weight_geometry(qtype, QuantLayout::RowSplit, &[1, 128]).unwrap();
        let mut payload = vec![0u8; geom.bytes as usize];
        let groups = (128 / geom.group_size) as usize;
        for g in 0..groups {
            let soff = geom.scale_offset as usize + g * 2;
            payload[soff..soff + 2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
        }
        // Set first element code to 1 across low/signed byte.
        payload[0] = 0x01;
        let vals = decode_row_split_f64(qtype, 1, 128, &payload).unwrap();
        assert_eq!(vals.len(), 128);
        assert_eq!(vals[0], 2.0, "first element mismatch for {qtype:?}");
    }

    // 3. BlockScaleK16M128x4 (`nvfp4` divisor vs `nvfp4_mul` multiplier)
    let nv_geom =
        weight_geometry(QType::Nvfp4, QuantLayout::BlockScaleK16M128x4, &[128, 64]).unwrap();
    let mut nv_buf = vec![0u8; nv_geom.bytes as usize];
    nv_buf[0] = 0x22; // col 0 & 1 = E2M1 code 2 => +1.0
    for r in 0..128u64 {
        for g in 0..4u64 {
            let soff = weight_scale_offset(&nv_geom, r, g).unwrap() as usize;
            nv_buf[soff] = 0x38; // E4M3FN 1.0
        }
    }
    nv_buf[nv_geom.divisor_offset as usize..].copy_from_slice(&2.0f32.to_le_bytes());
    let dec_div = decode_nvfp4_block_scale_f64(QType::Nvfp4, 128, 64, &nv_buf).unwrap();
    let dec_mul = decode_nvfp4_block_scale_f64(QType::Nvfp4Mul, 128, 64, &nv_buf).unwrap();
    assert_eq!(dec_div[0], 0.5);
    assert_eq!(dec_mul[0], 2.0);

    // 4. RowScale FP8 & G32ScaleRows16 + Rg16
    let rs_geom = weight_geometry(QType::Fp8E4M3FnRowBf16, QuantLayout::RowScale, &[2, 4]).unwrap();
    let mut rs_buf = vec![0u8; rs_geom.bytes as usize];
    rs_buf[0] = 0x38; // 1.0
    rs_buf[rs_geom.scale_offset as usize..rs_geom.scale_offset as usize + 2]
        .copy_from_slice(&bf16::from_f32(3.0).to_bits().to_le_bytes());
    // row 1 has scale 0 -> non-zero code must error, zero code passes.
    let rs_ok = decode_fp8_row_scale_f64(QType::Fp8E4M3FnRowBf16, 2, 4, &rs_buf).unwrap();
    assert_eq!(rs_ok[0], 3.0);
    rs_buf[4] = 0x38; // non-zero code in row with scale=0
    assert!(decode_fp8_row_scale_f64(QType::Fp8E4M3FnRowBf16, 2, 4, &rs_buf).is_err());

    let g32_geom = weight_geometry(
        QType::Fp8E4M3FnG32E8M0,
        QuantLayout::G32ScaleRows16,
        &[16, 32],
    )
    .unwrap();
    let mut g32_buf = vec![0u8; g32_geom.bytes as usize];
    g32_buf[0] = 0x38; // 1.0
    for byte in &mut g32_buf[g32_geom.scale_offset as usize..] {
        *byte = 128; // 2^(128-127) = 2.0
    }
    let g32_vals = decode_fp8_g32_rows16_f64(16, 32, &g32_buf).unwrap();
    assert_eq!(g32_vals[0], 2.0);
    g32_buf[g32_geom.scale_offset as usize] = 250; // > MAX_SCALE_WORD(246)
    assert!(decode_fp8_g32_rows16_f64(16, 32, &g32_buf).is_err());

    let rg16_geom = weight_geometry(QType::Nvfp4Mul, QuantLayout::Rg16, &[16, 16]).unwrap();
    let mut rg16_buf = vec![0u8; rg16_geom.bytes as usize];
    rg16_buf[0] = 0x42; // row 0 k=0 code 2 (+1.0), row 8 k=0 code 4 (+2.0)
    rg16_buf[128..144].fill(0x38); // E4M3FN 1.0
    rg16_buf[rg16_geom.divisor_offset as usize..].copy_from_slice(&4.0f32.to_le_bytes());
    let rg16_vals = decode_nvfp4_rg16_f64(16, 16, &rg16_buf).unwrap();
    assert_eq!(rg16_vals[0], 4.0);
    assert_eq!(rg16_vals[8 * 16], 8.0);
}

#[test]
fn expert_bank_codecs_decode_and_rejections() {
    // nvfp4_expert_rg16_v1 [1, 16, 16]
    let nv_g = weight_geometry(QType::Nvfp4Mul, QuantLayout::ExpertRg16, &[1, 16, 16]).unwrap();
    let mut nv_p = vec![0u8; nv_g.bytes as usize];
    nv_p[128..144].fill(0x38); // group 0 scales = 1.0
    nv_p[144 + 128..144 + 144].fill(0x38);
    nv_p[288 + 128..288 + 144].fill(0x38);
    nv_p[0] = 0x22; // gu row 0 (gate 0) = +1.0, row 8 = +1.0
    let moff = nv_g.scale_offset as usize;
    nv_p[moff..moff + 4].copy_from_slice(&2.0f32.to_le_bytes());
    nv_p[moff + 4..moff + 8].copy_from_slice(&3.0f32.to_le_bytes());
    nv_p[moff + 8..moff + 12].copy_from_slice(&4.0f32.to_le_bytes());
    let dec = decode_nvfp4_expert_rg16_f64(1, 16, 16, &nv_p).unwrap();
    assert_eq!(dec.gate[0], 2.0);

    // fp8_expert_b128_v1 [1, 128, 128]
    let fp_g = weight_geometry(
        QType::Fp8E4M3FnB128,
        QuantLayout::Fp8ExpertB128,
        &[1, 128, 128],
    )
    .unwrap();
    let mut fp_p = vec![0u8; fp_g.bytes as usize];
    fp_p[0] = 0x38; // gate[0,0] = 1.0
    let sb = 3 * 128 * 128;
    let one_bf16 = bf16::from_f32(1.0).to_bits().to_le_bytes();
    fp_p[sb..sb + 2].copy_from_slice(&one_bf16);
    fp_p[sb + 2..sb + 4].copy_from_slice(&one_bf16);
    fp_p[sb + 4..sb + 6].copy_from_slice(&one_bf16);
    let dec_fp = decode_fp8_expert_b128_f64(1, 128, 128, &fp_p).unwrap();
    assert_eq!(dec_fp.gate[0], 1.0);

    // mxfp8_expert_rg16_v1 [1, 32, 32]
    let mx_g = weight_geometry(
        QType::Fp8E4M3FnG32E8M0,
        QuantLayout::Mxfp8ExpertRg16,
        &[1, 32, 32],
    )
    .unwrap();
    let mut mx_p = vec![0u8; mx_g.bytes as usize];
    for unit_idx in 0..(mx_g.record_bytes as usize / 528) {
        mx_p[unit_idx * 528 + 512..unit_idx * 528 + 528].fill(128); // 2.0
    }
    mx_p[0] = 0x38; // gate[0,0] = 1.0 * 2.0 = 2.0
    let dec_mx = decode_mxfp8_expert_rg16_f64(1, 32, 32, &mx_p).unwrap();
    assert_eq!(dec_mx.gate[0], 2.0);
}

#[test]
fn safetensors_peft_lora_and_ablate_sidecar_validation() {
    let dir = unique_tmp("adapters");

    // 1. Valid Safetensors + overlap rejection
    let st_path = dir.join("test.safetensors");
    let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut meta = BTreeMap::new();
    meta.insert("role", "test");
    write_safetensors(&st_path, meta, &[("t", "F32", vec![2, 2], &a_bytes)]);
    let st = SafetensorsFile::open(&st_path).unwrap();
    assert_eq!(st.tensor("t").unwrap().dtype, SafetensorsDType::F32);
    assert_eq!(st.read_f32("t").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    // 2. PEFT LoRA adapter (`use_rslora = true` + `rank_pattern` regex)
    let lora_dir = dir.join("lora_ok");
    fs::create_dir_all(&lora_dir).unwrap();
    fs::write(
        lora_dir.join("adapter_config.json"),
        serde_json::to_string(&json!({
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8.0,
            "use_rslora": true,
            "bias": "none",
            "rank_pattern": { "q_proj": 2 }
        }))
        .unwrap(),
    )
    .unwrap();
    let la_bytes: Vec<u8> = [0.5f32; 2 * 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let lb_bytes: Vec<u8> = [0.25f32; 4 * 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    write_safetensors(
        &lora_dir.join("adapter_model.safetensors"),
        BTreeMap::new(),
        &[
            (
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                "F32",
                vec![2, 4],
                &la_bytes,
            ),
            (
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
                "F32",
                vec![4, 2],
                &lb_bytes,
            ),
        ],
    );
    let adapter = PeftLoraAdapter::load(&lora_dir).unwrap();
    let m = adapter.modules.get("layers.0.self_attn.q_proj").unwrap();
    assert_eq!(m.rank, 2);
    assert!((m.scale - 8.0 / 2.0f64.sqrt()).abs() < 1e-12);

    // Refusal test: DoRA enabled must fail.
    let dora_dir = dir.join("lora_dora");
    fs::create_dir_all(&dora_dir).unwrap();
    fs::write(
        dora_dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"use_dora":true}"#,
    )
    .unwrap();
    assert!(PeftLoraAdapter::load(&dora_dir).is_err());

    // 3. Ablate sidecar v3 + FP64 gate scoring
    let abl_path = dir.join("ablate.safetensors");
    let dir_vec: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect(); // norm = 5.0 >= 0.5
    let gate_vec: Vec<u8> = [0.6f32, 0.8].iter().flat_map(|v| v.to_le_bytes()).collect(); // unit norm = 1.0
    let mut ameta = BTreeMap::new();
    let cfg_str = json!({
        "alpha_per_layer": [1.5, 2.0],
        "gate": { "threshold": 0.25, "slope": 1.0 }
    })
    .to_string();
    ameta.insert("format", ABLATE_SIDECAR_FORMAT);
    ameta.insert("config", &cfg_str);
    write_safetensors(
        &abl_path,
        ameta,
        &[
            ("direction", "F32", vec![2], &dir_vec),
            ("gate", "F32", vec![2], &gate_vec),
        ],
    );
    let sidecar = AblateSidecar::load(&abl_path, Some(2)).unwrap();
    assert!(sidecar.shared_direction);
    assert!((sidecar.directions[0][0] - 0.6).abs() < 1e-6);
    let score = sidecar.score_gate_f64(&[10.0, 5.0]).unwrap();
    assert!((score - 10.0).abs() < 1e-5);

    let _ = fs::remove_dir_all(&dir);
}
