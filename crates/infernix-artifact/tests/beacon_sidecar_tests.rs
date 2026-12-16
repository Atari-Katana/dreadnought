use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use half::bf16;
use infernix_artifact::beacon_sidecar::{
    BEACON_SIDECAR_FORMAT, BeaconSidecar, BeaconSidecarConfig,
};
use serde_json::{Map, Value, json};

fn write_safetensors(
    path: &Path,
    format: &str,
    config_json: String,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut header = Map::new();
    let mut meta = Map::new();
    meta.insert("format".to_owned(), Value::String(format.to_owned()));
    meta.insert("config".to_owned(), Value::String(config_json));
    header.insert("__metadata__".to_owned(), Value::Object(meta));

    let mut payload = Vec::new();
    let mut offset = 0usize;
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        payload.extend_from_slice(data);
        offset = end;
    }

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, file_bytes).unwrap();
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

fn base_cfg() -> BeaconSidecarConfig {
    BeaconSidecarConfig {
        architecture: "qwen3_5".to_owned(),
        hidden_size: 8,
        num_attention_layers: 1,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        default_interval: 16,
        supported_ratios: vec![2, 4, 8],
        rope_free_beacon_keys: true,
        gated_attention: true,
        beacon_token_id: Some(151_665),
    }
}

fn test_dir(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("infernix_beacon_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn beacon_sidecar_roundtrip_loads_f32_and_bf16_tensors() {
    let dir = test_dir("roundtrip");
    let path = dir.join("beacon.safetensors");
    let cfg = base_cfg();
    let cfg_json = serde_json::to_string(&cfg).unwrap();

    let emb = f32_bytes(&(0..8).map(|i| i as f32 * 0.25).collect::<Vec<_>>());
    let q = bf16_bytes(&vec![0.1; 8 * 8]);
    let k = bf16_bytes(&vec![0.2; 4 * 8]);
    let v = bf16_bytes(&vec![0.3; 4 * 8]);
    let o = bf16_bytes(&vec![0.4; 8 * 8]);
    let g = bf16_bytes(&vec![0.5; 8 * 8]);
    let qn = f32_bytes(&[1.0; 4]);
    let kn = f32_bytes(&[1.0; 4]);

    write_safetensors(
        &path,
        BEACON_SIDECAR_FORMAT,
        cfg_json,
        &[
            ("beacon_embedding", "F32", vec![1, 8], emb),
            ("layers.0.q_proj.weight", "BF16", vec![8, 8], q),
            ("layers.0.k_proj.weight", "BF16", vec![4, 8], k),
            ("layers.0.v_proj.weight", "BF16", vec![4, 8], v),
            ("layers.0.o_proj.weight", "BF16", vec![8, 8], o),
            ("layers.0.gate_proj.weight", "BF16", vec![8, 8], g),
            ("layers.0.q_norm.weight", "F32", vec![4], qn),
            ("layers.0.k_norm.weight", "F32", vec![4], kn),
        ],
    );

    let loaded = BeaconSidecar::load(&path).expect("load sidecar");
    assert_eq!(loaded.config, cfg);
    assert_eq!(loaded.beacon_embedding_bf16.len(), 16);
    assert_eq!(loaded.layers.len(), 1);
    assert!(loaded.layers[0].gate_proj_bf16.is_some());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn beacon_sidecar_rejects_bad_ratio_extra_tensor_and_nan() {
    let dir = test_dir("rejects");
    let p_bad_ratio = dir.join("bad_ratio.safetensors");
    let mut cfg = base_cfg();
    cfg.supported_ratios = vec![1];
    write_safetensors(
        &p_bad_ratio,
        BEACON_SIDECAR_FORMAT,
        serde_json::to_string(&cfg).unwrap(),
        &[(
            "beacon_embedding",
            "BF16",
            vec![1, 8],
            bf16_bytes(&vec![0.0; 8]),
        )],
    );
    assert!(BeaconSidecar::load(&p_bad_ratio).is_err());

    let p_extra = dir.join("extra.safetensors");
    let mut good = base_cfg();
    good.gated_attention = false;
    let map: BTreeMap<&str, (&str, Vec<usize>, Vec<u8>)> = BTreeMap::from([
        (
            "beacon_embedding",
            ("BF16", vec![1, 8], bf16_bytes(&vec![0.0; 8])),
        ),
        (
            "layers.0.q_proj.weight",
            ("BF16", vec![8, 8], bf16_bytes(&vec![0.1; 64])),
        ),
        (
            "layers.0.k_proj.weight",
            ("BF16", vec![4, 8], bf16_bytes(&vec![0.1; 32])),
        ),
        (
            "layers.0.v_proj.weight",
            ("BF16", vec![4, 8], bf16_bytes(&vec![0.1; 32])),
        ),
        (
            "layers.0.o_proj.weight",
            ("BF16", vec![8, 8], bf16_bytes(&vec![0.1; 64])),
        ),
        (
            "unexpected.weight",
            ("BF16", vec![4], bf16_bytes(&vec![f32::NAN; 4])),
        ),
    ]);
    let list = map
        .iter()
        .map(|(k, v)| (*k, v.0, v.1.clone(), v.2.clone()))
        .collect::<Vec<_>>();
    write_safetensors(
        &p_extra,
        BEACON_SIDECAR_FORMAT,
        serde_json::to_string(&good).unwrap(),
        &list,
    );
    assert!(BeaconSidecar::load(&p_extra).is_err());
    let _ = fs::remove_dir_all(&dir);
}
