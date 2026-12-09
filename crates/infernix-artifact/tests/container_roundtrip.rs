//! Integration tests for Infernix v3 single-file and sharded containers,
//! reference JSON directory validation, and adversarial framing rejection.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use infernix_artifact::error::ArtifactError;
use infernix_artifact::formats::{describe_tensor, format_name, layout_name, parse_format_name};
use infernix_artifact::framing::{LEGACY_V2_MAGIC, PAYLOAD_ALIGNMENT};
use infernix_artifact::json_strict::parse_json;
use infernix_artifact::reader::ArtifactReader;
use infernix_artifact::schema::{ArtifactObject, parse_directory};
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_core::weight::{QType, QuantLayout};
use serde_json::{Map, json};

fn unique_tmp(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("infernix_art_{tag}_{ns}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_text_opts(bindings: &[(&str, &str)], uses: &[(&str, &str)]) -> ArtifactWriteOptions {
    let mut components = Map::new();
    components.insert(
        "text".into(),
        json!({
            "config": { "hidden_size": 128 },
            "resources": { "tok": "r.tok" }
        }),
    );
    let mut bmap = Map::new();
    for &(param, obj) in bindings {
        bmap.insert(param.into(), json!({ "object": obj }));
    }
    let uvec = uses
        .iter()
        .map(|&(p, i)| json!({ "parameter": p, "input": i, "activation_policy": "A16Only" }))
        .collect();
    ArtifactWriteOptions {
        components,
        bindings: bmap,
        uses: uvec,
        metadata: serde_json::from_str(r#"{"name":"unit-test"}"#).unwrap(),
        provenance: Map::new(),
        max_file_bytes: 32_000_000_000,
        artifact_id: None,
    }
}

#[test]
fn single_file_and_sharded_v3_roundtrip_across_shard_boundary() {
    let dir = unique_tmp("roundtrip");
    let path = dir.join("model.infernix");

    let tok_bytes = b"hello tokenizer json payload".to_vec();
    // 64 x 128 BF16 = 16,384 bytes -> with max_file_bytes = 12,288 bytes, must shard across multiple files.
    let w_bytes: Vec<u8> = (0..(64 * 128 * 2usize))
        .map(|i| ((i * 17 + 3) & 0xff) as u8)
        .collect();

    let specs = vec![
        ObjectWriteSpec::Resource {
            id: "r.tok".into(),
            bytes: tok_bytes.len() as u64,
        },
        ObjectWriteSpec::Tensor {
            id: "w.proj".into(),
            shape: vec![64, 128],
            format: QType::Bf16,
            layout: QuantLayout::Contiguous,
        },
    ];
    let mut opts = minimal_text_opts(&[("text/proj", "w.proj")], &[("text/proj", "text/hidden")]);
    opts.max_file_bytes = 12_288;

    let mut writer = ArtifactWriter::create(&path, &specs, opts).unwrap();
    assert!(
        writer.directory().files.len() >= 2,
        "expected sharded output across multiple part files"
    );
    writer.write_object("r.tok", &tok_bytes).unwrap();
    writer.write_object("w.proj", &w_bytes).unwrap();
    writer.finish().unwrap();

    let reader = ArtifactReader::open(&path).unwrap();
    assert!(reader.directory().files.len() >= 2);
    assert_eq!(reader.read_resource_bytes("r.tok").unwrap(), tok_bytes);

    let w_handle = reader.find("w.proj").unwrap();
    let w_obj = reader.directory().object(w_handle).unwrap();
    let segs = reader.segments(w_obj.offset(), w_obj.bytes()).unwrap();
    assert!(
        segs.len() >= 2,
        "expected w.proj to span >= 2 shard files (got {})",
        segs.len()
    );
    assert_eq!(reader.read_object(w_handle).unwrap(), w_bytes);
    let geom = reader.describe_tensor(w_handle).unwrap();
    assert_eq!(geom.bytes, w_bytes.len() as u64);

    // Corrupt part-0001 artifact_id -> lazy continuation validation must fail cleanly.
    let shard1 = reader.file_path(1).unwrap().to_path_buf();
    drop(reader);
    {
        let mut f = OpenOptions::new().write(true).open(&shard1).unwrap();
        f.seek(SeekFrom::Start(20)).unwrap();
        f.write_all(&[0xff, 0xff]).unwrap();
    }
    let reader2 = ArtifactReader::open(&path).unwrap();
    let err = reader2.read_object(w_handle).unwrap_err();
    assert!(err.to_string().contains("artifact_id"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn validate_reference_example_directories_and_all_tensor_geometries() {
    let ref_examples = PathBuf::from(
        "/home/davidjackson/.gemini/antigravity-cli/brain/afe9ea89-941e-4f18-8224-f9fbce404814/scratch/infernix-ref/docs/maintainer/examples",
    );
    for (file, entry_name) in [
        ("artifact-v3-text.json", "artifact-v3-text.ninfer"),
        (
            "artifact-v3-mixed-sharded.json",
            "artifact-v3-mixed-sharded.ninfer",
        ),
    ] {
        let raw = fs::read_to_string(ref_examples.join(file))
            .expect("reference example JSON must exist in ref repo");
        let val = parse_json(&raw, file).unwrap();
        let dir = parse_directory(&val, entry_name).unwrap();
        assert!(!dir.companion);
        for obj in &dir.objects {
            if let ArtifactObject::Tensor(t) = obj {
                let geom = describe_tensor(t).unwrap_or_else(|e| {
                    panic!("{file}: describe_tensor({}) failed: {e}", t.id);
                });
                assert_eq!(geom.bytes, t.bytes);
            }
        }
    }
}

#[test]
fn persistent_format_and_adversarial_schema_rejections() {
    // Non-persistent runtime formats rejected by format_name/parse_format_name.
    assert!(parse_format_name("bf16_p12").is_err());
    assert!(parse_format_name("ggml_q8_0").is_err());
    assert!(format_name(QType::Bf16P12).is_err());
    assert!(format_name(QType::GgmlQ8_0).is_err());
    assert_eq!(
        layout_name(QuantLayout::Contiguous).unwrap(),
        "contiguous_le_v1"
    );
    assert_eq!(
        parse_format_name("fp8_e4m3fn_g32_e8m0").unwrap(),
        QType::Fp8E4M3FnG32E8M0
    );

    // Duplicate JSON keys must fail strictly.
    assert!(matches!(
        parse_json(r#"{"a": 1, "a": 2}"#, "dup"),
        Err(ArtifactError::Duplicate { .. })
    ));

    // Malformed / adversarial directory payloads.
    let valid_base = json!({
        "components": { "text": { "config": {} } },
        "objects": [{ "id": "w", "kind": "tensor", "shape": [4, 4], "format": "bf16", "layout": "contiguous_le_v1", "offset": 0, "bytes": 32 }],
        "bindings": { "p": { "object": "w" } },
        "uses": [{ "parameter": "p", "input": "x" }],
        "files": [{ "path": null, "payload_bytes": 4096 }]
    });
    assert!(parse_directory(&valid_base, "m.infernix").is_ok());

    for bad_path in ["../escape.part", "/abs.part", "C:part", "m.infernix", "."] {
        let mut bad = valid_base.clone();
        bad["files"] = json!([
            { "path": null, "payload_bytes": 4096 },
            { "path": bad_path, "payload_bytes": 4096 }
        ]);
        assert!(
            parse_directory(&bad, "m.infernix").is_err(),
            "accepted forbidden sibling path {bad_path:?}"
        );
    }

    // Legacy v2 magic & truncated container rejections.
    let dir = unique_tmp("adversarial");
    let v2_path = dir.join("old_v2.ninfer");
    let mut v2_hdr = vec![0u8; PAYLOAD_ALIGNMENT as usize];
    v2_hdr[0..8].copy_from_slice(&LEGACY_V2_MAGIC);
    fs::write(&v2_path, &v2_hdr).unwrap();
    assert!(matches!(
        ArtifactReader::open(&v2_path),
        Err(ArtifactError::UnsupportedVersion(_))
    ));

    let short_path = dir.join("short.infernix");
    fs::write(&short_path, b"NINFER").unwrap();
    assert!(ArtifactReader::open(&short_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}
