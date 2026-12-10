//! `convert-safetensors` (raw Hugging Face + passthrough) and `gen-config` commands.

use std::fs;
use std::path::Path;

use infernix_artifact::safetensors::SafetensorsFile;
use infernix_artifact::writer::{ArtifactWriteOptions, ArtifactWriter, ObjectWriteSpec};
use infernix_product::logging::format_pretty_bytes;
use infernix_runtime::engine::Engine;
use infernix_runtime::types::{EngineOptions, KvCapacityPolicy};
use serde_json::{Map, Value, json};

use crate::hf_config::{DetectedConfig, NormalizedQwen35, detect_and_normalize_config};
use crate::hf_packing::stream_fused_parents;
use crate::hf_resources::bundle_hf_resources;
use crate::hf_tensors::{TensorInventory, TensorOp, plan_qwen3_5_tensors};
use crate::quantize::{
    TargetDType, convert_tensor, convert_tensor_planned, encode_f32_as_bf16_checked,
    plan_tensor_spec,
};

pub fn cmd_convert_safetensors(
    input_dir: &Path,
    output: &Path,
    shard_mib: Option<u64>,
    target: TargetDType,
) -> Result<(), String> {
    let max_file_bytes = match shard_mib {
        Some(0) => return Err("--shard-mib must be > 0".into()),
        Some(mib) => Some(
            mib.checked_mul(1u64 << 20)
                .ok_or("--shard-mib overflows u64")?,
        ),
        None => None,
    };

    let cfg_path = input_dir.join("config.json");
    let cfg_raw = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("failed to read '{}': {e}", cfg_path.display()))?;
    let cfg: Value = serde_json::from_str(&cfg_raw)
        .map_err(|e| format!("invalid '{}': {e}", cfg_path.display()))?;

    let inv = TensorInventory::scan(input_dir)?;
    match detect_and_normalize_config(&cfg, inv.has_vision())? {
        DetectedConfig::Passthrough(raw_cfg) => {
            convert_passthrough(input_dir, output, max_file_bytes, target, &inv, &raw_cfg)
        }
        DetectedConfig::Qwen3_5(norm) => {
            convert_qwen3_5(input_dir, output, max_file_bytes, target, &inv, &norm)
        }
    }
}

fn convert_passthrough(
    input_dir: &Path,
    output: &Path,
    max_file_bytes: Option<u64>,
    target: TargetDType,
    inv: &TensorInventory,
    cfg: &Value,
) -> Result<(), String> {
    let mut specs = Vec::new();
    let mut bindings = Map::new();
    let mut tensor_count = 0usize;
    for st_path in &inv.st_paths {
        let sf = SafetensorsFile::open(st_path)
            .map_err(|e| format!("failed reading '{}': {e}", st_path.display()))?;
        for (name, t) in sf.tensors() {
            let (qtype, layout) = plan_tensor_spec(name, t, target)?;
            specs.push(ObjectWriteSpec::Tensor {
                id: name.clone(),
                shape: t.shape.clone(),
                format: qtype,
                layout,
            });
            bindings.insert(name.clone(), json!({ "object": name }));
            tensor_count += 1;
        }
    }

    let tok_path = input_dir.join("tokenizer.json");
    let has_tok = tok_path.is_file();
    if has_tok {
        let tok_len = fs::metadata(&tok_path)
            .map_err(|e| format!("failed reading '{}': {e}", tok_path.display()))?
            .len();
        specs.push(ObjectWriteSpec::Resource {
            id: "text/tokenizer.json".into(),
            bytes: tok_len,
        });
    }

    let mut components = Map::new();
    components.insert("text".into(), json!({ "config": cfg }));
    let mut opts = ArtifactWriteOptions {
        components,
        bindings,
        ..ArtifactWriteOptions::default()
    };
    if let Some(bytes) = max_file_bytes {
        opts.max_file_bytes = bytes;
    }

    let mut writer = ArtifactWriter::create(output, &specs, opts)
        .map_err(|e| format!("ArtifactWriter::create failed: {e}"))?;
    for st_path in &inv.st_paths {
        let sf = SafetensorsFile::open(st_path)
            .map_err(|e| format!("failed reading '{}': {e}", st_path.display()))?;
        for (name, t) in sf.tensors() {
            let (_, _, raw) = convert_tensor(&sf, name, t, target)?;
            writer
                .write_object(name, &raw)
                .map_err(|e| format!("write_object '{name}' failed: {e}"))?;
        }
    }
    if has_tok {
        let tok_bytes = fs::read(&tok_path)
            .map_err(|e| format!("failed reading '{}': {e}", tok_path.display()))?;
        writer
            .write_object("text/tokenizer.json", &tok_bytes)
            .map_err(|e| format!("write_object 'text/tokenizer.json' failed: {e}"))?;
    }
    writer
        .finish()
        .map_err(|e| format!("ArtifactWriter::finish failed: {e}"))?;
    println!(
        "converted {tensor_count} tensors from {} -> {}",
        input_dir.display(),
        output.display()
    );
    Ok(())
}

fn convert_qwen3_5(
    input_dir: &Path,
    output: &Path,
    max_file_bytes: Option<u64>,
    target: TargetDType,
    inv: &TensorInventory,
    norm: &NormalizedQwen35,
) -> Result<(), String> {
    let mut planned = plan_qwen3_5_tensors(norm, inv, target)?;
    let tensor_count = planned.specs.len();
    let res = bundle_hf_resources(input_dir, norm.dim("vocab_size"), norm.vision_json.as_ref())?;
    for (oid, bytes) in &res.objects {
        planned.specs.push(ObjectWriteSpec::Resource {
            id: oid.clone(),
            bytes: bytes.len() as u64,
        });
    }

    let mut text_rec = Map::new();
    text_rec.insert("config".into(), Value::Object(norm.text_json.clone()));
    if !res.text_refs.is_empty() {
        text_rec.insert("resources".into(), Value::Object(res.text_refs.clone()));
    }
    let mut components = Map::new();
    components.insert("text".into(), Value::Object(text_rec));
    if let Some(v_cfg) = &norm.vision_json {
        let mut vis_rec = Map::new();
        vis_rec.insert("config".into(), Value::Object(v_cfg.clone()));
        vis_rec.insert("target".into(), Value::String("text".into()));
        if !res.vision_refs.is_empty() {
            vis_rec.insert("resources".into(), Value::Object(res.vision_refs.clone()));
        }
        components.insert("vision".into(), Value::Object(vis_rec));
    }

    let mut metadata = Map::new();
    if let Some(cnt) = res.token_count {
        metadata.insert("token_count".into(), json!(cnt));
        metadata.insert("special_token_ids".into(), json!(res.special_token_ids));
    }
    let mut provenance = Map::new();
    provenance.insert(
        "source_format".into(),
        json!(if inv.has_canonical() {
            "infernix_normalized"
        } else {
            "huggingface"
        }),
    );
    let mut opts = ArtifactWriteOptions {
        components,
        bindings: planned.bindings,
        uses: planned.uses,
        metadata,
        provenance,
        ..ArtifactWriteOptions::default()
    };
    if let Some(bytes) = max_file_bytes {
        opts.max_file_bytes = bytes;
    }

    let mut writer = ArtifactWriter::create(output, &planned.specs, opts)
        .map_err(|e| format!("ArtifactWriter::create failed: {e}"))?;
    stream_tensor_ops(inv, &planned.ops_by_shard, &mut writer)?;
    stream_fused_parents(inv, &planned.fused_ops, &mut writer)?;
    for (oid, bytes) in &res.objects {
        writer
            .write_object(oid, bytes)
            .map_err(|e| format!("write_object '{oid}' failed: {e}"))?;
    }
    writer
        .finish()
        .map_err(|e| format!("ArtifactWriter::finish failed: {e}"))?;

    println!(
        "converted {tensor_count} tensors + {} resources from {} -> {}",
        res.objects.len(),
        input_dir.display(),
        output.display()
    );
    Ok(())
}

fn stream_tensor_ops(
    inv: &TensorInventory,
    ops: &[Vec<TensorOp>],
    w: &mut ArtifactWriter,
) -> Result<(), String> {
    for (idx, st_path) in inv.st_paths.iter().enumerate() {
        if ops[idx].is_empty() {
            continue;
        }
        let sf = SafetensorsFile::open(st_path).map_err(|e| e.to_string())?;
        for op in &ops[idx] {
            match op {
                TensorOp::Direct {
                    src,
                    dst,
                    shape,
                    qtype,
                    layout,
                } => {
                    let mut t = sf.tensor(src).map_err(|e| e.to_string())?.clone();
                    t.shape = shape.clone();
                    let raw = convert_tensor_planned(&sf, src, dst, &t, *qtype, *layout)?;
                    w.write_object(dst, &raw).map_err(|e| e.to_string())?;
                }
                TensorOp::Conv1d(src, dst, taps, ch) => {
                    let vals = sf.read_f32(src).map_err(|e| e.to_string())?;
                    let mut reordered = Vec::with_capacity(taps * ch);
                    for ti in 0..*taps {
                        for c in 0..*ch {
                            reordered.push(vals[c * taps + ti]);
                        }
                    }
                    let raw = encode_f32_as_bf16_checked(dst, &reordered)?;
                    w.write_object(dst, &raw).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    Ok(())
}

pub fn cmd_gen_config(artifact: &Path, out_path: &Path, device: i32) -> Result<(), String> {
    let opts = EngineOptions {
        artifact_path: artifact.to_path_buf(),
        device_ordinal: device,
        kv_capacity: KvCapacityPolicy::automatic(),
        ..EngineOptions::default()
    };
    let plan = Engine::plan(artifact, &opts).map_err(|e| format!("Engine::plan failed: {e}"))?;
    let kv_tokens = plan.vram.kv_tokens.max(256);
    let arch = plan.arch.as_deref().unwrap_or("unknown");

    let toml_text = format!(
        "# Generated by infernix-tools gen-config\n\
         # GPU: {} (total {}), arch: {arch}, fits={}\n\
         model = {:?}\ndevice = {device}\nkv_dtype = \"fp8\"\n\
         kv_capacity = {kv_tokens}\nmax_context = {kv_tokens}\nlogits_dtype = \"fp32\"\n\n\
         [cli]\nmax_new = 256\n\n[serve]\nhost = \"127.0.0.1\"\nport = 1337\nmax_concurrency = 2\n",
        plan.gpu.name,
        format_pretty_bytes(plan.gpu.total_bytes),
        plan.fits,
        artifact.to_string_lossy()
    );
    fs::write(out_path, &toml_text)
        .map_err(|e| format!("failed writing '{}': {e}", out_path.display()))?;
    println!(
        "wrote config -> {} (GPU={}, kv_tokens={kv_tokens}, fits={})",
        out_path.display(),
        plan.gpu.name,
        plan.fits
    );
    Ok(())
}
