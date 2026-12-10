//! Hugging Face tokenizer, config, chat template, generation config, and
//! vision preprocessor resource normalizer and bundler for `.infernix` v3.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use infernix_text::tokenizer_bytes::QWEN_SPLIT_PATTERN;
use serde_json::{Map, Value, json};

const QWEN_TEXT_MARKERS: [&str; 6] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

pub struct BundledResources {
    pub text_refs: Map<String, Value>,
    pub vision_refs: Map<String, Value>,
    pub objects: Vec<(String, Vec<u8>)>,
    pub token_count: Option<usize>,
    pub special_token_ids: Vec<i64>,
}

fn read_json_obj(path: &Path) -> Result<Map<String, Value>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed reading '{}': {e}", path.display()))?;
    if text.is_empty() {
        return Err(format!("'{}': resource is empty", path.display()));
    }
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| format!("'{}': invalid JSON: {e}", path.display()))?;
    val.as_object()
        .cloned()
        .ok_or_else(|| format!("'{}': expected JSON object", path.display()))
}

fn dump_json(obj: &Map<String, Value>) -> Result<Vec<u8>, String> {
    let mut bytes = serde_json::to_vec(&Value::Object(obj.clone()))
        .map_err(|e| format!("JSON serialization failed: {e}"))?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn normalize_qwen_split(tok: &mut Map<String, Value>) {
    let Some(pre) = tok.get_mut("pre_tokenizer").and_then(Value::as_object_mut) else {
        return;
    };
    if pre.get("type").and_then(Value::as_str) != Some("Sequence") {
        return;
    }
    let Some(parts) = pre.get_mut("pretokenizers").and_then(Value::as_array_mut) else {
        return;
    };
    if parts.len() != 2 {
        return;
    }
    let Some(split) = parts[0].as_object_mut() else {
        return;
    };
    if split.get("type").and_then(Value::as_str) != Some("Split") {
        return;
    }
    if let Some(pat) = split.get_mut("pattern").and_then(Value::as_object_mut)
        && pat.get("Regex").and_then(Value::as_str) != Some(QWEN_SPLIT_PATTERN)
    {
        pat.insert("Regex".into(), Value::String(QWEN_SPLIT_PATTERN.into()));
        split.insert("behavior".into(), Value::String("Isolated".into()));
        split.insert("invert".into(), Value::Bool(false));
    }
}

fn normalize_added_decoder(tok: &Map<String, Value>, cfg: &mut Map<String, Value>) {
    if cfg
        .get("added_tokens_decoder")
        .is_some_and(Value::is_object)
    {
        return;
    }
    let mut decoder = Map::new();
    if let Some(arr) = tok.get("added_tokens").and_then(Value::as_array) {
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let Some(id) = obj.get("id").and_then(Value::as_i64) else {
                continue;
            };
            let Some(content) = obj.get("content").and_then(Value::as_str) else {
                continue;
            };
            let flag = |k: &str| obj.get(k).and_then(Value::as_bool).unwrap_or(false);
            decoder.insert(
                id.to_string(),
                json!({
                    "content": content, "single_word": flag("single_word"),
                    "lstrip": flag("lstrip"), "rstrip": flag("rstrip"),
                    "normalized": flag("normalized"), "special": flag("special"),
                }),
            );
        }
    }
    cfg.insert("added_tokens_decoder".into(), Value::Object(decoder));
}

fn normalize_text_markers(tok: &mut Map<String, Value>, cfg: &mut Map<String, Value>) {
    if let Some(arr) = tok.get_mut("added_tokens").and_then(Value::as_array_mut) {
        for item in arr {
            if let Some(obj) = item.as_object_mut()
                && obj
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| QWEN_TEXT_MARKERS.contains(&c))
            {
                obj.insert("special".into(), Value::Bool(false));
            }
        }
    }
    if let Some(dec) = cfg
        .get_mut("added_tokens_decoder")
        .and_then(Value::as_object_mut)
    {
        for item in dec.values_mut() {
            if let Some(obj) = item.as_object_mut()
                && obj
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| QWEN_TEXT_MARKERS.contains(&c))
            {
                obj.insert("special".into(), Value::Bool(false));
            }
        }
    }
}

fn validate_token_domain(
    tok: &Map<String, Value>,
    cfg: &Map<String, Value>,
    vocab_size: u32,
) -> Result<(usize, Vec<i64>), String> {
    let mut ids: BTreeMap<i64, String> = BTreeMap::new();
    let mut special: BTreeMap<i64, bool> = BTreeMap::new();
    let mut add = |id: i64, content: &str| -> Result<(), String> {
        if id < 0 || id >= i64::from(vocab_size) {
            return Err(format!("tokenizer id {id} out of range [0, {vocab_size})"));
        }
        if let Some(prev) = ids.get(&id)
            && prev != content
        {
            return Err(format!("tokenizer resources disagree on token {id}"));
        }
        ids.insert(id, content.to_owned());
        Ok(())
    };
    let vocab = tok
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .ok_or("tokenizer.json model.vocab must be an object")?;
    for (token, id_val) in vocab {
        let id = id_val
            .as_i64()
            .ok_or("tokenizer vocab id must be integer")?;
        add(id, token)?;
    }
    if let Some(arr) = tok.get("added_tokens").and_then(Value::as_array) {
        for item in arr {
            let id = item
                .get("id")
                .and_then(Value::as_i64)
                .ok_or("added_token missing id")?;
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .ok_or("added_token missing content")?;
            let sp = item
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            add(id, content)?;
            if special.insert(id, sp).is_some_and(|prev| prev != sp) {
                return Err(format!("token {id} special flag conflict"));
            }
        }
    }
    if let Some(dec) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
        for (raw_id, item) in dec {
            let id: i64 = raw_id
                .parse()
                .map_err(|_| format!("bad added_tokens_decoder key '{raw_id}'"))?;
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .ok_or("decoder entry missing content")?;
            let sp = item
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            add(id, content)?;
            if special.insert(id, sp).is_some_and(|prev| prev != sp) {
                return Err(format!("token {id} special flag conflict"));
            }
        }
    }
    let max_id = ids
        .keys()
        .next_back()
        .copied()
        .ok_or("empty tokenizer vocabulary")?;
    if ids.len() != (max_id + 1) as usize {
        return Err("tokenizer requires a contiguous public token ID domain".into());
    }
    let sp_ids: BTreeSet<i64> = special
        .into_iter()
        .filter_map(|(k, v)| v.then_some(k))
        .collect();
    Ok((ids.len(), sp_ids.into_iter().collect()))
}

pub fn bundle_hf_resources(
    input_dir: &Path,
    vocab_size: u32,
    vision_json: Option<&Map<String, Value>>,
) -> Result<BundledResources, String> {
    let mut res = BundledResources {
        text_refs: Map::new(),
        vision_refs: Map::new(),
        objects: Vec::new(),
        token_count: None,
        special_token_ids: Vec::new(),
    };
    let mut push = |refs: &mut Map<String, Value>, comp: &str, role: &str, bytes: Vec<u8>| {
        let oid = format!("resource/{comp}/{role}");
        refs.insert(role.into(), Value::String(oid.clone()));
        res.objects.push((oid, bytes));
    };

    let tok_path = input_dir.join("tokenizer.json");
    if tok_path.is_file() {
        let mut tok = read_json_obj(&tok_path)?;
        normalize_qwen_split(&mut tok);
        let cfg_path = input_dir.join("tokenizer_config.json");
        let mut cfg = if cfg_path.is_file() {
            read_json_obj(&cfg_path)?
        } else {
            Map::new()
        };
        normalize_added_decoder(&tok, &mut cfg);
        normalize_text_markers(&mut tok, &mut cfg);
        cfg.insert("add_bos_token".into(), Value::Bool(false));
        cfg.insert("add_prefix_space".into(), Value::Bool(false));
        cfg.insert("pad_token".into(), Value::String("<|endoftext|>".into()));

        let tmpl_path = input_dir.join("chat_template.jinja");
        if tmpl_path.is_file() {
            let bytes = fs::read(&tmpl_path)
                .map_err(|e| format!("failed reading chat_template.jinja: {e}"))?;
            if !bytes.is_empty() {
                std::str::from_utf8(&bytes).map_err(|_| "chat_template.jinja must be UTF-8")?;
                push(&mut res.text_refs, "text", "chat_template.jinja", bytes);
            }
        } else if let Some(embedded) = cfg
            .get("chat_template")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            push(
                &mut res.text_refs,
                "text",
                "chat_template.jinja",
                embedded.as_bytes().to_vec(),
            );
        }
        cfg.remove("chat_template");
        cfg.remove("chat_template.jinja");

        let (cnt, sp) = validate_token_domain(&tok, &cfg, vocab_size)?;
        res.token_count = Some(cnt);
        res.special_token_ids = sp;
        push(
            &mut res.text_refs,
            "text",
            "tokenizer.json",
            dump_json(&tok)?,
        );
        push(
            &mut res.text_refs,
            "text",
            "tokenizer_config.json",
            dump_json(&cfg)?,
        );
    }

    let gen_path = input_dir.join("generation_config.json");
    if gen_path.is_file() {
        let g = read_json_obj(&gen_path)?;
        push(
            &mut res.text_refs,
            "text",
            "generation_config.json",
            dump_json(&g)?,
        );
    }
    if let Some(vc) = vision_json {
        for role in ["preprocessor_config.json", "video_preprocessor_config.json"] {
            let vp = input_dir.join(role);
            if vp.is_file() {
                let obj = read_json_obj(&vp)?;
                for (field, cfg_field) in [
                    ("patch_size", "patch_size"),
                    ("temporal_patch_size", "temporal_patch_size"),
                    ("merge_size", "spatial_merge_size"),
                ] {
                    if obj.get(field).and_then(Value::as_u64)
                        != vc.get(cfg_field).and_then(Value::as_u64)
                    {
                        return Err(format!(
                            "{role}: '{field}' differs from vision_config.{cfg_field}"
                        ));
                    }
                }
                push(&mut res.vision_refs, "vision", role, dump_json(&obj)?);
            }
        }
    }
    Ok(res)
}
