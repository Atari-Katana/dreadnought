//! HuggingFace `tokenizer.json` pipeline validation, added-token splitting, and BPE merge loading.

use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value};

use crate::error::{TextError, TextResult};
use crate::tokenizer::{AddedToken, TokenizerPipeline};
use crate::tokenizer_bytes::{
    BpeMergeTable, INKLING_SPLIT_PATTERN, QWEN_SPLIT_PATTERN, unicode_str_to_bytes,
};

pub(crate) struct ParsedTokenizerTables {
    pub vocab_bytes: Vec<Vec<u8>>,
    pub special_flags: Vec<bool>,
    pub token_to_id: HashMap<String, i32>,
    pub bytes_to_id: HashMap<Vec<u8>, i32>,
    pub merges: BpeMergeTable,
    pub added_tokens: Vec<AddedToken>,
    pub added_by_content: BTreeMap<String, usize>,
}

pub(crate) fn parse_tokenizer_tables(
    root: &Value,
    model: &Map<String, Value>,
    pipeline: TokenizerPipeline,
) -> TextResult<ParsedTokenizerTables> {
    validate_pipeline(root, model, pipeline)?;

    let vocab_obj = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| TextError::InvalidTokenizer("model.vocab must be object".into()))?;

    let max_token_id = infernix_core::tuning::active_tuning().text.max_token_id;
    let mut max_id = -1i64;
    for (tok_str, id_val) in vocab_obj {
        let id = id_val.as_i64().ok_or_else(|| {
            TextError::InvalidTokenizer(format!("non-integer token id for '{tok_str}'"))
        })?;
        if !(0..=max_token_id).contains(&id) {
            return Err(TextError::InvalidTokenizer(format!(
                "token id {id} out of range [0, {max_token_id}]"
            )));
        }
        max_id = max_id.max(id);
    }

    let mut added_tokens = Vec::new();
    if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
        for item in arr {
            let obj = item.as_object().ok_or_else(|| {
                TextError::InvalidTokenizer("added_tokens element must be object".into())
            })?;
            let id_i64 = obj
                .get("id")
                .and_then(Value::as_i64)
                .ok_or_else(|| TextError::InvalidTokenizer("added_token missing id".into()))?;
            if !(0..=max_token_id).contains(&id_i64) {
                return Err(TextError::InvalidTokenizer(format!(
                    "added_token id {id_i64} out of range"
                )));
            }
            max_id = max_id.max(id_i64);
            let content = obj
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| TextError::InvalidTokenizer("added_token missing content".into()))?
                .to_owned();
            added_tokens.push(AddedToken {
                id: id_i64 as i32,
                content,
                single_word: obj
                    .get("single_word")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                lstrip: obj.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                rstrip: obj.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                normalized: obj
                    .get("normalized")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                special: obj.get("special").and_then(Value::as_bool).unwrap_or(false),
            });
        }
    }

    if max_id < 0 {
        return Err(TextError::InvalidTokenizer("empty vocabulary".into()));
    }
    let vocab_size = (max_id + 1) as usize;
    let mut vocab_bytes = vec![Vec::new(); vocab_size];
    let mut special_flags = vec![false; vocab_size];
    let mut token_to_id = HashMap::with_capacity(vocab_size);
    let mut bytes_to_id = HashMap::with_capacity(vocab_size);

    for (tok_str, id_val) in vocab_obj {
        let id = id_val.as_i64().unwrap() as i32;
        let decoded = unicode_str_to_bytes(tok_str)
            .map_err(|e| TextError::InvalidTokenizer(format!("vocab token '{tok_str}': {e}")))?;
        vocab_bytes[id as usize] = decoded.clone();
        token_to_id.insert(tok_str.clone(), id);
        bytes_to_id.insert(decoded, id);
    }

    let mut added_by_content = BTreeMap::new();
    for (idx, at) in added_tokens.iter().enumerate() {
        let uid = at.id as usize;
        if vocab_bytes[uid].is_empty() {
            vocab_bytes[uid] = at.content.as_bytes().to_vec();
        }
        if at.special {
            special_flags[uid] = true;
        }
        token_to_id.entry(at.content.clone()).or_insert(at.id);
        added_by_content.insert(at.content.clone(), idx);
    }

    let merges_arr = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| TextError::InvalidTokenizer("model.merges must be array".into()))?;
    let mut merges = BpeMergeTable::with_capacity(merges_arr.len());
    for (rank, entry) in merges_arr.iter().enumerate() {
        let (l_str, r_str) = match entry {
            Value::String(s) => s
                .split_once(' ')
                .ok_or_else(|| TextError::InvalidTokenizer(format!("malformed merge '{s}'")))?,
            Value::Array(pair) if pair.len() == 2 => {
                let a = pair[0].as_str().ok_or_else(|| {
                    TextError::InvalidTokenizer("merge tuple element not string".into())
                })?;
                let b = pair[1].as_str().ok_or_else(|| {
                    TextError::InvalidTokenizer("merge tuple element not string".into())
                })?;
                (a, b)
            }
            _ => return Err(TextError::InvalidTokenizer("invalid merge entry".into())),
        };
        let left = token_to_id.get(l_str).copied().ok_or_else(|| {
            TextError::InvalidTokenizer(format!("merge left '{l_str}' missing from vocab"))
        })?;
        let right = token_to_id.get(r_str).copied().ok_or_else(|| {
            TextError::InvalidTokenizer(format!("merge right '{r_str}' missing from vocab"))
        })?;
        let merged_str = format!("{l_str}{r_str}");
        let result = token_to_id.get(&merged_str).copied().ok_or_else(|| {
            TextError::InvalidTokenizer(format!("merge result '{merged_str}' missing from vocab"))
        })?;
        merges.insert(left, right, rank as i32, result);
    }

    Ok(ParsedTokenizerTables {
        vocab_bytes,
        special_flags,
        token_to_id,
        bytes_to_id,
        merges,
        added_tokens,
        added_by_content,
    })
}

pub(crate) enum Segment<'a> {
    Added(i32),
    Plain(&'a str),
}

pub(crate) fn split_added_tokens<'a>(
    text: &'a str,
    tokens: &[AddedToken],
    by_content: &BTreeMap<String, usize>,
) -> Vec<Segment<'a>> {
    let mut keys: Vec<(&str, usize)> = by_content
        .iter()
        .map(|(k, &idx)| (k.as_str(), idx))
        .filter(|(k, _)| !k.is_empty())
        .collect();
    keys.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(b.0)));

    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut plain_start = 0usize;
    while pos < text.len() {
        let rest = &text[pos..];
        let mut matched = None;
        for &(pat, idx) in &keys {
            if rest.starts_with(pat) {
                let at = &tokens[idx];
                if at.single_word {
                    let prev_ok = pos == 0
                        || text[..pos]
                            .chars()
                            .next_back()
                            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
                    let next_ok = pos + pat.len() == text.len()
                        || text[pos + pat.len()..]
                            .chars()
                            .next()
                            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
                    if !prev_ok || !next_ok {
                        continue;
                    }
                }
                matched = Some((pat.len(), at));
                break;
            }
        }
        if let Some((len, at)) = matched {
            let mut left_trim = pos;
            if at.lstrip {
                left_trim = text[plain_start..pos]
                    .trim_end_matches(char::is_whitespace)
                    .len()
                    + plain_start;
            }
            if left_trim > plain_start {
                out.push(Segment::Plain(&text[plain_start..left_trim]));
            }
            out.push(Segment::Added(at.id));
            pos += len;
            if at.rstrip {
                while pos < text.len()
                    && text[pos..].chars().next().is_some_and(char::is_whitespace)
                {
                    pos += text[pos..].chars().next().unwrap().len_utf8();
                }
            }
            plain_start = pos;
        } else {
            pos += rest.chars().next().map_or(1, char::len_utf8);
        }
    }
    if plain_start < text.len() {
        out.push(Segment::Plain(&text[plain_start..]));
    }
    out
}

fn validate_pipeline(
    root: &Value,
    model: &Map<String, Value>,
    pipeline: TokenizerPipeline,
) -> TextResult<()> {
    let qwen = pipeline == TokenizerPipeline::Qwen;
    let qwen_split = qwen || pipeline == TokenizerPipeline::Qwen4;
    let require = |ok: bool, field: &str| -> TextResult<()> {
        if !ok {
            return Err(TextError::InvalidTokenizer(format!(
                "tokenizer.json {field} unsupported for {} tokenizer",
                pipeline.name()
            )));
        }
        Ok(())
    };
    if let Some(norm) = root.get("normalizer") {
        let ok = if qwen {
            norm.get("type").and_then(Value::as_str) == Some("NFC")
        } else {
            norm.is_null()
        };
        require(ok, "normalizer")?;
    }
    let expected_pat = if qwen_split {
        QWEN_SPLIT_PATTERN
    } else {
        INKLING_SPLIT_PATTERN
    };
    if let Some(pre) = root.get("pre_tokenizer") {
        let arr = pre.get("pretokenizers").and_then(Value::as_array);
        let ok = pre.get("type").and_then(Value::as_str) == Some("Sequence")
            && arr.is_some_and(|a| {
                a.len() == 2
                    && a[0].get("type").and_then(Value::as_str) == Some("Split")
                    && a[0]
                        .get("pattern")
                        .and_then(|p| p.get("Regex"))
                        .and_then(Value::as_str)
                        == Some(expected_pat)
                    && a[1].get("type").and_then(Value::as_str) == Some("ByteLevel")
            });
        require(ok, "pre_tokenizer")?;
    }
    if let Some(dec) = root.get("decoder") {
        require(
            dec.get("type").and_then(Value::as_str) == Some("ByteLevel"),
            "decoder",
        )?;
    }
    if model
        .get("byte_fallback")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(TextError::InvalidTokenizer(
            "model.byte_fallback=true is not supported".into(),
        ));
    }
    let ignore_merges = model
        .get("ignore_merges")
        .and_then(Value::as_bool)
        .unwrap_or(!qwen);
    require(ignore_merges != qwen, "model.ignore_merges")?;
    Ok(())
}
