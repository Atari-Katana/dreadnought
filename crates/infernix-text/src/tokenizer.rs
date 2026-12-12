//! Byte-level BPE tokenizer supporting Qwen (NFC), Qwen4 (`ignore_merges`),
//! and Inkling (o200k split + `ignore_merges`), plus streaming UTF-8 decoding.

use std::collections::{BTreeMap, HashMap, HashSet};

use fancy_regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::error::{TextError, TextResult};
use crate::tokenizer_bytes::{
    BpeMergeTable, INKLING_SPLIT_PATTERN, QWEN_SPLIT_PATTERN, bytes_to_unicode_string,
};
use crate::tokenizer_parse::{Segment, parse_tokenizer_tables, split_added_tokens};

/// Supported tokenizer pipelines (`src/text/tokenizer.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenizerPipeline {
    Qwen,
    Qwen4,
    Inkling,
}

impl TokenizerPipeline {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Qwen => "Qwen",
            Self::Qwen4 => "Qwen4",
            Self::Inkling => "Inkling",
        }
    }
}

/// Detects whether a Qwen-family `tokenizer.json` uses `Qwen` or `Qwen4` (`ignore_merges = true`).
pub fn qwen_tokenizer_pipeline(tokenizer_json: &str) -> TextResult<TokenizerPipeline> {
    let root: Value = serde_json::from_str(tokenizer_json)
        .map_err(|e| TextError::InvalidTokenizer(format!("malformed tokenizer.json: {e}")))?;
    let ignore_merges = root
        .get("model")
        .and_then(|m| m.get("ignore_merges"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(if ignore_merges {
        TokenizerPipeline::Qwen4
    } else {
        TokenizerPipeline::Qwen
    })
}

/// Options controlling `Tokenizer::encode`.
#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub parse_added_tokens: bool,
    pub max_tokens: usize,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            parse_added_tokens: true,
            max_tokens: usize::MAX,
        }
    }
}

/// Options controlling `Tokenizer::decode`.
#[derive(Debug, Clone, Default)]
pub struct DecodeOptions {
    pub skip_special_tokens: bool,
    pub stop_token_ids: Vec<i32>,
}

/// Added special or non-special literal token registered in `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    pub id: i32,
    pub content: String,
    pub single_word: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
    pub special: bool,
}

/// Byte-level BPE tokenizer matching HuggingFace `tokenizers` semantics for Qwen/Inkling.
pub struct Tokenizer {
    pipeline: TokenizerPipeline,
    ignore_merges: bool,
    vocab_bytes: Vec<Vec<u8>>,
    special_flags: Vec<bool>,
    token_to_id: HashMap<String, i32>,
    bytes_to_id: HashMap<Vec<u8>, i32>,
    byte_to_id: [Option<i32>; 256],
    merges: BpeMergeTable,
    added_tokens: Vec<AddedToken>,
    added_by_content: BTreeMap<String, usize>,
    split_regex: Regex,
}

impl Tokenizer {
    /// Loads and validates a HuggingFace `tokenizer.json` against `pipeline`.
    pub fn from_json(tokenizer_json: &str, pipeline: TokenizerPipeline) -> TextResult<Self> {
        let root: Value = serde_json::from_str(tokenizer_json)
            .map_err(|e| TextError::InvalidTokenizer(format!("malformed tokenizer.json: {e}")))?;
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                TextError::InvalidTokenizer("tokenizer.json missing model object".into())
            })?;
        let parsed = parse_tokenizer_tables(&root, model, pipeline)?;

        let pat = match pipeline {
            TokenizerPipeline::Qwen | TokenizerPipeline::Qwen4 => QWEN_SPLIT_PATTERN,
            TokenizerPipeline::Inkling => INKLING_SPLIT_PATTERN,
        };
        let split_regex = Regex::new(pat)
            .map_err(|e| TextError::InvalidTokenizer(format!("split regex compile error: {e}")))?;

        let mut byte_to_id = [None; 256];
        for b in 0u8..=255 {
            byte_to_id[b as usize] = parsed.bytes_to_id.get(&[b][..]).copied();
        }

        Ok(Self {
            pipeline,
            ignore_merges: pipeline != TokenizerPipeline::Qwen,
            vocab_bytes: parsed.vocab_bytes,
            special_flags: parsed.special_flags,
            token_to_id: parsed.token_to_id,
            bytes_to_id: parsed.bytes_to_id,
            byte_to_id,
            merges: parsed.merges,
            added_tokens: parsed.added_tokens,
            added_by_content: parsed.added_by_content,
            split_regex,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    pub fn is_special(&self, id: i32) -> bool {
        usize::try_from(id)
            .ok()
            .and_then(|u| self.special_flags.get(u).copied())
            .unwrap_or(false)
    }

    /// Raw UTF-8 / byte piece emitted by ordinary or added token `id`.
    pub fn token_bytes(&self, id: i32) -> Option<&[u8]> {
        usize::try_from(id)
            .ok()
            .and_then(|u| self.vocab_bytes.get(u))
            .filter(|b| !b.is_empty())
            .map(Vec::as_slice)
    }

    pub fn token_to_id(&self, piece_or_added: &str) -> Option<i32> {
        self.token_to_id.get(piece_or_added).copied()
    }

    /// Encodes `text` into token IDs honoring `added_tokens`, NFC (`Qwen`), regex pre-tokenization, and BPE merges.
    pub fn encode(&self, text: &str, opts: &EncodeOptions) -> TextResult<Vec<i32>> {
        let mut out = Vec::new();
        if text.is_empty() {
            return Ok(out);
        }
        let segments = if opts.parse_added_tokens && !self.added_tokens.is_empty() {
            split_added_tokens(text, &self.added_tokens, &self.added_by_content)
        } else {
            vec![Segment::Plain(text)]
        };

        let mut work = Vec::with_capacity(64);
        for seg in segments {
            match seg {
                Segment::Added(id) => {
                    if out.len() >= opts.max_tokens {
                        return Err(TextError::LimitExceeded(
                            "encode max_tokens exceeded".into(),
                        ));
                    }
                    out.push(id);
                }
                Segment::Plain(chunk) => {
                    let norm_owned: String;
                    let src = if self.pipeline == TokenizerPipeline::Qwen && !chunk.is_ascii() {
                        norm_owned = chunk.nfc().collect();
                        norm_owned.as_str()
                    } else {
                        chunk
                    };
                    for m_res in self.split_regex.find_iter(src) {
                        let m = m_res.map_err(|e| {
                            TextError::InvalidTokenizer(format!("regex match error: {e}"))
                        })?;
                        self.encode_bpe_piece(
                            m.as_str().as_bytes(),
                            &mut out,
                            opts.max_tokens,
                            &mut work,
                        )?;
                    }
                }
            }
        }
        Ok(out)
    }

    fn encode_bpe_piece(
        &self,
        raw: &[u8],
        out: &mut Vec<i32>,
        max_tokens: usize,
        work: &mut Vec<i32>,
    ) -> TextResult<()> {
        if raw.is_empty() {
            return Ok(());
        }
        if self.ignore_merges
            && let Some(&whole_id) = self.bytes_to_id.get(raw)
        {
            if out.len() >= max_tokens {
                return Err(TextError::LimitExceeded(
                    "encode max_tokens exceeded".into(),
                ));
            }
            out.push(whole_id);
            return Ok(());
        }

        work.clear();
        for &b in raw {
            let id = self.byte_to_id[b as usize].ok_or_else(|| {
                let single = [b];
                TextError::InvalidTokenizer(format!(
                    "byte 0x{b:02X} ('{}') missing from ByteLevel vocab",
                    bytes_to_unicode_string(&single)
                ))
            })?;
            work.push(id);
        }

        while work.len() >= 2 {
            let mut best: Option<(usize, i32, i32)> = None;
            for i in 0..(work.len() - 1) {
                if let Some((rank, merged)) = self.merges.find(work[i], work[i + 1])
                    && best.is_none_or(|(_, br, _)| rank < br)
                {
                    best = Some((i, rank, merged));
                }
            }
            let Some((idx, _, merged)) = best else {
                break;
            };
            let left_orig = work[idx];
            let right_orig = work[idx + 1];
            let mut write = 0usize;
            let mut read = 0usize;
            let len = work.len();
            while read < len {
                if read + 1 < len && work[read] == left_orig && work[read + 1] == right_orig {
                    work[write] = merged;
                    write += 1;
                    read += 2;
                } else {
                    work[write] = work[read];
                    write += 1;
                    read += 1;
                }
            }
            work.truncate(write);
        }

        if out.len() + work.len() > max_tokens {
            return Err(TextError::LimitExceeded(
                "encode max_tokens exceeded".into(),
            ));
        }
        out.extend_from_slice(work);
        Ok(())
    }

    /// Decodes token IDs to UTF-8 text (lossy on invalid byte spans).
    pub fn decode(&self, ids: &[i32], opts: &DecodeOptions) -> TextResult<String> {
        let stop_set: HashSet<i32> = opts.stop_token_ids.iter().copied().collect();
        let mut bytes = Vec::new();
        for &id in ids {
            if stop_set.contains(&id) {
                break;
            }
            if opts.skip_special_tokens && self.is_special(id) {
                continue;
            }
            let piece = self.token_bytes(id).ok_or_else(|| {
                TextError::InvalidTokenizer(format!("decode encountered unknown token id {id}"))
            })?;
            bytes.extend_from_slice(piece);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Incremental UTF-8 decoder holding incomplete multi-byte trailing sequences across token emissions.
#[derive(Debug, Default)]
pub struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    /// Pushes raw token bytes and returns all newly completed valid UTF-8 characters.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        let s =
                            std::str::from_utf8(&self.pending[..valid_len]).expect("valid utf8");
                        out.push_str(s);
                        self.pending.drain(..valid_len);
                    }
                    if let Some(bad_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flushes any trailing incomplete UTF-8 sequence with U+FFFD at end-of-stream.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
