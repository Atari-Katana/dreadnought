use crate::error::{DreadnoughtError, Result};
use crate::weights::{MappedWeights, MetadataValue};
use ahash::AHashMap;
use std::sync::Arc;

/// Canonical tokenizer interface shared across `dreadnought-core`, `dreadnought-sched`,
/// `dreadnought-warden`, `dreadnought-server`, and `dreadnought-ipc-client`.
pub trait TokenizerCodec: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, tokens: &[u32]) -> String;
    fn vocab_size(&self) -> usize;

    /// Appends raw unvalidated token bytes into `out` WITHOUT `from_utf8_lossy` replacement.
    /// Required so `IncrementalUtf8Decoder` can stitch split multi-byte codepoints across chunks.
    fn decode_to_bytes(&self, tokens: &[u32], skip_special: bool, out: &mut Vec<u8>) {
        let _ = skip_special;
        out.extend_from_slice(self.decode(tokens).as_bytes());
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerModelKind {
    /// GPT-2 / Llama-3 / Qwen-2.5 byte-level BPE (`Ġ` = space, `Ċ` = newline).
    Gpt2ByteBpe,
    /// Llama-1 / Llama-2 / Mistral SentencePiece (`▁` = space, `<0xXX>` byte fallback).
    SentencePieceBpe,
}

/// Zero-Python embedded GGUF tokenizer supporting both `gpt2` (Llama-3 / Qwen-2.5) and `llama` SentencePiece.
pub struct GgufTokenizer {
    kind: TokenizerModelKind,
    token_to_id: AHashMap<String, u32>,
    /// Pair `(left_id, right_id) -> (merge_rank, merged_id)` where lower `merge_rank` wins first.
    merge_ranks: AHashMap<(u32, u32), (u32, u32)>,
    /// Sorted descending by byte length so `<|endoftext|>` matches before `<|end|>`.
    special_tokens: Vec<(String, u32)>,
    /// 256-bit mask of leading bytes of `special_tokens` for fast-skipping ordinary text.
    special_first_bytes: [u64; 4],
    /// Pre-decoded raw byte pool indexed by `decoded_spans[token_id]`.
    decoded_bytes: Vec<u8>,
    /// Per-token `(offset, len)` span into `decoded_bytes`.
    decoded_spans: Vec<(u32, u16)>,
    /// Per-token flag indicating whether the token is a special/control token.
    is_special: Box<[bool]>,
    byte_to_gpt2_char: [char; 256],
    gpt2_char_to_byte: AHashMap<char, u8>,
    byte_fallback_ids: [Option<u32>; 256],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos_token: bool,
}

impl GgufTokenizer {
    /// Parses `tokenizer.ggml.*` arrays directly from a memory-mapped GGUF archive.
    pub fn from_gguf(mapped: &MappedWeights) -> Result<Self> {
        let meta = mapped.metadata();
        let model_str = match meta.get("tokenizer.ggml.model") {
            Some(MetadataValue::String(s)) => s.as_str(),
            _ => "gpt2",
        };
        let kind = match model_str {
            "llama" => TokenizerModelKind::SentencePieceBpe,
            _ => TokenizerModelKind::Gpt2ByteBpe,
        };
        let id_to_token = match meta.get("tokenizer.ggml.tokens") {
            Some(MetadataValue::StringArray(v)) if !v.is_empty() => v.as_slice(),
            _ => {
                return Err(DreadnoughtError::WeightFormat {
                    format: "GGUF Tokenizer",
                    reason: "missing or empty `tokenizer.ggml.tokens` string array".into(),
                })
            }
        };
        let token_types: Option<&[i32]> = match meta.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Int32Array(v)) => Some(v.as_slice()),
            _ => None,
        };
        let scores: Option<&[f32]> = match meta.get("tokenizer.ggml.scores") {
            Some(MetadataValue::Float32Array(v)) => Some(v.as_slice()),
            _ => None,
        };

        let vocab_len = id_to_token.len();
        let mut token_to_id = AHashMap::with_capacity(vocab_len);
        let mut special_tokens = Vec::new();
        let mut is_special = vec![false; vocab_len].into_boxed_slice();
        let mut byte_fallback_ids = [None; 256];

        for (idx, tok_str) in id_to_token.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok_str.clone()).or_insert(id);
            // Detect GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED, 6 = BYTE (`<0xXX>`)
            let ttype = token_types.and_then(|arr| arr.get(idx).copied()).unwrap_or(1);
            let looks_like_chat_tag =
                tok_str.len() >= 5 && tok_str.starts_with("<|") && tok_str.ends_with("|>");
            if ttype == 3 || ttype == 4 || looks_like_chat_tag {
                is_special[idx] = true;
                if !tok_str.is_empty() {
                    special_tokens.push((tok_str.clone(), id));
                }
            }
            if let Some(byte_val) = parse_hex_byte_token(tok_str) {
                byte_fallback_ids[byte_val as usize] = Some(id);
            }
        }

        // Longest special token first so greedy scanning never splits overlapping tags
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut special_first_bytes = [0u64; 4];
        for (pat, _) in &special_tokens {
            if let Some(&first_byte) = pat.as_bytes().first() {
                special_first_bytes[(first_byte >> 6) as usize] |= 1u64 << (first_byte & 63);
            }
        }

        // Build BPE merge table from `tokenizer.ggml.merges` (or synthesize from SentencePiece `scores`)
        let mut merge_ranks: AHashMap<(u32, u32), (u32, u32)> = AHashMap::new();
        if let Some(MetadataValue::StringArray(merges)) = meta.get("tokenizer.ggml.merges") {
            merge_ranks.reserve(merges.len());
            for (rank, entry) in merges.iter().enumerate() {
                if let Some((left_s, right_s)) = entry.split_once(' ') {
                    if let (Some(&l_id), Some(&r_id)) =
                        (token_to_id.get(left_s), token_to_id.get(right_s))
                    {
                        let mut joined = String::with_capacity(left_s.len() + right_s.len());
                        joined.push_str(left_s);
                        joined.push_str(right_s);
                        if let Some(&merged_id) = token_to_id.get(&joined) {
                            merge_ranks
                                .entry((l_id, r_id))
                                .or_insert((rank as u32, merged_id));
                        }
                    }
                }
            }
        } else if kind == TokenizerModelKind::SentencePieceBpe {
            if let Some(sc) = scores {
                let mut scored_vocab: Vec<(usize, f32)> = sc.iter().copied().enumerate().collect();
                scored_vocab.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut id_to_rank = vec![u32::MAX; vocab_len];
                for (r, (id, _)) in scored_vocab.into_iter().enumerate() {
                    if id < id_to_rank.len() {
                        id_to_rank[id] = r as u32;
                    }
                }
                for (merged_idx, tok_str) in id_to_token.iter().enumerate() {
                    if is_special[merged_idx] || tok_str.chars().count() < 2 {
                        continue;
                    }
                    for (byte_split, _) in tok_str.char_indices().skip(1) {
                        let left = &tok_str[..byte_split];
                        let right = &tok_str[byte_split..];
                        if let (Some(&l_id), Some(&r_id)) =
                            (token_to_id.get(left), token_to_id.get(right))
                        {
                            let rank = id_to_rank[merged_idx];
                            merge_ranks
                                .entry((l_id, r_id))
                                .or_insert((rank, merged_idx as u32));
                        }
                    }
                }
            }
        }

        let bos_id = read_opt_u32(meta, "tokenizer.ggml.bos_token_id");
        let eos_id = read_opt_u32(meta, "tokenizer.ggml.eos_token_id");
        let add_bos_token = match meta.get("tokenizer.ggml.add_bos_token") {
            Some(MetadataValue::Bool(b)) => *b,
            _ => false,
        };
        let (byte_to_gpt2_char, gpt2_char_to_byte) = build_gpt2_byte_maps();

        // Precompute decoded byte pool and spans so `append_decoded_bytes` is a single O(1) slice copy
        let mut decoded_bytes = Vec::with_capacity(vocab_len * 6);
        let mut decoded_spans = Vec::with_capacity(vocab_len);
        for (idx, piece) in id_to_token.iter().enumerate() {
            let start = decoded_bytes.len();
            if is_special[idx] {
                decoded_bytes.extend_from_slice(piece.as_bytes());
            } else if let Some(b) = parse_hex_byte_token(piece) {
                decoded_bytes.push(b);
            } else {
                match kind {
                    TokenizerModelKind::Gpt2ByteBpe => {
                        for ch in piece.chars() {
                            if let Some(&b) = gpt2_char_to_byte.get(&ch) {
                                decoded_bytes.push(b);
                            } else {
                                let mut tmp = [0u8; 4];
                                decoded_bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                            }
                        }
                    }
                    TokenizerModelKind::SentencePieceBpe => {
                        for ch in piece.chars() {
                            if ch == '\u{2581}' {
                                decoded_bytes.push(b' ');
                            } else {
                                let mut tmp = [0u8; 4];
                                decoded_bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                            }
                        }
                    }
                }
            }
            let len = (decoded_bytes.len() - start).min(u16::MAX as usize) as u16;
            decoded_spans.push((start as u32, len));
        }

        Ok(Self {
            kind,
            token_to_id,
            merge_ranks,
            special_tokens,
            special_first_bytes,
            decoded_bytes,
            decoded_spans,
            is_special,
            byte_to_gpt2_char,
            gpt2_char_to_byte,
            byte_fallback_ids,
            bos_id,
            eos_id,
            add_bos_token,
        })
    }

    #[inline]
    pub fn model_kind(&self) -> TokenizerModelKind {
        self.kind
    }

    /// Validates that two GGUF tokenizers share an identical vocabulary size,
    /// identical token-to-ID mapping across all entries, and compatible EOS IDs.
    /// Equal `vocab_size` alone is NOT sufficient for speculative decoding.
    pub fn verify_compatible_with(&self, draft: &GgufTokenizer) -> Result<()> {
        if self.vocab_size() != draft.vocab_size() {
            return Err(DreadnoughtError::WeightFormat {
                format: "GGUF Tokenizer",
                reason: format!(
                    "target/draft vocab_size mismatch: target={} vs draft={}",
                    self.vocab_size(),
                    draft.vocab_size()
                ),
            });
        }
        if let (Some(t_eos), Some(d_eos)) = (self.eos_id, draft.eos_id) {
            if t_eos != d_eos {
                return Err(DreadnoughtError::WeightFormat {
                    format: "GGUF Tokenizer",
                    reason: format!(
                        "target/draft eos_token_id mismatch: target={t_eos} vs draft={d_eos}"
                    ),
                });
            }
        }
        for (tok, &target_id) in &self.token_to_id {
            match draft.token_to_id.get(tok) {
                Some(&draft_id) if draft_id == target_id => {}
                Some(&draft_id) => {
                    return Err(DreadnoughtError::WeightFormat {
                        format: "GGUF Tokenizer",
                        reason: format!(
                            "target/draft token ID mismatch for {:?}: target={target_id} vs draft={draft_id}",
                            tok
                        ),
                    });
                }
                None => {
                    return Err(DreadnoughtError::WeightFormat {
                        format: "GGUF Tokenizer",
                        reason: format!(
                            "draft tokenizer missing target token {:?} (id={target_id})",
                            tok
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Encodes `text` with explicit control over whether Special/Control tokens (`<|im_start|>`, etc.)
    /// are parsed as atomic tags (`allow_special == true`) or literal user text (`false`).
    pub fn encode_with_options(
        &self,
        text: &str,
        allow_special: bool,
        prepend_bos: bool,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if prepend_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary_span(text, &mut out);
            return out;
        }
        // Scan `text` splitting out atomic special control tags (`<|...|>` / BOS / EOS)
        let mut cursor = 0usize;
        while cursor < text.len() {
            if let Some((pos, spec_len, spec_id)) = self.find_earliest_special(&text[cursor..]) {
                if pos > 0 {
                    self.encode_ordinary_span(&text[cursor..cursor + pos], &mut out);
                }
                out.push(spec_id);
                cursor += pos + spec_len;
            } else {
                self.encode_ordinary_span(&text[cursor..], &mut out);
                break;
            }
        }
        out
    }

    fn find_earliest_special(&self, haystack: &str) -> Option<(usize, usize, u32)> {
        let bytes = haystack.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if (self.special_first_bytes[(b >> 6) as usize] & (1u64 << (b & 63))) != 0 {
                let tail = &bytes[i..];
                for (pat, id) in &self.special_tokens {
                    let pb = pat.as_bytes();
                    if pb[0] == b && tail.starts_with(pb) {
                        return Some((i, pb.len(), *id));
                    }
                }
            }
            i += 1;
        }
        None
    }

    fn encode_ordinary_span(&self, span: &str, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerModelKind::Gpt2ByteBpe => {
                let mut mapped_buf = String::with_capacity(64);
                for piece in split_gpt2_pretokens(span) {
                    mapped_buf.clear();
                    for &b in piece.as_bytes() {
                        mapped_buf.push(self.byte_to_gpt2_char[b as usize]);
                    }
                    // Fast path: whole word/piece is already a single vocabulary entry!
                    if let Some(&whole_id) = self.token_to_id.get(&mapped_buf) {
                        out.push(whole_id);
                        continue;
                    }
                    self.bpe_merge_word(&mapped_buf, out);
                }
            }
            TokenizerModelKind::SentencePieceBpe => {
                // SentencePiece normalizes ASCII spaces to `▁` (`\u{2581}`)
                let sp_text = span.replace(' ', "\u{2581}");
                self.bpe_merge_sentencepiece(&sp_text, out);
            }
        }
    }

    fn bpe_merge_word(&self, mapped_word: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = Vec::with_capacity(mapped_word.len());
        let mut char_buf = [0u8; 4];
        for ch in mapped_word.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                symbols.push(id);
            } else if let Some(&raw_byte) = self.gpt2_char_to_byte.get(&ch) {
                if let Some(fb_id) = self.byte_fallback_ids[raw_byte as usize] {
                    symbols.push(fb_id);
                }
            }
        }
        self.run_merge_loop(&mut symbols);
        out.extend_from_slice(&symbols);
    }

    fn bpe_merge_sentencepiece(&self, sp_text: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<u32> = Vec::with_capacity(sp_text.len());
        let mut char_buf = [0u8; 4];
        for ch in sp_text.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                symbols.push(id);
            } else {
                for &b in s.as_bytes() {
                    if let Some(fb_id) = self.byte_fallback_ids[b as usize] {
                        symbols.push(fb_id);
                    }
                }
            }
        }
        self.run_merge_loop(&mut symbols);
        out.extend_from_slice(&symbols);
    }

    fn run_merge_loop(&self, symbols: &mut Vec<u32>) {
        while symbols.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..(symbols.len() - 1) {
                let pair = (symbols[i], symbols[i + 1]);
                if let Some(&(rank, merged_id)) = self.merge_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged_id;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let winning_pair = (symbols[best_idx], symbols[best_idx + 1]);
            let mut write = 0usize;
            let mut read = 0usize;
            while read < symbols.len() {
                if read + 1 < symbols.len() && (symbols[read], symbols[read + 1]) == winning_pair {
                    symbols[write] = best_merged;
                    write += 1;
                    read += 2;
                } else {
                    symbols[write] = symbols[read];
                    write += 1;
                    read += 1;
                }
            }
            symbols.truncate(write);
        }
    }

    #[inline]
    pub fn append_decoded_bytes(&self, tokens: &[u32], skip_special: bool, raw_bytes: &mut Vec<u8>) {
        for &tok_id in tokens {
            let idx = tok_id as usize;
            let Some(&(start, len)) = self.decoded_spans.get(idx) else {
                continue;
            };
            if skip_special && self.is_special[idx] {
                continue;
            }
            let start = start as usize;
            let end = start + len as usize;
            raw_bytes.extend_from_slice(&self.decoded_bytes[start..end]);
        }
    }

    /// Decodes `tokens` while optionally stripping special control tokens (`skip_special == true`).
    pub fn decode_with_options(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut raw_bytes = Vec::with_capacity(tokens.len() * 4);
        self.append_decoded_bytes(tokens, skip_special, &mut raw_bytes);
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }
}

impl TokenizerCodec for GgufTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.encode_with_options(text, true, self.add_bos_token);
        if ids.is_empty() {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            } else {
                ids.push(0);
            }
        }
        ids
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.decode_with_options(tokens, true)
    }

    #[inline]
    fn decode_to_bytes(&self, tokens: &[u32], skip_special: bool, out: &mut Vec<u8>) {
        self.append_decoded_bytes(tokens, skip_special, out);
    }

    #[inline]
    fn vocab_size(&self) -> usize {
        self.decoded_spans.len()
    }

    #[inline]
    fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    #[inline]
    fn eos_token_id(&self) -> Option<u32> {
        self.eos_id
    }
}

fn read_opt_u32(meta: &AHashMap<String, MetadataValue>, key: &str) -> Option<u32> {
    match meta.get(key)? {
        MetadataValue::UInt32(v) => Some(*v),
        MetadataValue::Int32(v) if *v >= 0 => Some(*v as u32),
        MetadataValue::UInt64(v) => Some(*v as u32),
        _ => None,
    }
}

/// Parses `<0x0A>`..`<0xFF>` GGUF byte-fallback tokens into `Some(u8)`.
#[inline]
fn parse_hex_byte_token(s: &str) -> Option<u8> {
    if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

/// Builds the exact 256-entry OpenAI GPT-2 / Tiktoken / Qwen / Llama-3 byte-to-Unicode table.
pub fn build_gpt2_byte_maps() -> ([char; 256], AHashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = AHashMap::with_capacity(256);
    let mut extra_code = 256u32;
    for b in 0u16..=255 {
        let is_direct = (33..=126).contains(&b)
            || (161..=172).contains(&b)
            || (174..=255).contains(&b);
        let ch = if is_direct {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(extra_code).unwrap();
            extra_code += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

/// Fast, zero-regex Llama-3 / Qwen-2.5 pre-tokenizer splitter.
pub fn split_gpt2_pretokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < text.len() {
        let rest = &text[i..];
        // 1. Contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`)
        if bytes[i] == b'\'' {
            let lower_tail = rest.as_bytes();
            let contr_len = if lower_tail.len() >= 3
                && (eq_ascii_ci(&lower_tail[1..3], b"re")
                    || eq_ascii_ci(&lower_tail[1..3], b"ve")
                    || eq_ascii_ci(&lower_tail[1..3], b"ll"))
            {
                3
            } else if lower_tail.len() >= 2
                && matches!(
                    lower_tail[1].to_ascii_lowercase(),
                    b's' | b't' | b'm' | b'd'
                )
            {
                2
            } else {
                0
            };
            if contr_len > 0 {
                out.push(&text[i..i + contr_len]);
                i += contr_len;
                continue;
            }
        }

        let mut chars = rest.char_indices().peekable();
        let (_, first_ch) = chars.next().unwrap();

        // 2. Optional single space followed immediately by letters (`" world"`)
        if first_ch == ' ' {
            if let Some(&(_, second_ch)) = chars.peek() {
                if second_ch.is_alphabetic() {
                    let mut end = 1;
                    for (off, c) in rest[1..].char_indices() {
                        if c.is_alphabetic() {
                            end = 1 + off + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // 3. Alphabetic run
        if first_ch.is_alphabetic() {
            let mut end = first_ch.len_utf8();
            for (off, c) in chars {
                if c.is_alphabetic() {
                    end = off + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 4. Numeric chunk (up to 3 digits per Llama-3 / Qwen-2.5 pre-tokenizer)
        if first_ch.is_numeric() {
            let mut end = first_ch.len_utf8();
            let mut count = 1usize;
            for (off, c) in chars {
                if c.is_numeric() && count < 3 {
                    end = off + c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 5. Whitespace / newline run
        if first_ch.is_whitespace() {
            let mut end = first_ch.len_utf8();
            for (off, c) in chars {
                if c.is_whitespace() {
                    end = off + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[i..i + end]);
            i += end;
            continue;
        }

        // 6. Punctuation / symbol run
        let mut end = first_ch.len_utf8();
        for (off, c) in chars {
            if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                end = off + c.len_utf8();
            } else {
                break;
            }
        }
        out.push(&text[i..i + end]);
        i += end;
    }
    out
}

#[inline]
fn eq_ascii_ci(a: &[u8], b: &[u8]) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// Stateful streaming UTF-8 decoder wrapping any `TokenizerCodec`.
///
/// Holds up to 3 trailing incomplete UTF-8 prefix bytes in an inline `[u8; 4]` register across
/// speculative decode chunks so split emojis, CJK characters, and typographic punctuation (`—`, `’`)
/// never emit spurious `U+FFFD` replacement characters mid-stream.
#[derive(Clone)]
pub struct IncrementalUtf8Decoder {
    codec: Arc<dyn TokenizerCodec>,
    skip_special: bool,
    pending: [u8; 4],
    pending_len: usize,
    work_buf: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    pub fn new(codec: Arc<dyn TokenizerCodec>) -> Self {
        Self::with_options(codec, true)
    }

    pub fn with_options(codec: Arc<dyn TokenizerCodec>, skip_special: bool) -> Self {
        Self {
            codec,
            skip_special,
            pending: [0u8; 4],
            pending_len: 0,
            work_buf: Vec::with_capacity(64),
        }
    }

    /// Number of incomplete trailing UTF-8 prefix bytes (`0..=3`) currently buffered awaiting
    /// continuation bytes in the next speculative delta.
    #[inline]
    pub fn buffered_byte_count(&self) -> usize {
        self.pending_len
    }

    /// Feeds a speculative token chunk (`1..=tree_depth + 1` tokens) and appends all complete
    /// valid UTF-8 characters decoded so far directly into `out`. Incomplete trailing bytes remain
    /// buffered cleanly without allocating a fresh `String`.
    pub fn push_tokens_into(&mut self, tokens: &[u32], out: &mut String) {
        if tokens.is_empty() {
            return;
        }
        self.work_buf.clear();
        if self.pending_len > 0 {
            self.work_buf
                .extend_from_slice(&self.pending[..self.pending_len]);
            self.pending_len = 0;
        }
        self.codec
            .decode_to_bytes(tokens, self.skip_special, &mut self.work_buf);

        out.reserve(self.work_buf.len());
        let mut cursor = 0usize;
        while cursor < self.work_buf.len() {
            let slice = &self.work_buf[cursor..];
            match std::str::from_utf8(slice) {
                Ok(valid_str) => {
                    out.push_str(valid_str);
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `std::str::from_utf8` verified `slice[..valid_up_to]` is valid UTF-8.
                        let valid_prefix =
                            unsafe { std::str::from_utf8_unchecked(&slice[..valid_up_to]) };
                        out.push_str(valid_prefix);
                        cursor += valid_up_to;
                    }
                    match err.error_len() {
                        None => {
                            // `None` means the remaining `1..=3` bytes at the end of `work_buf`
                            // are a valid multi-byte UTF-8 starter awaiting continuation bytes.
                            let rem = &self.work_buf[cursor..];
                            debug_assert!(rem.len() <= 3);
                            self.pending[..rem.len()].copy_from_slice(rem);
                            self.pending_len = rem.len();
                            break;
                        }
                        Some(invalid_len) => {
                            // Genuinely malformed byte sequence in the middle of the stream.
                            out.push(char::REPLACEMENT_CHARACTER);
                            cursor += invalid_len;
                        }
                    }
                }
            }
        }
    }

    /// Feeds a speculative token chunk (`1..=tree_depth + 1` tokens) and returns all complete
    /// valid UTF-8 characters decoded so far. Incomplete trailing bytes remain buffered cleanly.
    pub fn push_tokens(&mut self, tokens: &[u32]) -> String {
        let mut emitted = String::new();
        self.push_tokens_into(tokens, &mut emitted);
        emitted
    }

    /// Flushes at end-of-sequence (`FinishReason` reached) directly into `out`. If a truncated
    /// multi-byte prefix was cut off by `MaxTokens`, appends a single `U+FFFD` replacement
    /// character and resets state.
    pub fn finish_into(&mut self, out: &mut String) {
        if self.pending_len > 0 {
            self.pending_len = 0;
            out.push(char::REPLACEMENT_CHARACTER);
        }
    }

    /// Flushes at end-of-sequence (`FinishReason` reached). If a truncated multi-byte prefix was
    /// cut off by `MaxTokens`, emits a single `U+FFFD` replacement character and resets state.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        self.finish_into(&mut out);
        out
    }
}
