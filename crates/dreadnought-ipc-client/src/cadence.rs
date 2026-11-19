#[cfg(all(unix, feature = "codec"))]
use crate::protocol::{CompletedTurn, Result};
#[cfg(all(unix, feature = "codec"))]
use crate::{BureauIpcClient, IpcGenerateRequest};
#[cfg(feature = "codec")]
use dreadnought_core::{IncrementalUtf8Decoder, TokenizerCodec};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
#[cfg(all(unix, feature = "codec"))]
use std::sync::Arc;
#[cfg(all(unix, feature = "codec"))]
use tokio::sync::mpsc;

/// Prosodic pitch/cadence contour attached to each emitted `AcousticClause` so downstream
/// TTS engines can adjust intonation & trailing silence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryContour {
    FallingTerminal,
    QuestionRising,
    Exclamatory,
    ContinuationPause,
    BreathWrap,
    TurnFinal,
}

impl BoundaryContour {
    #[inline]
    pub const fn recommended_silence_ms(self) -> u16 {
        match self {
            Self::FallingTerminal => 240,
            Self::QuestionRising => 260,
            Self::Exclamatory => 220,
            Self::ContinuationPause => 130,
            Self::BreathWrap => 45,
            Self::TurnFinal => 300,
        }
    }
}

/// Synthesis-ready text clause emitted over the bounded TTS channel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcousticClause {
    pub seq_id: u64,
    pub clause_index: usize,
    pub text: String,
    pub word_count: usize,
    pub contour: BoundaryContour,
    pub silence_pad_ms: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct CadenceConfig {
    pub first_clause_min_words: usize,
    pub steady_clause_min_words: usize,
    pub soft_max_words: usize,
    pub hard_max_words: usize,
    pub sanitize_markdown: bool,
}

impl Default for CadenceConfig {
    fn default() -> Self {
        Self {
            first_clause_min_words: 4,
            steady_clause_min_words: 9,
            soft_max_words: 20,
            hard_max_words: 34,
            sanitize_markdown: true,
        }
    }
}

const NON_TERMINAL_ABBREVS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "vs", "etc", "fig", "inc", "ltd",
    "co", "no", "vol", "rev", "gen", "col", "capt", "sgt", "e.g", "i.e", "u.s", "ph.d",
];

const BREATH_CONJUNCTIONS: &[&str] = &[
    " and ",
    " but ",
    " or ",
    " so ",
    " yet ",
    " while ",
    " because ",
    " although ",
    " whereas ",
    " which ",
    " where ",
    " when ",
];

/// Stateful incremental acoustic clause segmenter.
pub struct AcousticClauseChunker {
    cfg: CadenceConfig,
    buf: String,
    in_code_fence: bool,
    tick_run: usize,
    emitted_clauses: usize,
}

impl AcousticClauseChunker {
    pub fn new(cfg: CadenceConfig) -> Self {
        Self {
            cfg,
            buf: String::with_capacity(256),
            in_code_fence: false,
            tick_run: 0,
            emitted_clauses: 0,
        }
    }

    #[inline]
    pub fn emitted_clauses(&self) -> usize {
        self.emitted_clauses
    }

    pub fn push_str(&mut self, seq_id: u64, delta: &str) -> SmallVec<[AcousticClause; 2]> {
        if self.cfg.sanitize_markdown {
            self.ingest_sanitized(delta);
        } else {
            self.buf.push_str(delta);
        }
        let mut ready = SmallVec::new();
        while let Some((split_byte_end, contour)) = self.find_ready_split() {
            let raw_piece = self.buf[..split_byte_end].trim().to_string();
            self.buf.drain(..split_byte_end);
            let trimmed_leading = self.buf.trim_start().len();
            let ws_prefix = self.buf.len() - trimmed_leading;
            if ws_prefix > 0 {
                self.buf.drain(..ws_prefix);
            }
            let wc = count_words(&raw_piece);
            if wc > 0 && has_speakable_chars(&raw_piece) {
                let idx = self.emitted_clauses;
                self.emitted_clauses += 1;
                ready.push(AcousticClause {
                    seq_id,
                    clause_index: idx,
                    text: raw_piece,
                    word_count: wc,
                    contour,
                    silence_pad_ms: contour.recommended_silence_ms(),
                });
            }
        }
        ready
    }

    pub fn finish(&mut self, seq_id: u64) -> Option<AcousticClause> {
        self.tick_run = 0;
        self.in_code_fence = false;
        let tail = self.buf.trim().to_string();
        self.buf.clear();
        let wc = count_words(&tail);
        if wc == 0 || !has_speakable_chars(&tail) {
            return None;
        }
        let contour = infer_final_contour(&tail);
        let idx = self.emitted_clauses;
        self.emitted_clauses += 1;
        Some(AcousticClause {
            seq_id,
            clause_index: idx,
            text: tail,
            word_count: wc,
            contour,
            silence_pad_ms: BoundaryContour::TurnFinal.recommended_silence_ms(),
        })
    }

    fn ingest_sanitized(&mut self, delta: &str) {
        for ch in delta.chars() {
            if ch == '`' {
                self.tick_run += 1;
                if self.tick_run == 3 {
                    self.in_code_fence = !self.in_code_fence;
                    self.tick_run = 0;
                    if !self.in_code_fence && !self.buf.ends_with(' ') {
                        self.buf.push(' ');
                    }
                }
                continue;
            } else {
                self.tick_run = 0;
            }
            if self.in_code_fence {
                continue;
            }
            if matches!(ch, '*' | '#') {
                continue;
            }
            self.buf.push(ch);
        }
    }

    fn find_ready_split(&self) -> Option<(usize, BoundaryContour)> {
        if self.buf.is_empty() {
            return None;
        }
        let min_words_strong = if self.emitted_clauses == 0 {
            self.cfg.first_clause_min_words
        } else {
            (self.cfg.steady_clause_min_words / 2).max(4)
        };
        let min_words_weak = if self.emitted_clauses == 0 {
            self.cfg.first_clause_min_words
        } else {
            self.cfg.steady_clause_min_words
        };
        let bytes = self.buf.as_bytes();
        let mut char_iter = self.buf.char_indices().peekable();

        while let Some((byte_idx, ch)) = char_iter.next() {
            let after_idx = byte_idx + ch.len_utf8();

            if ch == '\n' {
                let prefix_words = count_words(&self.buf[..byte_idx]);
                if prefix_words >= min_words_strong {
                    return Some((after_idx, BoundaryContour::FallingTerminal));
                }
            }

            if matches!(ch, '.' | '?' | '!') {
                let Some(&(_, next_ch)) = char_iter.peek() else {
                    continue;
                };
                if matches!(next_ch, '.' | '?' | '!' | '"' | '\'' | ')' | '”' | '’') {
                    continue;
                }
                if !next_ch.is_whitespace() {
                    continue;
                }
                if ch == '.' && !is_true_period_stop(&self.buf[..byte_idx]) {
                    continue;
                }
                let prefix_words = count_words(&self.buf[..after_idx]);
                if prefix_words >= min_words_strong {
                    let contour = match ch {
                        '?' => BoundaryContour::QuestionRising,
                        '!' => BoundaryContour::Exclamatory,
                        _ => BoundaryContour::FallingTerminal,
                    };
                    return Some((after_idx, contour));
                }
            }

            if matches!(ch, ';' | ':' | '—' | '–' | ',') {
                let Some(&(_, next_ch)) = char_iter.peek() else {
                    continue;
                };
                if next_ch.is_ascii_digit() {
                    continue;
                }
                if matches!(ch, ',' | ';' | ':') && !next_ch.is_whitespace() {
                    continue;
                }
                let prefix_words = count_words(&self.buf[..after_idx]);
                let threshold = if ch == ',' {
                    min_words_weak
                } else {
                    min_words_strong
                };
                if prefix_words >= threshold {
                    return Some((after_idx, BoundaryContour::ContinuationPause));
                }
            }
        }

        let total_words = count_words(&self.buf);
        if total_words >= self.cfg.soft_max_words {
            let lower = self.buf.to_ascii_lowercase();
            let mut best_conj_pos: Option<usize> = None;
            for conj in BREATH_CONJUNCTIONS {
                if let Some(pos) = lower.rfind(conj) {
                    let words_before = count_words(&self.buf[..pos]);
                    if words_before >= self.cfg.steady_clause_min_words {
                        best_conj_pos = Some(best_conj_pos.map_or(pos, |b| b.max(pos)));
                    }
                }
            }
            if let Some(split_at) = best_conj_pos {
                return Some((split_at, BoundaryContour::BreathWrap));
            }
        }

        if total_words > self.cfg.hard_max_words {
            let mut seen_words = 0usize;
            let mut in_word = false;
            for (idx, &b) in bytes.iter().enumerate() {
                if b.is_ascii_whitespace() {
                    if in_word {
                        in_word = false;
                        if seen_words >= self.cfg.soft_max_words {
                            return Some((idx, BoundaryContour::BreathWrap));
                        }
                    }
                } else if !in_word {
                    in_word = true;
                    seen_words += 1;
                }
            }
        }

        None
    }
}

fn is_true_period_stop(prefix_without_dot: &str) -> bool {
    let trimmed = prefix_without_dot.trim_end_matches(['"', '\'', ')', '”', '’']);
    let last_word = trimmed
        .rsplit(|c: char| c.is_whitespace() || c == '(')
        .next()
        .unwrap_or("");
    if last_word.is_empty() {
        return false;
    }
    if last_word.len() == 1 && last_word.as_bytes()[0].is_ascii_uppercase() {
        return false;
    }
    let lower = last_word.to_ascii_lowercase();
    !NON_TERMINAL_ABBREVS.contains(&lower.as_str())
}

fn infer_final_contour(tail: &str) -> BoundaryContour {
    let stripped = tail.trim_end_matches(['"', '\'', ')', '”', '’']);
    if stripped.ends_with('?') {
        BoundaryContour::QuestionRising
    } else if stripped.ends_with('!') {
        BoundaryContour::Exclamatory
    } else {
        BoundaryContour::TurnFinal
    }
}

#[inline]
fn count_words(s: &str) -> usize {
    s.split_whitespace().count()
}

#[inline]
fn has_speakable_chars(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

/// High-level async streaming adapter connecting `BureauIpcClient` + `IncrementalUtf8Decoder`
/// directly into a bounded `mpsc::Receiver<AcousticClause>` for concurrent TTS synthesis.
#[cfg(all(unix, feature = "codec"))]
pub struct AcousticCadenceAdapter {
    client: BureauIpcClient,
    codec: Arc<dyn TokenizerCodec>,
    config: CadenceConfig,
    channel_capacity: usize,
}

#[cfg(all(unix, feature = "codec"))]
impl AcousticCadenceAdapter {
    pub fn new(
        client: BureauIpcClient,
        codec: Arc<dyn TokenizerCodec>,
        config: CadenceConfig,
    ) -> Self {
        Self {
            client,
            codec,
            config,
            channel_capacity: 16,
        }
    }

    pub fn with_channel_capacity(mut self, capacity: usize) -> Self {
        self.channel_capacity = capacity.max(2);
        self
    }

    pub async fn stream_clauses(
        &self,
        req: IpcGenerateRequest,
    ) -> Result<(
        mpsc::Receiver<AcousticClause>,
        tokio::task::JoinHandle<Result<CompletedTurn>>,
    )> {
        let mut token_stream = self.client.stream_generate(&req).await?;
        let mut utf8_dec = IncrementalUtf8Decoder::new(self.codec.clone());
        let mut chunker = AcousticClauseChunker::new(self.config);
        let (clause_tx, clause_rx) = mpsc::channel::<AcousticClause>(self.channel_capacity);
        let max_est = req.max_new_tokens;

        let driver = tokio::spawn(async move {
            let mut seq_id = 0u64;
            let mut emitted_token_ids = Vec::with_capacity(max_est);
            let mut emitted_text = String::new();
            let mut finish_reason = None;
            let mut ipc_frames_received = 0usize;

            while let Some(chunk) = token_stream.next_chunk().await? {
                seq_id = chunk.seq_id;
                ipc_frames_received += 1;
                emitted_token_ids.extend_from_slice(&chunk.token_ids);
                let valid_utf8_piece = utf8_dec.push_tokens(&chunk.token_ids);
                if !valid_utf8_piece.is_empty() {
                    emitted_text.push_str(&valid_utf8_piece);
                    for clause in chunker.push_str(seq_id, &valid_utf8_piece) {
                        if clause_tx.send(clause).await.is_err() {
                            return Ok(CompletedTurn {
                                seq_id,
                                emitted_token_ids,
                                emitted_text,
                                finish_reason: Some("barge_in_cancelled".into()),
                                ipc_frames_received,
                            });
                        }
                    }
                }
                if chunk.finish_reason.is_some() {
                    finish_reason = chunk.finish_reason;
                }
            }

            let utf8_tail = utf8_dec.finish();
            if !utf8_tail.is_empty() {
                emitted_text.push_str(&utf8_tail);
                for clause in chunker.push_str(seq_id, &utf8_tail) {
                    let _ = clause_tx.send(clause).await;
                }
            }
            if let Some(final_clause) = chunker.finish(seq_id) {
                let _ = clause_tx.send(final_clause).await;
            }

            Ok(CompletedTurn {
                seq_id,
                emitted_token_ids,
                emitted_text,
                finish_reason,
                ipc_frames_received,
            })
        });

        Ok((clause_rx, driver))
    }
}
