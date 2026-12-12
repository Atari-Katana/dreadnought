//! Constrained output grammar compiler, incremental token-mask session,
//! Choice/Regex/JSON/GBNF matchers, and reasoning-prelude framing (`src/text/grammar.h`).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use fancy_regex::Regex;
use parking_lot::Mutex;

use crate::error::{TextError, TextResult};
use crate::gbnf::{GbnfGrammar, GbnfMatcher};
use crate::json_schema::{JSON_OBJECT_GBNF, json_schema_to_gbnf, prepare_json_schema};
use crate::regex_grammar::regex_to_gbnf;
use crate::tokenizer::Tokenizer;

/// Output constraint kind supported across OpenAI/Anthropic/native serving routes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OutputConstraint {
    Choice(Vec<String>),
    Regex(String),
    JsonObject,
    JsonSchema(String),
    Gbnf(String),
}

/// Optional reasoning prelude ahead of constrained output (`<think> ... </think>\n`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningFraming {
    pub close_token: Option<i32>,
    pub separator: String,
    pub withheld_token: Option<i32>,
}

/// Shared compiled grammar artifact.
#[derive(Debug, Clone)]
pub enum CompiledGrammar {
    Choice(Vec<Vec<u8>>),
    Regex { gbnf: GbnfGrammar, exact_re: Regex },
    Gbnf(GbnfGrammar),
}

impl CompiledGrammar {
    /// Compiles an [`OutputConstraint`] into a reusable [`CompiledGrammar`].
    pub fn compile(constraint: &OutputConstraint) -> TextResult<Self> {
        match constraint {
            OutputConstraint::Choice(choices) => {
                if choices.is_empty() {
                    return Err(TextError::GrammarError {
                        pointer: None,
                        message: "Choice constraint requires at least one option".into(),
                    });
                }
                Ok(Self::Choice(
                    choices.iter().map(|c| c.as_bytes().to_vec()).collect(),
                ))
            }
            OutputConstraint::Regex(pat) => {
                let anchored = format!("^(?:{pat})$");
                let exact_re = Regex::new(&anchored).map_err(|e| TextError::GrammarError {
                    pointer: None,
                    message: format!("invalid regex '{pat}': {e}"),
                })?;
                let gbnf_src = regex_to_gbnf(pat)?;
                let gbnf = GbnfGrammar::parse(&gbnf_src)?;
                Ok(Self::Regex { gbnf, exact_re })
            }
            OutputConstraint::JsonObject => Ok(Self::Gbnf(GbnfGrammar::parse(JSON_OBJECT_GBNF)?)),
            OutputConstraint::JsonSchema(src) => {
                let val = prepare_json_schema(src)?;
                let gbnf_src = json_schema_to_gbnf(&val)?;
                Ok(Self::Gbnf(GbnfGrammar::parse(&gbnf_src)?))
            }
            OutputConstraint::Gbnf(src) => Ok(Self::Gbnf(GbnfGrammar::parse(src)?)),
        }
    }

    /// Creates an incremental matching session, optionally wrapped behind a reasoning prelude.
    pub fn start_session(self: &Arc<Self>, reasoning: Option<ReasoningFraming>) -> GrammarSession {
        let inner = match self.as_ref() {
            Self::Choice(opts) => InnerMatcher::Choice {
                options: opts.clone(),
                buffer: Vec::new(),
            },
            Self::Regex { gbnf, exact_re } => InnerMatcher::Regex {
                matcher: GbnfMatcher::new(gbnf.clone()),
                exact_re: exact_re.clone(),
                buffer: Vec::new(),
            },
            Self::Gbnf(gbnf) => InnerMatcher::Gbnf {
                matcher: GbnfMatcher::new(gbnf.clone()),
                step_bytes: Vec::new(),
            },
        };
        let phase = match reasoning {
            Some(r) if r.close_token.is_some() => SessionPhase::InReasoning {
                framing: r,
                sep_offset: 0,
                in_separator: false,
            },
            _ => SessionPhase::InContent,
        };
        GrammarSession {
            inner,
            phase,
            history: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
enum InnerMatcher {
    Choice {
        options: Vec<Vec<u8>>,
        buffer: Vec<u8>,
    },
    Regex {
        matcher: GbnfMatcher,
        exact_re: Regex,
        buffer: Vec<u8>,
    },
    Gbnf {
        matcher: GbnfMatcher,
        step_bytes: Vec<usize>,
    },
}

impl InnerMatcher {
    fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        match self {
            Self::Choice { options, buffer } => options.iter().any(|opt| {
                opt.len() >= buffer.len() + bytes.len()
                    && opt.starts_with(buffer)
                    && opt[buffer.len()..].starts_with(bytes)
            }),
            Self::Regex { matcher, .. } | Self::Gbnf { matcher, .. } => {
                matcher.can_accept_bytes(bytes)
            }
        }
    }

    fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        match self {
            Self::Choice { options, buffer } => {
                let next_len = buffer.len() + bytes.len();
                let ok = options.iter().any(|opt| {
                    opt.len() >= next_len
                        && opt.starts_with(buffer)
                        && opt[buffer.len()..].starts_with(bytes)
                });
                if ok {
                    buffer.extend_from_slice(bytes);
                }
                ok
            }
            Self::Regex {
                matcher, buffer, ..
            } => {
                if matcher.accept_bytes(bytes) {
                    buffer.extend_from_slice(bytes);
                    true
                } else {
                    false
                }
            }
            Self::Gbnf {
                matcher,
                step_bytes,
            } => {
                if matcher.accept_bytes(bytes) {
                    step_bytes.push(bytes.len());
                    true
                } else {
                    false
                }
            }
        }
    }

    fn is_complete(&self) -> bool {
        match self {
            Self::Choice { options, buffer } => options.iter().any(|opt| opt == buffer),
            Self::Regex {
                matcher,
                exact_re,
                buffer,
            } => {
                matcher.is_complete()
                    && std::str::from_utf8(buffer)
                        .ok()
                        .is_some_and(|s| exact_re.is_match(s).unwrap_or(false))
            }
            Self::Gbnf { matcher, .. } => matcher.is_complete(),
        }
    }
}

#[derive(Debug, Clone)]
enum SessionPhase {
    InReasoning {
        framing: ReasoningFraming,
        sep_offset: usize,
        in_separator: bool,
    },
    InContent,
}

#[derive(Debug, Clone)]
enum UndoMatcher {
    None,
    TruncateBuffer(usize),
    GbnfRollback(usize),
}

/// Active per-request constrained decoding recognizer state.
#[derive(Debug, Clone)]
pub struct GrammarSession {
    inner: InnerMatcher,
    phase: SessionPhase,
    history: Vec<(UndoMatcher, SessionPhase)>,
}

impl GrammarSession {
    /// Checks whether emitting `token_id` is permitted in current state.
    pub fn can_accept_token(&self, tok: &Tokenizer, eos_tokens: &[i32], token_id: i32) -> bool {
        self.can_accept_token_with_first(tok, eos_tokens, token_id, None)
    }

    fn can_accept_token_with_first(
        &self,
        tok: &Tokenizer,
        eos_tokens: &[i32],
        token_id: i32,
        first_bytes: Option<&[bool; 256]>,
    ) -> bool {
        match &self.phase {
            SessionPhase::InReasoning {
                framing,
                sep_offset,
                in_separator,
            } => {
                if framing.withheld_token == Some(token_id) || eos_tokens.contains(&token_id) {
                    return false;
                }
                if !*in_separator {
                    return true;
                }
                let Some(piece) = tok.token_bytes(token_id) else {
                    return false;
                };
                let sep = framing.separator.as_bytes();
                let rem = &sep[*sep_offset..];
                if piece.len() <= rem.len() {
                    rem.starts_with(piece)
                } else {
                    let tail = &piece[rem.len()..];
                    piece.starts_with(rem) && self.inner_can_accept(tail, first_bytes)
                }
            }
            SessionPhase::InContent => {
                if eos_tokens.contains(&token_id) {
                    return self.inner.is_complete();
                }
                if tok.is_special(token_id) {
                    return false;
                }
                tok.token_bytes(token_id)
                    .is_some_and(|bytes| self.inner_can_accept(bytes, first_bytes))
            }
        }
    }

    fn inner_can_accept(&self, bytes: &[u8], first_bytes: Option<&[bool; 256]>) -> bool {
        match (&self.inner, first_bytes) {
            (
                InnerMatcher::Regex { matcher, .. } | InnerMatcher::Gbnf { matcher, .. },
                Some(fb),
            ) => matcher.can_accept_bytes_with_first(bytes, fb),
            _ => self.inner.can_accept_bytes(bytes),
        }
    }

    fn current_undo_marker(&self) -> (usize, usize) {
        match &self.inner {
            InnerMatcher::Choice { buffer, .. } | InnerMatcher::Regex { buffer, .. } => {
                (buffer.len(), 0)
            }
            InnerMatcher::Gbnf { .. } => (0, 0),
        }
    }

    /// Commits emitted `token_id` into state (pushing a rollback checkpoint).
    pub fn accept_token(&mut self, tok: &Tokenizer, eos_tokens: &[i32], token_id: i32) -> bool {
        if !self.can_accept_token(tok, eos_tokens, token_id) {
            return false;
        }
        let prev_phase = self.phase.clone();
        let (prev_buf_len, _) = self.current_undo_marker();

        if eos_tokens.contains(&token_id) {
            self.history.push((UndoMatcher::None, prev_phase));
            return true;
        }

        let piece = tok.token_bytes(token_id).unwrap_or(&[]);
        let mut gbnf_bytes = 0usize;
        let ok = match &mut self.phase {
            SessionPhase::InReasoning {
                framing,
                sep_offset,
                in_separator,
            } => {
                if !*in_separator {
                    if framing.close_token == Some(token_id) {
                        if framing.separator.is_empty() {
                            self.phase = SessionPhase::InContent;
                        } else {
                            *in_separator = true;
                        }
                    }
                    true
                } else {
                    let sep = framing.separator.as_bytes();
                    let rem_len = sep.len() - *sep_offset;
                    if piece.len() < rem_len {
                        *sep_offset += piece.len();
                        true
                    } else {
                        let overflow = &piece[rem_len..];
                        self.phase = SessionPhase::InContent;
                        gbnf_bytes = overflow.len();
                        if overflow.is_empty() {
                            true
                        } else {
                            self.inner.accept_bytes(overflow)
                        }
                    }
                }
            }
            SessionPhase::InContent => {
                gbnf_bytes = piece.len();
                self.inner.accept_bytes(piece)
            }
        };
        let undo = match &self.inner {
            InnerMatcher::Choice { .. } => {
                if gbnf_bytes > 0 {
                    UndoMatcher::TruncateBuffer(prev_buf_len)
                } else {
                    UndoMatcher::None
                }
            }
            InnerMatcher::Regex { .. } | InnerMatcher::Gbnf { .. } => {
                if gbnf_bytes > 0 {
                    UndoMatcher::GbnfRollback(gbnf_bytes)
                } else {
                    UndoMatcher::None
                }
            }
        };
        self.history.push((undo, prev_phase));
        ok
    }

    /// True if the active session is inside constrained content and has reached an accepting state.
    pub fn is_complete(&self) -> bool {
        matches!(self.phase, SessionPhase::InContent) && self.inner.is_complete()
    }

    /// Undoes `steps` committed tokens.
    pub fn rollback(&mut self, steps: usize) {
        if steps == 0 || self.history.is_empty() {
            return;
        }
        let target_idx = self.history.len().saturating_sub(steps);
        while self.history.len() > target_idx {
            let (undo, prev_phase) = self.history.pop().expect("checked non-empty");
            match undo {
                UndoMatcher::None => {}
                UndoMatcher::TruncateBuffer(prev_len) => {
                    if let InnerMatcher::Choice { buffer, .. } = &mut self.inner {
                        buffer.truncate(prev_len);
                    }
                }
                UndoMatcher::GbnfRollback(nbytes) => match &mut self.inner {
                    InnerMatcher::Regex {
                        matcher, buffer, ..
                    } => {
                        matcher.rollback(nbytes);
                        let keep = buffer.len().saturating_sub(nbytes);
                        buffer.truncate(keep);
                    }
                    InnerMatcher::Gbnf {
                        matcher,
                        step_bytes,
                    } => {
                        matcher.rollback(nbytes);
                        let _ = step_bytes.pop();
                    }
                    InnerMatcher::Choice { .. } => {}
                },
            }
            self.phase = prev_phase;
        }
    }

    /// Fills a packed GPU `u32` vocab bitmask (`ceil(vocab_size / 32)` words).
    pub fn fill_token_bitmask(&self, tok: &Tokenizer, eos_tokens: &[i32], bitmask: &mut [u32]) {
        bitmask.fill(0);
        let limit = tok.vocab_size().min(bitmask.len().saturating_mul(32));
        let first_bytes = match &self.inner {
            InnerMatcher::Regex { matcher, .. } | InnerMatcher::Gbnf { matcher, .. } => {
                Some(matcher.allowed_first_bytes())
            }
            InnerMatcher::Choice { .. } => None,
        };
        for id in 0..limit {
            let tid = id as i32;
            if self.can_accept_token_with_first(tok, eos_tokens, tid, first_bytes.as_ref()) {
                bitmask[id >> 5] |= 1u32 << (id & 31);
            }
        }
    }
}

/// Shared bounded FIFO cache of compiled grammars (`src/text/grammar.h`).
pub struct GrammarCache {
    state: Mutex<GrammarCacheState>,
}

struct GrammarCacheState {
    entries: HashMap<OutputConstraint, Arc<CompiledGrammar>>,
    order: VecDeque<OutputConstraint>,
}

impl Default for GrammarCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GrammarCache {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(GrammarCacheState {
                entries: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    pub fn get_or_compile(
        &self,
        constraint: &OutputConstraint,
    ) -> TextResult<Arc<CompiledGrammar>> {
        let max_entries = infernix_core::tuning::active_tuning()
            .text
            .grammar_cache_max_entries;
        if max_entries == 0 {
            return Ok(Arc::new(CompiledGrammar::compile(constraint)?));
        }
        if let Some(cached) = self.state.lock().entries.get(constraint).cloned() {
            return Ok(cached);
        }
        let compiled = Arc::new(CompiledGrammar::compile(constraint)?);
        let mut guard = self.state.lock();
        if let Some(existing) = guard.entries.get(constraint).cloned() {
            return Ok(existing);
        }
        while guard.entries.len() >= max_entries {
            if let Some(oldest) = guard.order.pop_front() {
                guard.entries.remove(&oldest);
            } else {
                break;
            }
        }
        guard.order.push_back(constraint.clone());
        guard
            .entries
            .insert(constraint.clone(), Arc::clone(&compiled));
        Ok(compiled)
    }
}
