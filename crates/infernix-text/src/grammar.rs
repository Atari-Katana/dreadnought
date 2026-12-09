//! Constrained output grammar compiler, incremental token-mask session,
//! Choice/Regex/JSON/GBNF matchers, and reasoning-prelude framing (`src/text/grammar.h`).

use std::collections::HashMap;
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

/// Active per-request constrained decoding recognizer state.
#[derive(Debug, Clone)]
pub struct GrammarSession {
    inner: InnerMatcher,
    phase: SessionPhase,
    history: Vec<(InnerMatcher, SessionPhase)>,
}

impl GrammarSession {
    /// Checks whether emitting `token_id` is permitted in current state.
    pub fn can_accept_token(&self, tok: &Tokenizer, eos_tokens: &[i32], token_id: i32) -> bool {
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
                    piece.starts_with(rem) && self.inner.can_accept_bytes(&piece[rem.len()..])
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
                    .is_some_and(|bytes| self.inner.can_accept_bytes(bytes))
            }
        }
    }

    /// Commits emitted `token_id` into state (pushing a rollback checkpoint).
    pub fn accept_token(&mut self, tok: &Tokenizer, eos_tokens: &[i32], token_id: i32) -> bool {
        if !self.can_accept_token(tok, eos_tokens, token_id) {
            return false;
        }
        self.history.push((self.inner.clone(), self.phase.clone()));

        if eos_tokens.contains(&token_id) {
            return true;
        }

        let piece = tok.token_bytes(token_id).unwrap_or(&[]);
        match &mut self.phase {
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
                    return true;
                }
                let sep = framing.separator.as_bytes();
                let rem_len = sep.len() - *sep_offset;
                if piece.len() < rem_len {
                    *sep_offset += piece.len();
                    return true;
                }
                let overflow = &piece[rem_len..];
                self.phase = SessionPhase::InContent;
                if !overflow.is_empty() {
                    return self.inner.accept_bytes(overflow);
                }
                true
            }
            SessionPhase::InContent => self.inner.accept_bytes(piece),
        }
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
        let (inner, phase) = self.history[target_idx].clone();
        self.history.truncate(target_idx);
        self.inner = inner;
        self.phase = phase;
    }

    /// Fills a packed GPU `u32` vocab bitmask (`ceil(vocab_size / 32)` words).
    pub fn fill_token_bitmask(&self, tok: &Tokenizer, eos_tokens: &[i32], bitmask: &mut [u32]) {
        bitmask.fill(0);
        let limit = tok.vocab_size().min(bitmask.len().saturating_mul(32));
        for id in 0..limit {
            let tid = id as i32;
            if self.can_accept_token(tok, eos_tokens, tid) {
                bitmask[id >> 5] |= 1u32 << (id & 31);
            }
        }
    }
}

/// Shared cache of compiled grammars (`src/text/grammar.h`).
pub struct GrammarCache {
    entries: Mutex<HashMap<OutputConstraint, Arc<CompiledGrammar>>>,
}

impl Default for GrammarCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GrammarCache {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn get_or_compile(
        &self,
        constraint: &OutputConstraint,
    ) -> TextResult<Arc<CompiledGrammar>> {
        if let Some(cached) = self.entries.lock().get(constraint).cloned() {
            return Ok(cached);
        }
        let compiled = Arc::new(CompiledGrammar::compile(constraint)?);
        let mut guard = self.entries.lock();
        let entry = guard
            .entry(constraint.clone())
            .or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry))
    }
}
