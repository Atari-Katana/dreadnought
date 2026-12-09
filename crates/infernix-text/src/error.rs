//! Error taxonomy for tokenization, chat templates, JSON Schema, and constrained grammar compilation.

use thiserror::Error;

/// Result alias for `infernix-text` operations.
pub type TextResult<T> = Result<T, TextError>;

/// Errors returned by tokenizers, Jinja templates, or grammar constraints.
#[derive(Debug, Error)]
pub enum TextError {
    /// Malformed or incompatible HuggingFace `tokenizer.json` / encoding error.
    #[error("tokenizer error: {0}")]
    InvalidTokenizer(String),

    /// Chat template parse or evaluation failure.
    #[error("template error: {0}")]
    TemplateError(String),

    /// Grammar, regex, or JSON Schema compilation error with optional JSON Pointer.
    #[error("{}", format_grammar_err(.pointer, .message))]
    GrammarError {
        pointer: Option<String>,
        message: String,
    },

    /// Token budget, recursion, or state limit exceeded.
    #[error("limit exceeded: {0}")]
    LimitExceeded(String),
}

fn format_grammar_err(pointer: &Option<String>, message: &str) -> String {
    match pointer {
        Some(ptr) => format!("grammar error at '{ptr}': {message}"),
        None => format!("grammar error: {message}"),
    }
}
