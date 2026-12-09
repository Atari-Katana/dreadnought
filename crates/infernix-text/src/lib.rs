//! Native Rust text processing: Qwen/Qwen4/Inkling byte-level BPE tokenizers,
//! Jinja2 chat template engine, JSON Schema validator/compiler, and constrained output grammars.

pub mod error;
pub mod gbnf;
mod gbnf_parse;
pub mod grammar;
pub mod jinja;
pub mod json_schema;
mod regex_grammar;
pub mod tokenizer;
pub mod tokenizer_bytes;
mod tokenizer_parse;

pub use error::{TextError, TextResult};
