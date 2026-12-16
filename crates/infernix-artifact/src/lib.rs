//! Infernix v3 container reader/writer, directory schema validator,
//! persistent format codecs, Safetensors loader, PEFT LoRA loader, and
//! ablation sidecar reader.

pub mod ablate_sidecar;
pub mod beacon_sidecar;
pub mod codec_decode;
pub mod codec_decode_experts;
pub mod error;
pub mod formats;
pub mod framing;
pub mod json_strict;
pub mod peft_lora;
pub mod reader;
pub mod safetensors;
pub mod schema;
mod schema_objects;
mod schema_parse;
pub mod writer;

pub use error::{ArtifactError, ArtifactResult};
