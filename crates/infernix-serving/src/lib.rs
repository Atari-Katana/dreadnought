//! Native Rust HTTP serving crate exposing OpenAI Chat/Responses, Anthropic Messages,
//! Infernix `/v1/decide`, `/v1/score`, `/metrics`, `/monitor`, `/slots`, and `/health`.

pub mod anthropic_messages;
pub mod auth_cors;
pub mod beacon_params;
pub mod citations;
pub mod compact;
pub mod decide;
pub mod error;
pub mod metrics;
pub mod openai_chat;
pub mod openai_responses;
pub mod prompt_bridge;
pub mod responses_store;
pub mod score_route;
pub mod server;
pub mod stream_decode;
pub mod tool_calls;
pub mod tool_search;
pub mod tool_search_bm25;
