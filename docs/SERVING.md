# HTTP Serving Guide (`infernix-serve`)

`infernix-serve` embeds `infernix_serving`'s Axum router backed by a multi-lane `Engine`.

## Hardware Sizing (`--plan`)

Before loading multi-gigabyte checkpoints, inspect predicted VRAM/RAM budgets without allocating weights:

```bash
infernix-serve model.infernix --kv-capacity auto --plan -
```

Exit code `0` means `fits: true`; exit code `2` indicates requested KV/context exceeds VRAM or `max_position_embeddings`.

## Configuration Precedence (`[serve]`)

A shared TOML config file supports top-level keys alongside `[cli]` and `[serve]` tables. `[cli]` options are ignored by `infernix-serve`, and CLI flags always override TOML values:

```toml
model = "/models/qwen3.5.infernix"
kv_dtype = "fp8"

[serve]
host = "127.0.0.1"
port = 8080
max_concurrency = 2
prefix_reuse = "on"
```

## Endpoints Overview

| Route | Auth Required | Behavior |
|---|---|---|
| `GET /health` | No | Server & engine liveness JSON |
| `GET /metrics` (`?format=json`) | No | Prometheus text (`infernix_requests_completed_total`, etc.) or JSON |
| `GET /monitor` | If `--api-key` set | Active slots & runtime stats |
| `GET /slots` (`?fail_on_no_slot=1`) | If `--api-key` set | Per-lane slot status array |
| `GET /v1/models`, `/v1/models/{id}` | If `--api-key` set | Served model metadata (Note: all `/v1/*` routes are also mirrored under `/v1/v1/*`; `/v1/models` includes `max_model_len` & `architecture`) |
| `POST /v1/chat/completions` | If `--api-key` set | OpenAI Chat Completions (sync + SSE + constraints + tool calls + `ToolLoopGuard`) |
| `POST/GET/DELETE /v1/responses*` | If `--api-key` set | OpenAI Responses API + bounded store + cancel + compact (returns extracted items verbatim) + tool calls + WS 426 |
| `POST /v1/messages`, `/v1/messages/count_tokens` | If `--api-key` set | Anthropic Messages API (sync + SSE + `request-id` + tool use + deferred tool search + citations) |
| `POST /v1/decide`, `/v1/systemone` | If `--api-key` set | Single-step option probability evaluation (dispatches decision priority) |
| `POST /v1/score` | If `--api-key` set | Causal NLL & perplexity (requires `--causal-scoring`) |

When `--causal-scoring` is enabled, generation routes (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decide`) return HTTP `501 generation_not_enabled`. Overflowing integer limits (`max_tokens`, `max_output_tokens`, `top_k`) are rejected with HTTP `400`.

## Tool Calling, `ToolLoopGuard` & Deferred Tool Search

- **Template Normalization & Tool Parsing** (`prompt_bridge.rs`, `tool_calls.rs`): Tool schemas (`tools`) and prior tool-call/result turns (`tool_calls`/`tool`, Responses `function_call`/`function_call_output`, Anthropic `tool_use`/`tool_result`) are normalized into the Jinja2 chat template. Model text is parsed (`parse_tool_calls`) across `<tool_call>...</tool_call>`, fenced code blocks, and inline JSON objects against allowed tool names with JSON argument canonicalization.
- **Sync & SSE Tool Deltas**:
  - OpenAI Chat (`/v1/chat/completions`): emits `tool_calls` arrays in sync responses and `emit_chat_sse_tool_calls` deltas in SSE streams.
  - OpenAI Responses (`/v1/responses`): emits `function_call` output items (`format_openai_responses_output`) and `emit_responses_sse_output` events with monotonic `sequence_number` and `response.function_call_arguments.delta`.
  - Anthropic Messages (`/v1/messages`): emits `tool_use` content blocks (`format_anthropic_tool_use_blocks`) and `emit_anthropic_tool_use_sse` `input_json_delta` events (falling back safely to `"{}"` on invalid non-object argument payloads).
  - Tool calls are returned to the caller for external execution (client-driven multi-turn loop); external tools are not executed automatically in a server-side loop (aside from Anthropic deferred `tool_search_tool_*` resolution).
- **`ToolLoopGuard`** (`tool_calls.rs`): Enabled by default (`max_identical_repeats = 3`, `max_tool_turns = 16`, `max_cycle_period = 4`; disable per-request via `"tool_loop_guard": false`). Canonicalizes tool names, arguments (depth-capped at 64 in `canonical_json_value`), and tool outputs per turn so repeated identical calls or period-`p` cycles are stopped cleanly without false-triggering on polling tools whose outputs change.
- **Deferred Tool Search** (`tool_search.rs`, `prompt_bridge.rs`): `partition_deferred_tools` separates `defer_loading: true` tools, reactivates tools referenced in `tool_search_tool_result` / `tool_result` (`tool_reference`), and synthesizes schemas for `tool_search_tool_regex_*` and `tool_search_tool_bm25_*` using a bounded Thompson-NFA regex matcher (`CompiledToolRegex`, 4096-instruction budget, `(?i)`/`(?m)`/`(?s)` flags, `^`/`$` anchors) and Okapi BM25 (`bm25_tokens` camelCase splitting + plural trimming).

## Anthropic Document Citations (`citations.rs`)

- `extract_and_lower_documents` extracts `type: "document"` blocks (`source.type == "text"` and `source.type == "content"`), splits text into sentences (`split_sentences`, `MAX_SENTENCE_CODE_POINTS = 1_000`), and injects `[idx]` source markers when `citations.enabled` is `true`.
- `apply_citations` resolves `<cite ids="...">...</cite>` and `[cite:...]` references into `char_location` or `content_block_location` citation metadata (`to_anthropic_content_blocks`) for sync responses and `citations_delta` SSE events (`emit_cited_sse`).
