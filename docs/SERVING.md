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
| `GET /v1/models`, `/v1/models/{id}` | If `--api-key` set | Served model metadata (also under `/v1/v1/...`) |
| `POST /v1/chat/completions` | If `--api-key` set | OpenAI Chat Completions (sync + SSE + constraints) |
| `POST/GET/DELETE /v1/responses*` | If `--api-key` set | OpenAI Responses API + bounded store + cancel + compact + WS 426 |
| `POST /v1/messages`, `/v1/messages/count_tokens` | If `--api-key` set | Anthropic Messages API (sync + SSE + `request-id`) |
| `POST /v1/decide`, `/v1/systemone` | If `--api-key` set | Single-step option probability evaluation (dispatches decision priority) |
| `POST /v1/score` | If `--api-key` set | Causal NLL & perplexity (requires `--causal-scoring`) |

When `--causal-scoring` is enabled, generation routes (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decide`) return HTTP `501 generation_not_enabled`.
