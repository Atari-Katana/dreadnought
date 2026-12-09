# API Compatibility & Client Integration

Both `infernix-serve` and `infernix-launcher` expose OpenAI- and Anthropic-compatible routes under `/v1` and `/v1/v1` (to handle clients whose configured base URL already includes `/v1`).

## OpenAI Compatibility

- **Chat Completions** (`POST /v1/chat/completions`): supports `messages`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream: true` (`chat.completion.chunk` + final usage chunk + `data: [DONE]`), and `response_format` (`json_object`, `json_schema`).
- **Responses API** (`POST /v1/responses`): supports `input` (string or item array), `instructions`, `max_output_tokens`, `store`, `stream: true` (`response.created`, `response.output_text.delta`, `response.completed`), `GET /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel`, `POST /v1/responses/input_tokens`, `POST /v1/responses/compact`, and HTTP `426 websocket_not_supported` for WebSocket `Upgrade: websocket` requests on `GET /v1/responses`.

## Anthropic Compatibility

- **Messages API** (`POST /v1/messages`): authenticates via `x-api-key` or `Authorization: Bearer`, sets `request-id` response header, supports `system`, `messages`, `max_tokens`, `stop_sequences`, `stream: true` (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`), and `POST /v1/messages/count_tokens`.

## Coding Tool Configuration

### Claude Code
```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:1234
export ANTHROPIC_API_KEY=inx-...
```
Use launcher **Model Routes** (`claude-*haiku* -> loaded`) so background fast-model pings stay on the loaded model without thrashing switches.

### OpenAI Codex CLI / Qwen Code / Copilot
```bash
export OPENAI_BASE_URL=http://127.0.0.1:1234/v1
export OPENAI_API_KEY=inx-...
```

### Zed Editor (Optional Router Mode)
Enable `llamacpp_api = true` in launcher settings to expose `/models/load` and `/models/unload`.
