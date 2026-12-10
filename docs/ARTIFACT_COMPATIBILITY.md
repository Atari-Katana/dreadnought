# Artifact Compatibility

## `.infernix` / `.ninfer` v3 Container

Implemented in `crates/infernix-artifact`:

- **Single-File & Multi-Part Sharded**: Reads and writes `NINFER\0\x03` entry headers and `NINPRT\0\x03` continuation shards with 4096-byte payload alignment, strict JSON directory validation, bounds checking, overlap detection, and `ObjectHandle` lookup.
- **Directory Schema Parity**: Preserves `components` (`text`, `vision`, `drafter`, etc.), `objects` (tensors + embedded raw resources such as `tokenizer.json`), `bindings`, `uses` (including activation policies `a16_only`, `allow_a8`, `allow_a4`), `files`, `metadata`, `provenance`, and `companion` flags.
- **Legacy v2 Rejection**: Legacy v2 files (`NINFER\0\x02`) are explicitly detected and rejected with `UnsupportedVersion` rather than silently misparsed.

## Supported Weight Codecs & Layouts

- `BF16` / `FP32` / `FP16` dense contiguous layouts
- Row-split quantized dense formats: `Q2`, `Q4` (`iq4_nl`), `Q5`, `Q6`, `Q8`
- `FP8` (`fp8_e4m3fn` `RowScale` and `G32ScaleRows16` E8M0)
- `NVFP4` (`BlockScaleK16M128x4`, `Rg16`, dense & MoE expert banks)

## Auxiliary Resources

- **Safetensors Checkpoints**: Full 15-dtype Safetensors header parser, bounds/overlap validation, and `infernix-tools convert-safetensors` two-pass streaming converter (`bf16|fp32|fp8|q8|q4|nvfp4`) supporting both raw Hugging Face `Qwen3_5*` checkpoints (nested `text_config`, `q_proj` head-interleaved gate split, `in_proj_qkv` split, 3D `conv1d` transpose, `A_log`/`dt_bias` FP32 promotion, canonical v3 `uses` emission, fused-parent `parts`/`range` packing for `gate+up` and contiguous mixer/router groups, and resource normalization/bundling) and Infernix-normalized directories (`qwen3_5`, `qwen4`, `inkling2`).
- **PEFT LoRA Directories**: `adapter_config.json` + `adapter_model.safetensors` reader.
- **Ablation Sidecars**: `ablate-direction-v3` Safetensors direction bank reader.
- **Launcher Persistent Files**: `infernix-launcher.json`, `usage.json`, `events.jsonl`, `chats/*.json`, and prefix cache persistence snapshots (`prefix_persist.rs`).
