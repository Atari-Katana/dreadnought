# CLI Reference

All CLI parsers enforce TOML configuration files (`--config FILE`) overridden by explicit CLI flags.

## 1. `infernix`

Single-shot or interactive prompt/chat inference:

```bash
infernix <model.infernix> (--prompt TEXT | --messages FILE.json) [options]
```

Key options:
- `--config FILE`: TOML config reading top-level + `[cli]` keys
- `--max-new N`, `--max-context N|auto`, `--kv-capacity N|auto`
- `--kv-dtype bf16|int8|fp8|nvfp4|k8v4|vq2|k4v2|bf16p`, `--logits-dtype fp32|bf16`
- `--prefill-chunk N`, `--device N`
- `--spec none|off|auto|mtp|dflash|dflash2|dspark|dspine`, `--draft-tokens N|auto`, `--ngram-draft-tokens N`
- `--fast-path NAME`, `--no-fast-path NAME`
- `--grammar FILE`, `--json-schema FILE`, `--regex PAT`, `--choice STR`, `--json-object`
- `--lora DIR`, `--ablate FILE`, `--dynamic-ablation on|off`
- `--temperature F`, `--top-k N`, `--top-p F`, `--min-p F`, `--presence-penalty F`, `--frequency-penalty F`, `--seed N`, `--greedy`
- `--stop-token-id N`, `--stop-string S`, `--reproducible`, `--raw-output`, `--print-token-ids`, `--log-colours on|off`

## 2. `infernix-serve`

```bash
infernix-serve <model.infernix> [--plan FILE|-] [options]
```

Includes `--plan FILE|-`, `--host`, `--port`, `--api-key`, `--model-id`, `--causal-scoring`, `--max-concurrency N`, `--decision-lanes N`, `--max-pending-requests N`, `--max-request-bytes N`, `--prefix-reuse on|off`, `--prefix-cache-file FILE`, `--request-log-jsonl FILE`, and shared engine options (`--config`, `--max-context`, `--kv-capacity`, `--kv-dtype`, `--logits-dtype`, `--prefill-chunk`, `--device`, `--spec`, `--draft-tokens`, `--ngram-draft-tokens`, `--lora`, `--ablate`, `--dynamic-ablation`, `--fast-path`, `--no-fast-path`, `--reproducible`).

## 3. `infernix-launcher`

```bash
infernix-launcher [--host ADDR] [--port N] [--data-dir DIR] [--serve FILE] [--ui-dir DIR] [--ablate-tool DIR] [--no-browser] [--version]
```

## 4. `infernix-perplexity`

```bash
infernix-perplexity <model.infernix> (--text FILE | --corpus FILE) [--context N] [--stride N] [--prefill-chunk N] [--kv-dtype K] [--logits-dtype fp32|bf16] [--device N] [--quick] [--output FILE]
```

## 5. `infernix-certify`

```bash
infernix-certify reference <model.infernix> --text FILE --out REF.json [--format iqs|llama-kld] [--context N] [--chunks N] [--top-k N] [--device N] [--threads N]
infernix-certify prefill|decode|verify <model.infernix> --reference REF.json [--out PREFIX] [--kv-dtype K] [--logits-dtype fp32|bf16] [--reproducible] [--device N] [--threads N]
infernix-certify llama-base <model.infernix> --out FILE (--text FILE | --tokens-from BASE) [--context N] [--chunks N] [--kv-dtype K] [--logits-dtype fp32|bf16] [--device N] [--threads N]
infernix-certify llama-compare --llama-base FILE --logits OTHER --out PREFIX
infernix-certify llama-rows --llama-base FILE --rows FILE|- --out PREFIX [--chunks N] [--stride S] [--round-logits bf16|none [--softcap C]] [--label STR]
```

- `llama-base` writes a `llama.cpp`-compatible `_logits_` binary base file (`--format llama-kld` on `reference` is an alias).
- `llama-compare` compares two `_logits_` base files position-by-position (`kld`, `p_diff`, `same_top`, `nll`, `nll_base`, `kld_top`) and writes `<PREFIX>.summary.txt`, `<PREFIX>.positions.csv`, and `<PREFIX>.json`.
- `llama-rows` scores a raw FP32 logit stream (file or `-` stdin) against a `_logits_` base with optional `--stride`, `--chunks`, `--round-logits bf16`, and `--softcap C`.

## 6. `infernix-tools`

- `inspect <artifact.infernix> [--json]`
- `validate <artifact.infernix>`
- `convert-safetensors --input-dir DIR --output OUT.infernix [--shard-mib N] [--dtype bf16|fp32|fp8|q8|q4|nvfp4]` (two-pass streaming conversion; `--dtype` quantizes eligible 2D weights while keeping 1D tensors and embeddings dense)
- `gen-config <artifact.infernix> --out FILE.toml [--device N]`
- `bench-gpu [--device N] [--m M] [--n N] [--k K] [--iters N]`
- `digest <artifact.infernix> [--prompt TEXT] [--max-new N] [--device N]`
