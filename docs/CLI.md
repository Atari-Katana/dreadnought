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
- `--grammar FILE`, `--json-schema FILE`, `--regex PAT`, `--choice STR`, `--json-object`
- `--lora DIR`, `--ablate FILE`, `--dynamic-ablation on|off`
- `--temperature F`, `--top-k N`, `--top-p F`, `--min-p F`, `--seed N`, `--greedy`
- `--stop-token-id N`, `--stop-string S`, `--reproducible`, `--raw-output`, `--print-token-ids`, `--log-colours on|off`

## 2. `infernix-serve`

```bash
infernix-serve <model.infernix> [--plan FILE|-] [options]
```

Includes `--host`, `--port`, `--api-key`, `--model-id`, `--causal-scoring`, `--max-concurrency N`, `--decision-lanes N`, `--max-pending-requests N`, `--max-request-bytes N`, `--prefix-reuse on|off`, `--prefix-cache-file FILE`, `--request-log-jsonl FILE`, and shared engine options.

## 3. `infernix-launcher`

```bash
infernix-launcher [--host ADDR] [--port N] [--data-dir DIR] [--serve FILE] [--ui-dir DIR] [--ablate-tool DIR] [--no-browser] [--version]
```

## 4. `infernix-perplexity`

```bash
infernix-perplexity <model.infernix> (--text FILE | --corpus FILE.json) [--context N] [--stride N] [--kv-dtype K] [--logits-dtype fp32|bf16] [--quick] [--output FILE]
```

## 5. `infernix-certify`

```bash
infernix-certify reference <model.infernix> --text FILE --out REF.json [--context N] [--top-k N]
infernix-certify prefill|decode|verify <model.infernix> --reference REF.json [--out PREFIX] [--kv-dtype K] [--reproducible]
```

## 6. `infernix-tools`

- `inspect <artifact.infernix> [--json]`
- `validate <artifact.infernix>`
- `convert-safetensors --input-dir DIR --output OUT.infernix [--shard-mib N]`
- `gen-config <artifact.infernix> --out FILE.toml [--device N]`
- `bench-gpu [--device N] [--m M] [--n N] [--k K] [--iters N]`
- `digest <artifact.infernix> [--prompt TEXT] [--max-new N] [--device N]`
