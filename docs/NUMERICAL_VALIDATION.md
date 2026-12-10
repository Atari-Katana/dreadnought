# Numerical Validation

All mathematical operations executed on GPU via `infernix-ops`, model/drafter forward pipelines in `infernix-models`, quantization codecs in `infernix-tools`, and KLD comparisons in `infernix-certify` are validated against independent pure-Rust FP64 CPU reference implementations (no self-consistent/mocked tolerances).

## Validated Kernel & Operator Suites (`crates/infernix-ops/tests/`)

- **`ops_elementwise_norm_rope.rs`**:
  - Residual add, SiLU*gate, Sigmoid*gate, RMSNorm (zero-centered & biased), fused RMSNorm+QKV/RoPE epilogue, partial RoPE (NeoX & GPT-J pairing), YaRN inverse-frequency scaling, MRoPE section indexing.
- **`ops_attention_gdn_sampling.rs`**:
  - GQA flash prefill & multi-format decode across all KV formats (`BF16`, `INT8 group64`, `FP8 e4m3 row256`, `NVFP4`, `K8V4`, `VQ2`, `K4V2`, `BF16 packed`), Gated DeltaNet recurrent state update & step-state rollback, Softmax, Top-K/Top-P/Min-P/Penalties/Gumbel-max sampling.
- **`ops_adapters_and_mix.rs`**:
  - MoE top-K router softmax + expert weighted scatter/reduce, PEFT LoRA low-rank add, `ablate-direction-v3` orthogonal projection removal, Inkling2 `stream_mix` update.
- **`ops_linear_quantized.rs`**:
  - Quantized `linear` GEMM across all 6 weight format families (`Bf16`, `RowSplit` Q2/Q4/Q5/Q6/Q8, `RowScale` FP8 BF16/F32, `BlockScaleK16M128x4` NVFP4/NVFP4_MUL, `G32ScaleRows16` MXFP8, `Rg16` NVFP4) across `M=1` and `M=5` for both `LinearOutDType::F32` and `LinearOutDType::Bf16`.
- **`ops_linear_tiled.rs`** (3/3 tests passing on RTX 5060 Ti):
  - Inline PTX `mma.sync.aligned.m16n8k16` BF16 Tensor Core GEMM (`linear_bf16_tiled_kernel`) validated across 175 shapes (`M` in `[1..64]`, `N` in `[8..512]`, `K` in `[16..1024]`) plus tiny/unaligned shapes (`N < 8`, `K < 16`, odd `K`, `+2B`/`+4B` non-16B-aligned pointers) vs FP64 oracle: `max_abs_f32=0.000e0`, `max_rel_f32=0.000e0`, `max_abs_bf16=4.844e-1`, `max_rel_bf16=3.891e-3`.
  - Timed `M=32, N=4096, K=4096` check: `50.82 us` (`21.13 TFLOPS`) vs `686.09 us` (`1.57 TFLOPS`) for `linear_row.cu` (`13.50x` speedup, `max_diff=0.000e0`).
- **`ops_kv_quant.rs`**, **`ops_linear_tc_and_fused.rs`**, **`ops_mixer_ggml_lossless.rs`**:
  - All 8 `KvCacheStorage` profiles (`kv_cache_append_quant` + `paged_softmax_attention_quant`), `M < 8` `linear_bf16_gemv_vec4`, quantized Tensor Core `linear_quant_tiled_tc` (`Fp8Row`, `Fp8G32E8M0`, `RowSplit`, `Nvfp4`), fused `linear_{add,pair,swiglu}`, fused mixer projections (`attn`/`gdn`/`hc`/`ple`), all 13 GGML block layouts (`ggml_linear_bf16` + `ggml_embed_bf16`), and bit-identical 0-ULP deterministic `lossless_{linear,attention,gated_delta_rule}` validated on RTX 5060 Ti vs independent FP64 CPU references.

## Model, Drafter & Quantization Numerical Checks

- **Target Model Logit Oracles**: `qwen3_5_gpu`, `qwen4_gpu`, and `inkling2_vision_gpu` compare full multi-layer GPU prefill & multi-step decode logits against independent FP64 CPU forward reference passes.
- **Neural Drafter Oracles (`drafter_gpu`, 5/5 passing)**: Validates GPU logits, selected tokens, edge scores, `rank=512` sliding window (`cl > win`), and end-to-end GDN/KV/drafter snapshot rollback parity for `Mtp`, `DFlash2`, `DSpark`, and `DSpine` against independent FP64 CPU references, plus `UnsupportedArchitecture` rejections for vanilla `DFlash` and Qwen4 `Mtp`.
- **Quantized Artifact Conversion (`tools_e2e::quantize_safetensors_codecs_and_gpu_linear_e2e`)**: Validates `convert-safetensors --dtype fp8|q8|q4|nvfp4` payloads via CPU `f64` decoders (`decode_fp8_row_scale_f64`, `decode_row_split_f64`, `decode_nvfp4_block_scale_f64`) and live GPU `linear` execution against FP64 matrix-multiply references.

## Certification & `llama.cpp` KLD Parity (`infernix-certify`)

- **IQS-2 Top-K KL & Flip Rate**: `infernix-certify reference` + `verify` cross-check on RTX 5060 Ti confirmed exact top-K KL self-consistency (`mean_kl = -1.84e-18`, `top1_flip_rate = 0.0`).
- **`llama.cpp` `_logits_` KLD Parity (`llama_kld.rs`, `llama_kld_test.rs` 5/5 passing)**: Validates `_logits_` binary base roundtrip and row padding (`BaseReader`/`BaseWriter`), corrupt/truncated/overflow header rejection, exact ties-to-even `round_to_bf16` and `round_to_bf16_under_softcap`, per-position `kld` / `p_diff` / `same_top` / `nll` / `nll_base` / `kld_top` vs FP64 softmax oracle, and CLI E2E execution (`llama-compare`, `llama-rows` with `--stride`, `--chunks`, `--round-logits bf16`, `--softcap`).
- **Deterministic Reproducibility**: `infernix-tools digest` executed twice in separate release processes on RTX 5060 Ti produced identical SHA-256 token digests (`d622bf8a4179743e951d80f996f5d7cbca64af672415fb04ea7afce7a9f1173d`).
