# Numerical Validation

All mathematical operations executed on GPU via `infernix-ops` and model forward pipelines in `infernix-models` are validated against independent pure-Rust FP64 CPU reference implementations (no self-consistent/mocked tolerances).

## Validated Kernel & Operator Suites (`crates/infernix-ops/tests/`)

- **`ops_elementwise_norm_rope.rs`**:
  - Residual add, SiLU*gate, Sigmoid*gate, RMSNorm (zero-centered & biased), fused RMSNorm+QKV/RoPE epilogue, partial RoPE (NeoX & GPT-J pairing), YaRN inverse-frequency scaling, MRoPE section indexing.
- **`ops_attention_gdn_sampling.rs`**:
  - GQA flash prefill & multi-format decode across all KV formats (`BF16`, `INT8 group64`, `FP8 e4m3 row256`, `NVFP4`, `K8V4`, `VQ2`, `K4V2`, `BF16 packed`), Gated DeltaNet recurrent state update & step-state rollback, Softmax, Top-K/Top-P/Min-P/Penalties/Gumbel-max sampling.
- **`ops_adapters_and_mix.rs`**:
  - Quantized `linear` GEMM across all weight formats (`Bf16`, `Q4/Q8`, `Fp8Row`, `Fp8G32E8M0`, `Nvfp4`, `Nvfp4Mul`), MoE top-K router softmax + expert weighted scatter/reduce, PEFT LoRA low-rank add, `ablate-direction-v3` orthogonal projection removal, Inkling2 `stream_mix` update.

## Model & Runtime Numerical Checks

- **Model Logit Oracles**: `qwen3_5_gpu`, `qwen4_gpu`, and `inkling2_gpu` compare full multi-layer GPU prefill & multi-step decode logits against independent FP64 CPU forward reference passes.
- **Causal Scoring & Certification**: `infernix-certify reference` + `verify` cross-check on RTX 5060 Ti confirmed exact top-K KL self-consistency (`mean_kl = -1.84e-18`, `top1_flip_rate = 0.0`).
- **Deterministic Reproducibility**: `infernix-tools digest` executed twice in separate release processes on RTX 5060 Ti produced identical SHA-256 token digests (`d622bf8a4179743e951d80f996f5d7cbca64af672415fb04ea7afce7a9f1173d`).
