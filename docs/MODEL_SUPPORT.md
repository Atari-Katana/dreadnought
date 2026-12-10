# Model Support

All supported model families and neural speculative drafters are implemented in `crates/infernix-models` and executed on GPU via `crates/infernix-ops` and `crates/infernix-runtime`.

## Supported Target Architectures

| Architecture String | Family | Execution Mechanism | Test Status |
|---|---|---|---|
| `Qwen3_5ForCausalLM` | Qwen 3.5 Dense | Hybrid Gated DeltaNet (`linear_attention`) + Full GQA with gate & partial MRoPE | GPU forward & prefill/decode oracle (`qwen3_5_gpu`) + `drafter_gpu` + runtime e2e + HTTP e2e + launcher e2e |
| `Qwen3_5MoeForCausalLM` | Qwen 3.5 MoE | Hybrid GDN + sparse routed/shared MoE | GPU forward oracle (`qwen3_5_gpu`) |
| `Qwen4MoeForCausalLM` | Qwen 4 MoE | HyperConnections + PLE/N-gram hash + GDN/FullAttn + routed/shared MoE + YaRN/MRoPE | GPU forward oracle (`qwen4_gpu`) |
| `Inkling2ForCausalLM` | Inkling 2 Loop | 4-stage recurrent loop (`loop_adapter` / `stream_mix`), alternating sliding-window/global attention, logit softcap, routed MoE | GPU forward & loop state oracle (`inkling2_vision_gpu`) |

## Neural Speculative Drafters (`drafter_*.rs` & `drafter_gpu`)

`DrafterModel` (`drafter_weights.rs`, `drafter_config.rs`, `drafter_forward.rs`, `drafter_block.rs`, `drafter_tail.rs`, `drafter_kernels.rs`, `drafter_taps.rs`, `drafter_taps_ext.rs`) supports loading companion or embedded drafter components and executing on GPU with target hidden-tap extraction and KV/GDN/drafter snapshot rollback inside `Engine` (`model_program.rs`, `lane_exec.rs`):

| Drafter Kind | CLI `--spec` | Execution Architecture | Status & Notes |
|---|---|---|---|
| `Mtp` (Qwen3.5) | `mtp` | Single-layer gated attention + dense/MoE FFN MTP block | GPU forward & multi-step propose verified vs FP64 oracle (`drafter_gpu`) |
| `DFlash2` | `dflash2` | Block-parallel draft backbone + target hidden taps + dynamic grouped conv (`dflash_conv_op_bf16`) + low-rank predecessor/successor codebook selector | GPU forward & selector verified vs FP64 oracle (`drafter_gpu`) |
| `DSpark` | `dspark` | Block-parallel draft backbone + `f_ring` feature weights + mask embedding + Markov GRU & logit fold (`dspark_gru_*`, `dspark_logits_f32`) | GPU forward & propose verified vs FP64 oracle (`drafter_gpu`) |
| `DSpine` | `dspine` | Block-parallel draft backbone + low-rank sparse-bridge read/write (`tg_table`, `dspine_refine_step_f32`) | GPU forward, `rank=512` sliding window (`cl > win`), & E2E GDN/KV/drafter rollback parity verified (`drafter_gpu`) |
| `DFlash` (vanilla) | `dflash` | — | Explicitly rejected with `ModelError::UnsupportedArchitecture` (`use DFlash2`) |
| `Mtp` (Qwen4) | `mtp` on Qwen4 | — | Explicitly rejected with `ModelError::UnsupportedArchitecture` (target Qwen4 MTP uses HyperConnections/MoE) |

## Model Adapters & Extensions

- **PEFT LoRA Adapters**: Safetensors LoRA rank projection (`lora_a`/`lora_b`, alpha scaling, rsLoRA, `rank_pattern`/`alpha_pattern`) verified numerically on GPU (`ops_adapters_and_mix`, model adapter tests).
- **Ablation Sidecars (`ablate-direction-v3`)**: Per-layer directional ablation vectors with static or dynamic per-request toggle (`apply_ablate`).
- **Vision Preprocessing & Projection**: Image decode/resize/patchify (`infernix-media`) and vision patch embedding merge (`vision.rs`).
- **Expert Offloading & Striping**: Host LFRU expert frame cache (`expert_offload.rs`, `expert_frames.rs`) for wide MoE models exceeding GPU VRAM.

Note: All neural forward and drafter tests to date use deterministically synthesized v3 artifacts matching the exact tensor geometries and config schemas; testing against multi-GB HuggingFace checkpoints is documented in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).
