# Model Support

All supported model families are implemented in `crates/infernix-models` and executed on GPU via `crates/infernix-ops` and `crates/infernix-runtime`.

## Supported Architectures

| Architecture String | Family | Execution Mechanism | Test Status |
|---|---|---|---|
| `Qwen3_5ForCausalLM` | Qwen 3.5 Dense | Hybrid Gated DeltaNet (`linear_attention`) + Full GQA with gate & partial MRoPE | GPU forward & prefill/decode oracle (`qwen3_5_gpu`) + runtime e2e + HTTP e2e + launcher e2e |
| `Qwen3_5MoeForCausalLM` | Qwen 3.5 MoE | Hybrid GDN + sparse routed/shared MoE | GPU forward oracle (`qwen3_5_gpu`) |
| `Qwen4MoeForCausalLM` | Qwen 4 MoE | Routed/shared MoE + YaRN/MRoPE + optional MTP head | GPU forward & MTP logit oracle (`qwen4_gpu`) |
| `Inkling2ForCausalLM` | Inkling 2 Loop | 4-stage recurrent loop (`loop_adapter` / `stream_mix`), alternating sliding-window/global attention, logit softcap, routed MoE | GPU forward & loop state oracle (`inkling2_gpu`) |

## Model Adapters & Extensions

- **PEFT LoRA Adapters**: Safetensors LoRA rank projection (`lora_a`/`lora_b`, alpha scaling, active adapter masking) verified numerically on GPU (`ops_adapters_and_mix`, model adapter tests).
- **Ablation Sidecars (`ablate-direction-v3`)**: Per-layer directional ablation vectors with static or dynamic per-request toggle (`apply_ablate`).
- **Vision Preprocessing & Projection**: Image decode/resize/patchify (`infernix-media`) and vision patch embedding merge (`vision.rs`).
- **Expert Offloading & Striping**: Host LFRU expert frame cache (`expert_offload.rs`, `expert_frames.rs`) for wide MoE models exceeding GPU VRAM.

Note: All neural forward tests to date use deterministically synthesized v3 artifacts matching the exact tensor geometries and config schemas; testing against multi-GB HuggingFace checkpoints is documented in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).
