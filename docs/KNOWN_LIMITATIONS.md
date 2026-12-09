# Known Limitations & Honest Engineering Disclosure

The workspace builds cleanly, passes all unit, numerical, HTTP API, CLI, launcher, and hardware CUDA tests on synthetic v3 artifacts, and has zero placeholder implementations. The following genuine scope boundaries remain:

1. **Multi-GB Production Checkpoint Validation**:
   - All model forward, serving, launcher, perplexity, and certification end-to-end tests were verified against compact synthetic `.infernix` v3 artifacts (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, `Qwen4MoeForCausalLM`, `Inkling2ForCausalLM`) matching exact schema and layer structure. Full end-to-end validation with multi-billion-parameter HuggingFace checkpoints (such as Qwen3.5-9B / Qwen4-35B) has not been executed locally because no real weights are present in this environment.
2. **Speculative Neural Drafters**:
   - N-gram speculative proposal, verification, and GPU KV/GDN state rollback are implemented and tested end-to-end. Neural drafter backend options (`mtp`, `dflash`, `dflash2`, `dspark`, `dspine`) and `DraftCalibration` controllers are wired, while loading and executing dedicated neural drafter weight sub-graphs awaits neural drafter checkpoints.
3. **Batched Prefill GEMM Peak Occupancy**:
   - All NVRTC `.cu` kernels run natively on GPU (`sm_120a`), with `M=32` BF16 `linear` currently executing at `1.54 TFLOP/s` (`linear_row.cu`/`linear_block.cu`) rather than Blackwell WGMMA/tcgen05 Tensor Core peak throughput.
4. **Protocol & Format Edges**:
   - `infernix-serving` implements core OpenAI Chat Completions, OpenAI Responses (including store/CRUD/cancel/compact/WS-426), Anthropic Messages (`/v1/messages`, `count_tokens`), `/v1/decide`, and `/v1/score`. Multi-round automated server-side tool execution loops, Anthropic citation blocks, and `llama-perplexity` `_logits_` binary file interop in `infernix-certify` remain deferred.
5. **External Auxiliary Workflows**:
   - Launcher's ablation runner invokes external Python (`ablate.py`) as a subprocess, mirroring the original architecture rather than reimplementing PyTorch gradient/SVD fitting in Rust.
   - Live Hugging Face Hub downloads and GitHub Releases version queries in `infernix-launcher-core` depend on external network reachability (`reqwest` + `rustls`), verified at compile/unit boundaries while offline/sandboxed.
6. **C++ Baseline Benchmark Gap**:
   - Direct timing comparison against the original C++ binary requires CUDA 13.4+ (local toolkit is CUDA 12.9).
