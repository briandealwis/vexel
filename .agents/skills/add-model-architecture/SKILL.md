---
name: add-model-architecture
description: >-
  End-to-end runbook for bringing up a new GGUF or HuggingFace Safetensors model
  architecture in Vexel (standard transformers, Gemma/Llama/Qwen variants, hybrid
  SSM/MoE, hyper-connections, or looped AttnRes models). Use when adding support
  for a new GGUF `general.architecture` or HuggingFace `model_type`.
---

# Add Model Architecture to Vexel

Follow this sequence to avoid silent numerical mismatches, UMA OOMs, format-convention bugs, and model-specific architectural cruft.

## Step 1: Inspect the Actual Weights & Config First

Never guess tensor names, shapes, quantization formats, or norm conventions from papers alone. Run the bundled pure-stdlib inspector matching the format:

```bash
# GGUF (single or shard 1 of split GGUF)
python3 .agents/skills/add-model-architecture/scripts/inspect_gguf.py path/to/model.gguf

# HuggingFace Safetensors directory or file
python3 .agents/skills/add-model-architecture/scripts/inspect_safetensors.py path/to/model_dir
```

Check:
- **Dimensions:** `head_dim` (`attention.key_length` / `text_config.head_dim`) vs `hidden_size / num_attention_heads` — never assume they are equal; always use `cfg.EffectiveHeadDim()`.
- **Norm & SSM weight folding (GGUF):** If `inspect_gguf.py` shows RMSNorm weight means ≈ `+1.0` (not `0.0`) or `ssm_a` all negative, `convert_hf_to_gguf.py` already folded `+1.0` / `-exp(A_log)` — do **not** re-apply at runtime.
- **Quantization histogram:** Verify every GGUF `ggml_type` or safetensors dtype (`BF16`, `F16`, `F32`, `F8_E4M3` MXFP8, `U8` NVFP4) has CPU reference and Metal kernel support.
- **Tokenizer & stop-token metadata (HF):** Inspect `config.json`, `generation_config.json`, and `tokenizer_config.json` for multi-EOS ID arrays (`eos_token_id`) and `add_bos_token` (Qwen 2/3 must NOT prepend spurious BOS).
- **Large CPU-only tables** (e.g., >4 GB embeddings / PLE tables): keep strictly lazy CPU-only `mmap` (never wired into GPU `MTLResidencySet`).
- **Bundled drafters:** Check for auxiliary safetensors files outside `model.safetensors.index.json` (e.g., `mtp.safetensors` for DSpark/EAGLE).

## Step 2: Cross-Check Upstream Reference Semantics

Fetch the upstream reference (`llama.cpp` `src/models/<arch>.cpp` or HuggingFace `modeling_<arch>.py`) via `curl` (never Python `urllib`) and verify:
1. **RoPE:** `RoPENeox` (split-half vs interleaved), `rope_dim` (partial RoPE), `rope_freq_base`, and `rope_scaling` (`"llama3"` smooth / `"linear"` → `RoPEFreqScales` + `model.SetupRoPEFreqs()`).
2. **Attention quirks:** QK-Norm, `QueryPreAttnScalar`, `FinalLogitSoftCap`, `EmbedScale` (`sqrt(hidden)` on Gemma), alternating SWA (`layerIdx%2 == 0` = sliding window on Gemma 2), fused `[Q|gate]`, attention biases (Qwen 2).
3. **Recurrent / SSM mappings:** When `numVHeads > numKHeads`, GGML maps `kh = vh % numKHeads` (**modulo**, NOT integer division).
4. **MoE routing:** Softmax vs sigmoid, top-k renormalization floor, shared expert gating, stacked expert layout `[in, out, numExperts]`.
5. **Final head & tying:** Whether `output.weight` / `lm_head.weight` ties to token embeddings and whether final norm is standard `output_norm` or custom.

## Step 3: Wire Config, Capabilities & Zero-Copy Loader (Mechanism-First)

Follow Vexel's mechanism-naming rule — never scatter model brand names into shared interfaces or core files:
1. **Standard transformer stack (`BlockRuntime`)?**
   - If the model fits standard decoder layers (norms, QKV/GQA/SWA/QK-Norm, RoPE, SwiGLU/GeGLU/GELU MLP, optional DeltaNet linear-attention layers), configure it purely via flags in [config.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/config.go) — no new executor file needed!
   - Update capability-driven `requiredTensorNames` in [loader.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/loader.go) (GGUF) or [hf_safetensors.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/hf_safetensors.go) (Safetensors). Missing required tensors must fail with a clear error.
   - Verify `BlockScratchBytes` / `GPUKVArenaBytes` so large-vocab models never reserve multi-GB phantom logits arenas.
2. **Custom layer graph?**
   - Add a mechanism-named `ArchExecutor` (implementing `Name`, `NumCacheLayers`, `InitCache`, `Prewarm`, and a single `Forward(m, req)`) in `inference/runtime/exec_<mechanism>.go` and wire `ModelConfig.Executor()` in [config.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/config.go).
   - Add any new recurrent/conv state as a pluggable `RecurrentState` module in [recurrent_state.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/recurrent_state.go) registered via `cache.RegisterRecurrentState()` — this automatically wires `Reset`, `Truncate`, speculative checkpoint alloc/save/restore, and `Free`.
3. **Zero-copy `mmap` hygiene:**
   - Keep native quantized tensors zero-copy via `WrapMmap`, skip >64 MiB holes for CPU-only tables, skip eager prefaulting on >4 GB models, and ensure `(*ModelRuntime).Close()` releases all handles cleanly without double-`munmap`.

## Step 4: Implement CPU Reference Ops First, Then Metal Kernels

1. Declare capability-based op interfaces in [backend.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/backend.go) (never model-named interfaces).
2. Implement FP32 CPU reference ops in [inference/backend/cpu/](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/cpu) (retaining allocated slices in `CPUBackend.allocs` for GC safety).
3. Add Metal shaders + C wrappers in [metal_bridge_darwin.m](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/metal_bridge_darwin.m) and [metal_bridge.h](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/metal_bridge.h), placing Go bindings in a mechanism-named file (e.g. `ops_<mechanism>.go`). Group new pipelines in a compact `sync.Once` batch wired into `ArchExecutor.Prewarm()` (never call `ensureExtraPipelines()` on hot paths).
4. Write a CPU-vs-Metal unit parity test in `inference/backend/metal/*_ops_test.go` (`//go:build metal && darwin && cgo`, zero `import "C"`) covering `seqLen=1` and `seqLen>1`. Use realistic trained-scale fp16 values in synthetic quantized tests to avoid catastrophic cancellation.

## Step 5: Wire Unified Forward Pass & Speculative Rollback

1. Route all GPU KV-cached execution through `ForwardGPU(ForwardRequest)` (`Tokens`, `Pos`, `AllPositions`, `Greedy`, `RecordCkpt`, `ReturnHidden`, `MaxLayers`, `AuxOut`).
2. Enforce `m.gpuCache.ValidateAppend(pos, seqLen)` (bounds + `pos == cache.SeqLen()`) at the start of every full forward pass.
3. Fold `embedTokens` into the single `BeginBatch()` / `EndBatch()` command buffer with explicit `MemoryBarrier()` between every producer→consumer dependency.
4. For `seqLen > 1 && pos > 0` (multi-token continuation / speculative verify), attend causally across cached KV `[0..pos+t]` instead of calling `SDPAPrefill`, inserting a `barrier()` between `SDPAF16` iterations whenever `pos+t+1 > 64`.
5. If the model ships with a native multi-token drafter (e.g. DSpark/EAGLE), implement `runtime.BlockDrafter` (see the `speculative-decoding` skill) and hook it into `LoadNativeDrafter` in [drafter.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/drafter.go).

## Step 6: Validate End-to-End Before Optimizing

Run with `DEVELOPER_DIR=/Library/Developer/CommandLineTools`:
1. **CPU tests:** `go test -count=1 ./inference/pkg/gguf ./inference/pkg/safetensors ./inference/pkg/tokenizer ./inference/backend/cpu ./inference/runtime ./inference/scheduler ./inference/serve ./inference/cmd/vexel/...`
2. **Metal op parity:** `CGO_ENABLED=1 go test -count=1 -tags "metal darwin cgo" ./inference/backend/metal -run "Test<Mechanism>OpsParity"`
3. **Prefill vs sequential & rollback parity:** add a runtime test asserting `cosine >= 0.9999`, exact top-1 match between prefill and token-by-token decode, coherent greedy generation, and exact speculative rollback parity across partial/zero/full acceptance.
4. **CLI smoke & parity:** `./vexel --model path/to/model --stats generate --temperature 0 --max-tokens 32 --prompt "Hello"` (compare pure vs `--speculative`).
