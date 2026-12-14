# Vexel Agent Guide (`AGENTS.md`)

Distilled operational knowledge, architecture invariants, environment constraints, and hard-won lessons for working on Vexel (Apple Silicon Metal 4 / Metal 3 LLM inference engine in Go).

---

## 1. Build, Test & Environment (macOS 27 / Apple Silicon)

- **SDK / Linker Mismatch (`arm64e.x1-macos`):** On macOS 27 with Xcode 26 installed, invoking `go build`/`go test`/`clang` directly fails with `ld: tapi error: malformed file ... unknown architecture arm64e.x1-macos`. Always use `make` targets or explicitly prefix commands:
  ```bash
  DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 go test -tags "metal darwin cgo" ./...
  ```
- **No Offline Metal Toolchain:** `xcrun -sdk macosx metal` is unavailable (`missing MetalToolchain`). Do not attempt `.metallib` offline builds. macOS already caches runtime `newLibraryWithSource:` (~2–3 ms warm); `MTLCreateSystemDefaultDevice()` (~28–34 ms) is the true OS init floor.
- **Build Tags, cgo & `-race` Rules:**
  - All Metal-dependent `*_test.go` files must have `//go:build metal && darwin && cgo` so `make test` (CPU-only) does not fail with `Objective-C source files not allowed`.
  - Never put `import "C"` in `*_test.go` files (`use of cgo in test ... not supported`).
  - Running `go test -race` on `CPUBackend`-backed tests triggers Go's `-d=checkptr` panic on `uintptr → unsafe.Pointer` conversions; pass `-gcflags=all=-d=checkptr=0` when race-testing `scheduler`/`runtime`.
- **CLI & Shell Tooling:**
  - `rg` (ripgrep) is not installed; use `grep`.
  - System Python 3.14 lacks the macOS CA bundle (`SSLCertVerificationError` against Hugging Face). Use `curl` (which uses macOS system certs) for HTTP/API queries and model downloads; for large downloads use `curl -fL -C - --retry 3 --speed-time 20` so transfers survive macOS sleep/peer resets.
- **Repository Hygiene:** Never stage or commit the untracked `models` symlink, `.gguf`/`.safetensors` files, or the compiled `./vexel` binary. Do not commit `AGENTS.md` or `.agents/` unless explicitly asked. Stay on the active working branch unless instructed otherwise.

---

## 2. Core Architecture Invariants

- **Mechanism-First Naming (No Model-Specific Cruft):**
  - Name files, interfaces, and methods after the *architectural mechanism*, not a model brand (`ArchExecutor`, `BlockDrafter`, `RecurrentState`, `Speculator`, `ops_hyperconn_moe.go`, `ops_attnres_draft.go`, `ops_dual_attn.go`, `ops_paged_batch.go`, `exec_hyperconn.go`, `exec_loop_attnres.go`, `exec_dual_attn.go`, `batch_paged.go`, `drafter_dspark.go`).
  - Optional backend operations live as capability-named interfaces in `inference/backend/backend.go` (`HyperConnOps`, `AttnResOps`, `ConvOps`, `MoEOps`, `AttentionExtOps`, `PagedBatchOps`, etc.) with compile-time `var _` assertions covering all 32 interfaces on `metal.Backend` and implemented subsets on `cpu.CPUBackend`.
  - Architecture selection (`ModelConfig.Executor()`) lives in `inference/runtime/config.go`; `requiredTensorNames` in `inference/runtime/loader.go` is capability-driven and missing required GGUF tensors must return hard errors (never silent warnings). Execution/diagnostic flags live in typed `RuntimeOptions` (`inference/runtime/options.go`), avoiding per-token `os.Getenv` calls on hot paths.
- **Single GPU Forward-Pass Core (`ForwardGPU` / `ForwardRequest`):**
  - All single-sequence GPU KV-cached execution (prefill, decode, greedy, early-exit, speculative verify, hidden-state capture, generic `AuxLayers`/`AuxOut` hidden taps) flows through `(*ModelRuntime).ForwardGPU(ForwardRequest)` in `inference/runtime/decode.go`.
  - Specialized architectures implement `ArchExecutor` (`inference/runtime/executor.go`) with a single `Forward(m, req)` plus `NumCacheLayers`, `InitCache`, and `Prewarm`. Non-GPU-KV entry points (`DecodeStep`, `DecodeWithPagedKV`, `PrefillWithPagedKV`) must return an explicit error when `m.archExecutor != nil` rather than silently bypassing it.
- **FP16 Paged Continuous Batching (`GPUBlockPool` + `PagedBatchOps`):**
  - Non-recurrent transformers (`BlockRuntime` and `dualAttnExecutor`, checked via `ModelRuntime.SupportsPagedBatching()`) execute multi-sequence continuous batching via `PrefillPagedF16` / `DecodeBatchPagedF16` (`inference/runtime/batch_paged.go`) over a unified cross-layer FP16 `GPUBlockPool` (`inference/runtime/gpu_block_pool.go`).
  - Upload per-step paged staging buffers (`ptBuf`, `offBuf`, `btBatchBuf`, `seqLenBuf`, `posBuf`) **once** before `BeginBatch()` via `PreparePrefill`/`PrepareBatch` — never overwrite shared staging buffers per layer inside a command buffer batch. `ShareBlocks` and `ensureWritableBlockLocked` enforce copy-on-write on shared/partial tail blocks.
- **Pluggable `RecurrentState` & Strict Position Invariant:**
  - Any per-sequence recurrent, convolutional, or token-history state (DeltaNet SSM, PLE dilated conv, ShortConv, future Mamba-2/RWKV) implements `RecurrentState` (`inference/runtime/recurrent_state.go`) and registers via `GPUKVCache.RegisterRecurrentState()`. This automatically wires `Reset`, `Truncate`, speculative checkpoint alloc/save/restore (guarded by `ckptWritten`), and `Free`.
  - Full GPU forward passes enforce `GPUKVCache.ValidateAppend(pos, seqLen)` (`pos == cache.SeqLen()` and `pos+seqLen <= maxSeqLen`). Callers must `Reset()` or `Truncate()` before rewinding.
- **Unified `Scheduler` + Pluggable `Speculator`:**
  - Speculative strategies (`DraftModelSpeculator`, `BlockDrafterSpeculator`, `NGramSpeculator`) implement `Speculator` (`inference/scheduler/speculator.go`) and attach via `Scheduler.SetSpeculator()` — never duplicate `Scheduler.Run()` / `step()` / token-emission loops.
  - When FP16 `GPUBlockPool` is enabled (`vexel serve --max-batch-size 8`, default), `Scheduler` runs iteration-level continuous batching with KV-block admission control, per-sequence `MaxTokens`/`SamplerConfig`, and scheduler-serialized `pendingFreeKV` block reclamation (so HTTP disconnects/timeouts never race with in-flight GPU work). When using single-sequence `GPUKVCache` (or `--speculative`/`--draft-model`), `Scheduler` serializes FIFO by `seq.ID()`. Per-batch errors are isolated so `Run()` never dies and hangs `/stream`, and CLI shutdown drains `schedDone` before `defer gpuBackend.Close()`.
  - CLI `generate`, `serve`, and `chat` share one `configureSpeculator()` helper in `inference/cmd/vexel/commands.go`; `serve` exposes `/generate`, `/stream`, OpenAI-compatible `/v1/completions` (blocking & SSE), `/metrics`, and `/health`.

---

## 3. Metal 4, Objective-C & GPU Correctness Rules

### Objective-C Bridge (`inference/backend/metal/metal_bridge_darwin.m`)
- **Manual Retain-Release (`-fno-objc-arc`):** Any Objective-C object stored across calls (`batchCmdBuf3`, `batchEnc4`, `lastUnwaited3`, descriptors) must be explicitly `retain`/`release`d.
- **C99 Strict Declarations:** Define `static` helpers (e.g., `mach_to_ns`) above all call sites; implicit declarations fail compilation.
- **Beware Multi-Match Edits:** Dispatch boilerplate repeats identically across many kernel wrappers. Always include surrounding function names in edit targets and inspect `git diff` after editing.
- **Non-Uniform Dispatch for Elementwise Kernels:** Use `enc_dispatch_threads` (not rounded-up `enc_dispatch_tgs`) in `dispatch_kernel`; rounded-up grids write out-of-bounds past non-1024-aligned buffers and corrupt adjacent GPU allocations.
- **Pipeline Descriptor `maxTG` Must Match Dispatch Size:** Setting `maxTotalThreadsPerThreadgroup` smaller than the dispatched threadgroup size (e.g. `maxTG=128` for a 256-thread kernel like `matmul_q4k_simdgroup_f32`) silently produces all-zero outputs.
- **Preserve `DevicePtr.Offset()` on Copies:** `CopyBuffer` and `CopyBufferBatched` must add `src.Offset() + srcOffset` and `dst.Offset() + dstOffset`; dropping sub-buffer offsets corrupts zero-copy mmap and sub-allocated buffer copies.

### Synchronization & Untracked Resources
- **Explicit Barriers Are Mandatory:** Buffers use `MTLResourceHazardTrackingModeUntracked` inside concurrent encoders (`MTLDispatchTypeConcurrent` / `MTL4ComputeCommandEncoder`). Every producer→consumer dependency within a batch requires `MemoryBarrier()`:
  - After `embedTokens` (folded into the single forward-pass batch).
  - Between `applyFinalNorm` → `outputHeadMatMul` → `ArgmaxBatched` / `ArgmaxRowsBatched`.
  - Between tile and merge passes in `SDPAFlashDecodeF16Tiled`.
  - Before and after `CopyBuffer` inside a batch.
  - Between `compute → blit → compute` encoder transitions on Metal 3 via `MTLFence` (`updateFence:` / `waitForFence:`).
- **`SDPAF16` NWG Shared-Buffer Race:** For `kvLen > 64`, `SDPAF16` reuses backend-global `nwgPartialsBuf`/`nwgCountersBuf`. Multi-token loops (`for t := 0; t < seqLen; t++`) must insert `barrier()` between iterations whenever `pos+t+1 > 64`.
- **Threadgroup Shared-Memory WAR Hazards:** Insert `threadgroup_barrier(mem_flags::mem_threadgroup)` before reusing shared memory across loop iterations (caught in `moe_router_topk_f32` and `sdpa_flash_decode_f16_nwg`).

### Metal 4 Command Buffers, Blits & `MTLResidencySet`
- **Double-Buffered Command Allocators:** Only reset an `MTL4CommandAllocator` slot after its `MTLSharedEvent` signals completion; premature reuse triggers `Assertion failed: (allocator && storage)` in `IOGPUMetal4CommandQueue`.
- **Avoid `MTLStageBlit` Copies on Large Residency Sets:** `[enc4 copyFromBuffer:]` with `MTLStageBlit ↔ MTLStageDispatch` barriers stalls **~130–170 ms** per batch on ~22 GB residency sets. Route 4-byte-aligned Metal 4 copies to `memcpy_compute` (`MTLStageDispatch`), which runs disjoint copies in `<2 ms`.
- **Do NOT Pass `AllocPermanent` to `memory.Arena`:** GPU `Arena.Alloc` invokes `allocFunc` on every request rather than sub-allocating once. Passing `AllocPermanent` to `AddArenaWithBackend` leaks MTLBuffers every token, dirties the queue's `MTLResidencySet` (`vq->residencyDirty`), and triggers ~500 ms `[residencySet commit]` stalls on 22+ GB residency sets. Pass pooled `backend.Alloc` to `AddArenaWithBackend`; use `AllocPermanent` strictly for persistent allocations (`GPUKVCache`, `GPUBlockPool` pools/staging, checkpoints, weights) that must survive `ResetPool()`.
- **Per-Queue Residency & Isolated Child Backends:** Residency dirty state is tracked per-`VexelQueue` (never a process global). Sharing one `MTLResidencySet`/queue between a 20+ GB target model and a small draft model or native `BlockDrafter` forces Metal to validate/wire the large residency set on every draft CB (~15–20× draft slowdown). Create a sibling backend via `gpuBackend.NewChildBackend()`, which shares `device`, `library`, and already-compiled pipeline groups (`core`, `bf16F32`, `extra`, `hcMoE`, `attnRes`, `dualAttn`, `pagedBatch`) while owning an independent queue, residency set, and scratch buffers. Close child backends **before** the parent (`defer gpuBackend.Close()` before `defer draftBackend.Close()` / `defer specCleanup()`).
- **Zero-Copy `mmap` Ownership (No Double-`munmap`):** `metal.Backend` tracks wrapped regions in `mmapByBuf` and unmaps them in `Close()`. Callers that hand an `mmap` slice to `WrapMmap` (e.g. `DSparkDrafter`) must track `mmapOwnedByBackend` and must not independently call `syscall.Munmap` on backend-owned regions.

---

## 4. Memory, Loading & Startup Engineering (36 GB UMA)

- **Lazy Pipeline Compilation Hygiene:** Group specialized kernels into compact `sync.Once` batches (`bf16F32PipeOnce`, `hcMoEPipeOnce`, `attnResPipeOnce`, `dualAttnPipeOnce`, `pagedBatchPipeOnce`), mirror them in `NewChildBackend()` inheritance + `Close()` release guards, and expose `Prewarm(backend.Backend)` on `ArchExecutor` rather than triggering `ensureExtraPipelines()` (~95 legacy pipelines) on hot paths.
- **Zero-Copy `mmap` (GGUF & Safetensors):**
  - `syscall.Madvise(MADV_WILLNEED)` blocks synchronously (~305 ms on macOS); use parallel goroutine page-touching (`prefaultMmapPages`, ~16 ms) for models ≤4 GB.
  - For >4 GB models (e.g., 30.6 GB Qwen 4), skip eager prefaulting and split `WrapMmap` segments around >64 MiB holes so massive CPU-only tables like `per_layer_token_embd.weight` (11.52 GB) stay lazy CPU-only `mmap` and are never wired into GPU RAM.
  - HuggingFace safetensors models (`inference/pkg/safetensors/`, `inference/runtime/hf_safetensors.go`) use zero-copy `mmap` with strict header/bounds validation (`hdrLen <= 256 MiB`, `AbsEnd <= fileSize`, duplicate tensor rejection). Always `defer model.Close()` to release GPU caches, weights, and `mmap` regions.
- **Avoid Wiring Unused GPU Memory:**
  - Skip allocating K/V buffers on linear-attention (DeltaNet) layers in `GPUKVCache` (~200 MB saved on Qwen 4 + Qwen 3.5).
  - Skip `InitScratch` on architectures with `UsesPooledIntermediates()` (~300 MB saved on Qwen 4), size arenas with `BlockScratchBytes` / `GPUKVArenaBytesForBatch(maxSeqLen, maxLogitsRows)`, and size KV caches dynamically via `computeMaxContextLen(cfg, maxTokens)` (draft KV capacity ≥ target KV capacity) or `computeServeKVBlocks` (capped ≤ 2 GiB FP16 pool for batched `serve`).
- **Go GC Safety on `CPUBackend`:** Retain allocated Go slices in `CPUBackend.allocs` whenever pointers are stored as `uintptr` (`DevicePtr`), otherwise the GC reclaims them and crashes with `found bad pointer in Go heap`.

---

## 5. Apple Silicon Kernel Tuning (Measured on M3 Pro, 18 GPU Cores, 150 GB/s UMA)

### Calculate Bandwidth Roofline Before Optimizing
- Compute active weight + state bytes per token first (e.g., Qwen 3.5-0.8B ≈ 520 MB/tok → ~4.2 ms floor; Qwen 4 35B-A3B ≈ 3.31 GB/tok → ~27–33 ms floor; Inkling-2-Mini NVFP4 MoE ≈ ~17 tok/s pure → ~27.3 tok/s with DSpark MTP).
- Warm up GPU DVFS before timing (first ~10 ms runs at idle clocks) and benchmark with DRAM-cold weight buffers, not L2/SLC-hot repeats.
- **Do not freeze macOS WindowServer:** Avoid uninterrupted GPU command buffers >10–15 s (e.g. `TestThroughputDecodeContextScaling` 2048-token LLaMA 2 prefill) and avoid running heavy GPU benchmarks concurrently with multi-GB disk downloads.
- **Hardware-specific test thresholds:** `TestDecodeProfileBaseline` (≥73 tok/s) and `TestDecodeContextScalingTarget` (≤5%) target M3 Max (400 GB/s) and are expected to miss on M3 Pro (150 GB/s). Do not weaken them unless explicitly asked.

### Occupancy, Precision & Register Pressure Rules
- **Watch VGPR bloat:** Adding stack arrays (even inside an untaken `else` branch) or >4 KB threadgroup memory to 64-thread kernels halves occupancy and can drop bandwidth by 40–50%.
- **Scale rows-per-TG (`NR`) with `N`:** Small `N` needs `NR=1` or `NR=2` to launch enough simdgroups across 18 cores (`Q5_K v2` NR=1 for `N=1024`; `Q8_0` NR=1 for `N<=512` up to 166.6 GB/s; `Q4_K` MoE `DownAccum` NR=2 beats NR=4). Larger `N>512` `Q8_0` wins with 4-lane `NR=4` (up to 186.9 GB/s).
- **Use FP32 `simdgroup_float8x8` for Small-`M` (`M=2..8`) Quantized MMA:** At `M<=8`, Q4_0 matmul is still memory-bandwidth bound on Apple Silicon, whereas casting activations to `half` (`simdgroup_half8x8`) introduces `~1e-4` shifts that flip near-tie experts in 128-expert sparse MoE routers (Gemma 4 26B-A4B jumped from `cosine=0.946882` → `0.999999` after upgrading `matmul_q4_0_smallm_f32` to `simdgroup_float8x8`).

### Reverted Dead Ends (Do Not Retry)
- **`half4` dot products in `Q4_0` (`matvec_q4_0_v2`, `_add2`, `FusedAddRMSNormMLP`) and `Q6_K` (`matvec_q6k_nr2`):** 5–17% slower than shift-free FP32 nibble-masking (`qv & 0x000F/0x0F00/0x00F0/0xF000`) and introduced FP16 rounding flips. (Also keep `FusedAddRMSNormMLP` threadgroup staging in `float`, not `half`, and keep `Q5_K`/`Q4_1` dot products in FP32.)
- **Scalar `matmul_q4_0_smallm_f32` (`M=2..8`):** Even with scalarized `acc0..acc7`, hardware `simdgroup_matrix` MMA (`matmul_q4_0_simdgroup_f32`) beat it (2.61 ms vs 3.64 ms at M=5).
- **Fusing `Conv1d+SiLU` into Q4_0 matvec (`MatMulDeltaNetQKVConvGate`):** Register pressure from `convState`/`exp()` dropped bandwidth `108 → 72.8 GB/s`. Keeping `AttnNorm+Wqkv+Wgate` fused and running `CausalConv1dSiLU + SSMAlpha + SSMBeta` concurrently was faster.
- **2-dispatch 64-TG FP16 DeltaNet:** Extra barrier + dispatch overhead × 18 layers lost to 1-dispatch fused FP16-state DeltaNet (`0.317 ms` vs `0.256 ms`).

---

## 6. Model Architecture & Speculative Decoding Pitfalls

- **Never assume `headDim == HiddenSize / NumAttentionHeads`:** Always use `cfg.EffectiveHeadDim()` (`Qwen 3.5` and `Qwen 4` have `headDim=256` where `numHeads * headDim > hiddenSize`).
- **Verify Format Conventions Against Actual Weights & Upstream Reference Code:**
  - `convert_hf_to_gguf.py` pre-folds `+1.0` into RMSNorm weights and `-exp(A_log)` into `ssm_a` (all negative) — do not re-apply them.
  - **Gated DeltaNet V-to-K/Q head mapping:** When `numVHeads > numKHeads` (Qwen 4: 32 vs 16), GGML maps `kh = vh % numKHeads` (**modulo**, NOT `vh / (numVHeads / numKHeads)`). Equal head counts (Qwen 3.5: 16==16) mask this bug!
  - **Qwen 4 (`qwen4exp`) vs Qwen 3.5 (`qwen35`):** `ssm_beta_alpha` is `[beta | alpha]` (`beta` first), DeltaNet output gate is `sigmoid(z)` (not `silu(z)`), partial RoPE is NeoX (`RoPENeox = true`), and the final head uses `output_hc_*` (no `output_norm`).
  - **Gemma 1–4 (`gemma`, `gemma2`, `gemma3`, `gemma4`):** All Gemma generations use NeoX RoPE (`RoPENeox = true`) and `EmbedScale = sqrt(hidden)`. Gemma 2 uses alternating SWA (`layerIdx%2 == 0` = sliding window), `FinalLogitSoftCap`, and `QueryPreAttnScalar`. Gemma 3 uses 5:1 SWA with dual RoPE theta (`10000`/`1000000`) and `add_space_prefix=false`. Gemma 4 (`dualAttnExecutor`) uses attention `scale = 1.0`, SWA `headDim=256` vs global `headDim=512`, unweighted V-norm (`RMSNormNoGamma`), `k_eq_v` on global layers (copy raw K→V before norms), proportional RoPE (`rope_freqs.weight`), optional `shared_kv_layers`, lazy CPU-mmap PLE (`per_layer_token_embd`), and parallel dense + 128E top-8 `Q4_0` GeGLU MoE.
  - **`RoPEWithFreqs` / `RoPEBatched` Frequency Convention:** The `freqs` buffer holds **pre-computed inverse frequencies** (`angle = pos * freqs[p]`), NOT divisors.
  - **Llama 3.1/3.2 HF `rope_scaling`:** Parse `"llama3"` smooth / `"linear"` frequency scales into `RoPEFreqScales` and call `model.SetupRoPEFreqs()` (allocated permanently so `ResetPool()` never reclaims it).
  - **HF Tokenizers & Multi-EOS Stop Sets:** Merge `config.json` + `generation_config.json` EOS IDs via `Tokenizer.SetStopTokens`/`IsStopToken`, and respect `tokenizer_config.json` `add_bos_token` (Qwen 2/3 must not prepend a spurious BOS).
- **FP16 Recurrent State Parity:** In multi-token FP16-state DeltaNet prefill/verify, explicitly round `s_reg[i] = float(half(s_reg[i]))` after each token step so prefill and sequential decode produce bit-identical state transitions.
- **Speculative Verification & Rollback:**
  - Multi-token continuation (`seqLen > 1, startPos > 0`) must **not** call `SDPAPrefill` (which ignores cached KV `0..startPos-1`); attend causally over `0..startPos+t`.
  - Hybrid/recurrent models require `AllocPermanent` per-step checkpoint buffers via `RecurrentState`, guarded by `ckptWritten`, with O(1) GPU rollback (`CommitSpeculative`).
  - For `Temperature > 0` with an external draft model, always use Leviathan/Chen rejection sampling (`min(1, p_t/q_d)`) + residual resampling `norm(max(0, p_t - q_d))` via `Sampler.Probabilities()` / `SampleFromDistribution()`.
  - When all `K` tokens from an external draft model are accepted, the draft model's KV/recurrent state is 1 token behind (`draftTokens[K-1]` has not been processed); fold `[draftTokens[K-1], bonusToken]` as an `M=2` step on the next draft round using an explicit `hasPendingDraft bool` (zero-value safe).

---

## 7. Verification Checklist

Before committing kernel, runtime, or scheduler changes:
1. **CPU & Go packages:**
   ```bash
   DEVELOPER_DIR=/Library/Developer/CommandLineTools go test -count=1 ./inference/pkg/sampler ./inference/pkg/gguf ./inference/pkg/safetensors ./inference/pkg/tokenizer ./inference/backend/cpu ./inference/runtime ./inference/scheduler ./inference/serve ./inference/medusa ./inference/cmd/vexel/...
   ```
   (For scheduler/serve/concurrency changes, also run `DEVELOPER_DIR=/Library/Developer/CommandLineTools go test -race -gcflags=all=-d=checkptr=0 -count=1 ./inference/scheduler ./inference/serve ./inference/medusa`.)
2. **Metal op parity:**
   ```bash
   DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 go test -count=1 -tags "metal darwin cgo" ./inference/backend/metal -run "TestPagedBatchOpsParity|TestDualAttnOpsParity|TestInkling2OpsParity|TestInkling2MTPOpsParity|TestQwen4OpsParity|TestFusedQwen35DecodeKernelsParity"
   ```
   (Use realistic trained-scale fp16 values in synthetic Q4_K tests to avoid catastrophic cancellation.)
3. **End-to-end, rollback & continuous-batching parity across executors:**
   ```bash
   DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 go test -count=1 -tags "metal darwin cgo" -run "TestQwen35PrefillVsSequentialDecode|TestQwen35SpeculativeVerifyRollbackParity|TestInkling2SpeculativeVerifyRollbackParity|TestInkling2MTPDraftAndGenerateParity|TestQwen4SpeculativeVerifyRollbackParity|TestGemma3FunctionGemmaPrefillVsSequential|TestGemma4E2BPrefillVsSequentialAndSpecRollback|TestGemma4_26BPrefillVsSequential|TestGemma4_31BPrefillVsSequential|TestContinuousBatchingParityAndThroughput" ./inference/runtime
   ```
4. **CLI greedy parity & `--stats`:** Compare `--temperature 0` output across pure, `--speculative`, and `--draft-model` (strip `[CONFIG]`/`[DEBUG]`/`[MTP]` diagnostic stdout lines when diffing).
