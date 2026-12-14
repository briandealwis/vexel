---
name: speculative-decoding
description: >-
  Runbook for implementing, wiring, tuning, and verifying lossless speculative
  decoding in Vexel (external --draft-model, native BlockDrafter such as DSpark/EAGLE,
  n-gram prompt lookup, RecurrentState O(1) rollback, and child-backend residency
  isolation). Use when adding a new drafter/speculator or debugging speculative
  parity or speedups.
---

# Speculative Decoding in Vexel

Vexel supports three lossless speculative strategies plugged directly into `*scheduler.Scheduler` via `Scheduler.SetSpeculator(Speculator)` — shared across `generate`, `serve`, and `chat`:

| Strategy | Implementation | Modes | Target Coupling |
| --- | --- | --- | --- |
| External draft model | `DraftModelSpeculator` ([speculative_scheduler.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/scheduler/speculative_scheduler.go)) | Greedy (`T=0`) & Stochastic (`T>0`) | Separate smaller model via `--draft-model` |
| Native block drafter | `BlockDrafterSpeculator` ([block_speculative.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/scheduler/block_speculative.go)) | Greedy (`T=0`, auto-fallback for `T>0`) | Implements `runtime.BlockDrafter` (e.g. DSpark MTP) |
| Prompt / rolling n-gram | `NGramSpeculator` ([ngram_speculative.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/scheduler/ngram_speculative.go)) | Greedy (`T=0`, auto-fallback for `T>0`) | Zero weights; falls back to `M=1` when no match |

## Architectural Rules (Do Not Violate)

1. **Never duplicate `Scheduler.Run()` / `step()` / token-emission loops:**
   - Implement `scheduler.Speculator` ([speculator.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/scheduler/speculator.go)): `Name()`, `CanHandle(s)`, `Prefill(s, seq)`, `Step(s, seq)`, `Metrics()`.
   - Call `s.emitSpeculativeTokens(seq, acceptedTokens, dur)` so stop-token sets, TTFT, `MaxTokens` (zero off-by-one), single-sequence GPU KV serialization, and per-batch error isolation stay unified across `generate`, `serve`, and `chat`.
   - Wire CLI selection strictly inside `configureSpeculator()` in [commands.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/cmd/vexel/commands.go).
2. **Isolate Draft / Drafter Metal Residency Sets:**
   - Never share a 20+ GB target model's `MTLResidencySet` / command queue with a small draft model or native `BlockDrafter` (causes ~15–20× draft slowdown from residency re-validation).
   - Allocate a child backend via `gpuBackend.NewChildBackend()`, which shares `device`, `library`, and already-compiled specialized pipeline groups (`core`, `bf16F32`, `extra`, `hcMoE`, `attnRes`, `dualAttn`, `pagedBatch`) while owning an independent `VexelQueue` with per-queue residency dirty tracking and isolated scratch buffers.
   - Close child backends/drafters **before** closing the parent `gpuBackend` (`defer gpuBackend.Close()` before `defer specCleanup()`).
   - Track `mmapOwnedByBackend` when wrapping `mmap` files via `WrapMmap` so `Close()` never double-`munmap`s.
   - Note: `vexel serve` automatically uses single-sequence `GPUKVCache` instead of FP16 paged continuous batching when `--speculative` or `--draft-model` is enabled.
3. **Preserve Strict Position & Checkpoint Invariants:**
   - All full target forward passes enforce `GPUKVCache.ValidateAppend(pos, seqLen)` (`pos == cache.SeqLen()`). Always call `target.CommitSpeculative(acceptedIdx, totalM, pos+1+acceptedIdx)` (or `Truncate`) before the next step.
   - Any hybrid/recurrent model state must register a `RecurrentState` module on `GPUKVCache` ([recurrent_state.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/recurrent_state.go)) using `AllocPermanent` checkpoint buffers (never `Arena.Alloc` / pooled buffers).
   - Guard checkpoint restores with `ckptWritten` (handled automatically by `GPUKVCache`) so partial rollbacks never restore uninitialized slots.
   - Full accept (`acceptedIdx == totalM-1`) is a zero-copy fast path for recurrent states.
4. **Keep Target-Draft Synchronization Exact:**
   - **External draft model all-K accept:** When all `K` draft tokens are accepted, the draft model has not yet processed `draftTokens[K-1]`. Fold `[draftTokens[K-1], bonusToken]` as an `M=2` step on the next round via `hasPendingDraft bool` (zero-value safe).
   - **External draft model KV sizing:** Ensure draft `maxContextLen >= targetMaxSeqLen` so long prompts never overflow the draft KV cache.
   - **Native `BlockDrafter` aux capture:** Pass `AuxOut: d.AuxBuffer(len(tokens))` (and `AuxLayers: []int{...}` on standard `BlockRuntime` transformers!) in `ForwardRequest` through `target.ForwardGPU(...)` so target prefill/verify captures auxiliary hidden layers inside the same Metal command buffer with zero extra passes.

## Lossless Verification Rules

- **Greedy (`Temperature == 0`):** Fuse GPU batched argmax (`ArgmaxRowsBatched`) into the verification command buffer (`ForwardRequest{AllPositions: true, Greedy: true, RecordCkpt: true}`), accept longest matching prefix, and emit `targetTokens[numAccepted]` as the bonus token. Output must be **bit-identical** to pure `M=1` greedy decode.
- **Stochastic (`Temperature > 0`):** Never compare raw `p_t/q_d` with mismatched sampler transforms or argmax fallback. Compute exact temperature/top-K/top-P distributions via `Sampler.Probabilities()` and run Leviathan/Chen rejection sampling (`accept` with probability `min(1, p_t(x)/q_d(x))`), resampling the corrected token from `norm(max(0, p_t - q_d))` via `Sampler.SampleFromDistribution()` ([speculative.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/scheduler/speculative.go)).

## Adding a New Native `BlockDrafter` (e.g., EAGLE-3, DFlare, MTP)

1. Implement `runtime.BlockDrafter` (`Name`, `BlockSize`, `Gamma`, `Reset`, `Close`, `PrefillWithAux`, `ProposeN`, `VerifyWithAux`) in `inference/runtime/drafter_<mechanism>.go`, routing target calls through `target.ForwardGPU(ForwardRequest{..., AuxOut: ...})`.
2. Register auto-detection in `LoadNativeDrafter()` in [drafter.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/runtime/drafter.go).
3. Support `VEXEL_BLOCK_SPEC_K` (fixed `K` override) alongside adaptive verification width (`BlockDrafterSpeculator` handles this automatically).
4. Keep `M = 1 + K <= 8` where possible so quantized `simdgroup_matrix` MMA verification fits inside a single 8×8 tile.

## Mandatory Verification Checklist

Run with `DEVELOPER_DIR=/Library/Developer/CommandLineTools`:
1. **Scheduler, serve, Medusa, & stochastic distribution race tests:**
   ```bash
   go test -count=1 -race -gcflags=all=-d=checkptr=0 ./inference/scheduler ./inference/serve ./inference/medusa
   ```
   Confirm `TestVerifyDraftStochasticLosslessDistribution` (20K-trial Monte Carlo parity) passes with zero data races.
2. **Live Metal rollback & drafter parity across architectures:**
   ```bash
   CGO_ENABLED=1 go test -v -count=1 -tags "metal darwin cgo" ./inference/runtime \
     -run "TestQwen35SpeculativeVerifyRollbackParity|TestQwen4SpeculativeVerifyRollbackParity|TestInkling2SpeculativeVerifyRollbackParity|TestInkling2MTPDraftAndGenerateParity|TestGemma4E2BPrefillVsSequentialAndSpecRollback"
   ```
3. **End-to-end CLI greedy parity & wall-clock speedup:**
   ```bash
   .agents/skills/benchmark-vexel/scripts/bench_parity.sh --model models/Inkling-2-Mini --max-tokens 64
   ```
   Verify `[PARITY OK]` and real net decode tok/s improvement (not just acceptance rate).
