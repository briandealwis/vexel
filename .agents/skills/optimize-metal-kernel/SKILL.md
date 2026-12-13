---
name: optimize-metal-kernel
description: >-
  Roofline-first workflow for writing, tuning, and verifying Apple Silicon Metal 4 /
  Metal 3 compute kernels in Vexel. Use when adding or optimizing MSL shaders,
  quantized matvec/matmul/MoE kernels, fused ops, or Metal command submission paths.
---

# Optimize a Metal Kernel in Vexel

Follow this disciplined loop so every kernel change is provably faster on real DRAM traffic and numerically exact.

## Step 1: Compute the Bandwidth Roofline First

Before writing shader code, calculate the exact active weight + state bytes read per token on the target Apple Silicon GPU (e.g., M3 Pro: 18 GPU cores, 150 GB/s peak, ~125–133 GB/s achievable):
- `floor_ms = active_bytes / 125e6`
- Check whether the target op is **memory-bandwidth bound** (`M=1` decode, `M=2..8` verify) or **compute/dispatch bound** (prefill `M>=16`, tiny elementwise ops).
- Avoid re-trying known dead ends documented in [AGENTS.md](file:///Users/bdealwis/Projects/Vexel/repo-vexel/AGENTS.md) (`half4` dot products in Q4_0/Q6_K, scalar small-`M` Q4_0 vs `simdgroup_matrix` MMA, fusing `Conv1d+SiLU` into Q4_0 matvec, 2-dispatch FP16 DeltaNet).

## Step 2: Implement MSL Shader + Bridge + Go Dispatch

Edit:
1. [metal_bridge_darwin.m](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/metal_bridge_darwin.m) — add MSL kernel inside `metalShaderSource` and C wrapper below.
2. [metal_bridge.h](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/metal_bridge.h) — declare the C wrapper.
3. [backend.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/backend.go) (or mechanism files such as [ops_hyperconn_moe.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/ops_hyperconn_moe.go) / [ops_attnres_draft.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/metal/ops_attnres_draft.go)) — register `pipeEntry` and Go wrapper, exposing capability interfaces in [inference/backend/backend.go](file:///Users/bdealwis/Projects/Vexel/repo-vexel/inference/backend/backend.go).

**Mandatory safety checks before building:**
- **C99 & MRR:** Declare `static` helpers above call sites; explicitly `retain`/`release` any stored Obj-C object (`-fno-objc-arc`).
- **`maxTG` match:** `pipeEntry.maxTG` must be `>=` the actual threadgroup size dispatched (mismatch silently yields all zeros).
- **Non-uniform dispatch:** Elementwise kernels must use `enc_dispatch_threads`, never rounded-up `enc_dispatch_tgs`.
- **`DevicePtr.Offset()` preservation:** `CopyBuffer` / `CopyBufferBatched` and sub-buffer dispatches must include `ptr.Offset()` so zero-copy mmap / sub-allocated buffers are not corrupted.
- **Pipeline batch hygiene:** Add new pipelines to `coreEntries` or a compact `sync.Once` batch (`bf16F32PipeOnce`, `hcMoEPipeOnce`, `attnResPipeOnce`) wired into `ArchExecutor.Prewarm()`, not `ensureExtraPipelines()` (~95 legacy pipelines).
- **Barriers:** Untracked buffers require `MemoryBarrier()` between producer and consumer dispatches; threadgroup shared-memory reuse across loop iterations requires `threadgroup_barrier(mem_flags::mem_threadgroup)`.
- **Multi-match edit check:** Run `git diff inference/backend/metal/metal_bridge_darwin.m` to confirm boilerplate edits touched only the intended wrapper.

## Step 3: Verify CPU-vs-Metal Numerical Parity First

Never benchmark an unverified kernel:
```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 \
  go test -tags "metal darwin cgo" -v ./inference/backend/metal -run "<TestName>"
```
- Keep dot-product accumulation in FP32 (and `FusedAddRMSNormMLP` threadgroup staging in `float`, not `half`).
- For multi-token FP16 recurrent kernels, explicitly quantize `s_reg[i] = float(half(s_reg[i]))` per token step so prefill and sequential decode match bit-for-bit.

## Step 4: Benchmark DRAM-Cold (Not L2-Hot)

- Warm up GPU DVFS first (first ~10 ms runs at idle clocks).
- Size weight buffers or cycle across distinct weight buffers larger than SLC/L2 so bandwidth numbers reflect real UMA DRAM, not cache hits.
- Tune `NR` (rows per threadgroup) to launch enough simdgroups across all GPU cores:
  - Small `N` (`<= 512..1024`): test `NR=1` and `NR=2`.
  - Large `N` (`> 512`): test `NR=2` and `NR=4`.
- Watch for VGPR spills: avoid stack arrays (even inside untaken `else` branches) and keep threadgroup memory minimal (`<= 4 KB` for 64-thread kernels).
- Keep individual benchmark bursts short (`< 5 s`) so macOS WindowServer never stalls.

## Step 5: Verify End-to-End Parity & Net Wall-Clock Gain

1. Run Metal op parity and end-to-end prefill/decode/speculative-rollback parity tests:
   ```bash
   DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 \
     go test -count=1 -tags "metal darwin cgo" ./inference/backend/metal \
     -run "TestInkling2OpsParity|TestInkling2MTPOpsParity|TestQwen4OpsParity|TestFusedQwen35DecodeKernelsParity"
   DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 \
     go test -count=1 -tags "metal darwin cgo" ./inference/runtime \
     -run "TestQwen35PrefillVsSequentialDecode|TestQwen35SpeculativeVerifyRollbackParity|TestInkling2SpeculativeVerifyRollbackParity|TestInkling2MTPDraftAndGenerateParity|TestQwen4SpeculativeVerifyRollbackParity"
   ```
2. Measure end-to-end `./vexel --stats` throughput (including `ttft` and decode `tok/s`) before vs after. If a kernel optimization regresses or breaks parity, revert it immediately and record the dead end.
