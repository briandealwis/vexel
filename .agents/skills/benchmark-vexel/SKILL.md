---
name: benchmark-vexel
description: >-
  Safe, repeatable performance and lossless parity benchmarking runbook for Vexel
  on Apple Silicon (Metal 4 vs Metal 3, pure vs --speculative vs --draft-model,
  and memory-residency stall diagnosis). Use when benchmarking Vexel or diagnosing
  slowdowns/stalls.
---

# Benchmark & Diagnose Vexel Performance

## Safety Rules (Apple Silicon / 36 GB UMA)

- Never run uninterrupted GPU command buffers longer than ~10 s (e.g., avoid `TestThroughputDecodeContextScaling` 2048-token LLaMA 2 prefill while interactive UI is needed).
- Never run heavy GPU benchmarks concurrently with multi-GB disk downloads.
- Always build `./vexel` with CLT on macOS 27:
  ```bash
  DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 \
    go build -tags "metal darwin cgo" -o ./vexel ./inference/cmd/vexel
  ```

## Standard Warm CLI Benchmark + Lossless Parity Check

Use the bundled helper script to warm up GPU clocks/page cache, collect `--stats` (`load`, `prefill`, `ttft`, `decode`, `total`, and `speculative` acceptance/speedup) across pure, `--speculative`, and optional `--draft-model` modes, and verify byte-identical greedy output (stripping `[CONFIG]`/`[DEBUG]`/`[MTP]` stdout lines):

```bash
# Multi-shard GGUF + external draft model
.agents/skills/benchmark-vexel/scripts/bench_parity.sh \
  --model models/Qwen4-35B-GGUF/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf \
  --draft models/qwen-3.5/Qwen3.5-0.8B-Q4_0.gguf \
  --max-tokens 64

# Safetensors + native BlockDrafter (DSpark MTP)
.agents/skills/benchmark-vexel/scripts/bench_parity.sh \
  --model models/Inkling-2-Mini \
  --prompt 'func fib(n int) int {' \
  --max-tokens 64
```

Useful env knobs:
- `VEXEL_METAL3=1` — compare Metal 3 against Metal 4 default.
- `VEXEL_BLOCK_SPEC_K=<N>` — pin native `BlockDrafter` verification width instead of adaptive width.
- `VEXEL_DECODE_TIMING=1` — print per-phase (`setup`, `layers`, `post`) average decode latencies.

## Continuous Batching & HTTP Serving Benchmarks

For concurrent batched throughput (`B=1, 4, 8`) on non-recurrent models (`BlockRuntime` and Gemma 4 `dualAttnExecutor`):
1. **Direct runtime parity + `B=1/4/8` scaling:**
   ```bash
   DEVELOPER_DIR=/Library/Developer/CommandLineTools CGO_ENABLED=1 \
     go test -v -count=1 -tags "metal darwin cgo" ./inference/runtime \
     -run TestContinuousBatchingParityAndThroughput
   ```
2. **Live HTTP `vexel serve` concurrency benchmark:**
   ```bash
   ./vexel --model models/gemma-4/gemma-4-E2B_q4_0-it.gguf serve --port 18089 --max-batch-size 8 --max-tokens 32
   ```
   Send concurrent `POST /v1/completions` (or `/generate` / `/stream`) requests and inspect `GET /metrics` for `decode_tok_s`, `prefill_tok_s`, `avg_ttft_ms`, and `kv_blocks_free == kv_blocks_total` (confirming zero block leaks after requests finish or disconnect).

## Diagnosing Sudden Stalls or Unexpected Slowdowns

1. **Check per-phase timing:** Run with `VEXEL_DECODE_TIMING=1` (prints `setup`, `layers`, `post` = `EndBatch+Sync` averages).
2. **Check macOS memory pressure / paging:** Capture `vm_stat` immediately before and after a run:
   ```bash
   vm_stat | grep -E "free|wired|compressor|Pageins|Swap|Compressions|Decompressions"
   ```
   A spike in `Compressions`/`Decompressions`/`Pageins` during decode means the wired `MTLResidencySet` footprint is pushing against physical RAM (~22+ GB on a 36 GB Mac).
3. **Check `MTLResidencySet` / blit traps:**
   - ~130–170 ms stalls on `CopyBuffer` inside Metal 4 batches indicate `MTLStageBlit` transitions instead of `memcpy_compute`.
   - ~500 ms periodic stalls during `EndBatch()` indicate either per-token `AllocPermanent` dirtying the queue's `MTLResidencySet` (`vq->residencyDirty`), or a small draft model sharing a 20+ GB target model's `MTLResidencySet`/queue (must use `NewChildBackend()`).

## Before/After Commit Comparisons

When comparing `HEAD` against an older commit (e.g., `a9e2314`, `53db876`):
- Use a temporary `git worktree add` outside the repo (or in scratch) rather than detaching `HEAD` in the active workspace, build its binary, run identical warm `--temperature 0 --stats` commands back-to-back, and remove the worktree cleanly afterward.
- Never weaken M3 Max-targeted test thresholds (`TestDecodeProfileBaseline` ≥73 tok/s, `TestDecodeContextScalingTarget` ≤5%) when running on M3 Pro (150 GB/s).
