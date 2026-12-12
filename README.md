# Vexel

Vexel is a high-performance inference engine for Large Language Models (LLMs) on Apple Silicon. Written in Go with custom Metal shaders, it uses native Metal 4 execution, FlashAttention-2, fused quantized kernels, zero-copy mmap model loading, and lossless speculative decoding to deliver fast cold-start and token generation speeds in a single binary.

## Features

- **Native Metal 4 Acceleration**: Optimized for Apple Silicon (M1/M2/M3/M4) using Metal 4 (`MTL4CommandQueue`, `MTL4ArgumentTable`, unified compute+blit encoders, `MTLResidencySet`, `MTLSharedEvent`) on macOS 26+ with automatic Metal 3 fallback (or `VEXEL_METAL3=1`).
- **FlashAttention-2 & Hybrid Linear Attention**: Implements FlashAttention-2 (tiled prefill and split-KV decode) alongside fused FP16-state Gated DeltaNet kernels for hybrid recurrent-attention models.
- **Lossless Speculative Decoding**: Supports both zero-extra-model n-gram / prompt-lookup drafting (`--speculative`) and external draft models (`--draft-model`), with hardware 8×8 `simdgroup_matrix` MMA verification and O(1) GPU checkpoint/rollback for DeltaNet layers.
- **Zero-Copy Startup**: Memory-mapped GGUF loading (`newBufferWithBytesNoCopy`), parallel page prefaulting, overlapped tokenizer/Metal initialization, and lazy compilation of non-core pipelines.
- **Continuous Batching**: Event-driven scheduler for high-throughput concurrent inference.
- **HTTP (SSE) & gRPC Serving**: Real-time token streaming over Server-Sent Events and gRPC.
- **Go Client Library & Direct Runtime API**: High-level Go client (`vexel/client`) or direct in-process runtime embedding.
- **GGUF Quantizations & Split Shards**: Supports multi-shard split GGUF files (`*-00001-of-0000N.gguf`) and `Q4_0`, `Q4_1`, `Q4_K_M`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `BF16`, and `F16`/`F32` weights.
- **Multi-Architecture**: Supports LLaMA 2/3, Mistral, Gemma / Gemma 2, Phi-2/3, Qwen / Qwen 2, Qwen 3.5 (hybrid Gated DeltaNet + full attention), and Qwen 4 MoE (`qwen4exp`: 35B-A3B with Gated Hyper-Connections, PLE n-gram tables, DeltaNet + GQA, and 256-expert Sparse MoE).

## Getting Started

### Prerequisites

- macOS 14.0+ (Sonoma) or later (macOS 26+ for native Metal 4; earlier versions automatically fall back to Metal 3).
- Go 1.22+.
- Xcode Command Line Tools (for Metal compilation).

### Building

Build the unified `vexel` binary:

```bash
make build
```

This produces a single `./vexel` binary with all subcommands. Requires macOS with Metal support.

### CLI Subcommands

```
vexel [global flags] <subcommand> [flags]

Global flags:
  --model        Path to GGUF model file (required for serve/generate/chat)
  --tokenizer    Path to tokenizer.json (defaults to model's GGUF or folder)
  --draft-model  Path to draft model for speculative decoding (optional)
  --speculative  Enable lossless n-gram / prompt-lookup speculative decoding
  --stats        Print load, prefill, and decode timing and tok/s statistics
  --verbose [N]  Enable verbose logging (optional level N; >2 dumps tokenizer vocab)

Subcommands:
  serve      Start the HTTP/gRPC inference server
  generate   One-shot text generation from a prompt
  chat       Interactive chat REPL
  bench      Run scheduling benchmarks
  tokenize   Tokenize text to token IDs
```

Set `VEXEL_METAL3=1` in the environment to force the Metal 3 execution path on macOS 26+.

### Running the Server

```bash
./vexel --model models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf serve --port 8080 --grpc-port 9090
```

Serve flags:
- `--port`: HTTP port (default: 8080).
- `--grpc-port`: gRPC port (default: 9090).
- `--max-tokens`: Max tokens per request (default: 256).
- `--max-batch-size`: Max batch size for scheduler (default: 1).
- `--grpc-tls-cert`, `--grpc-tls-key`: Optional TLS certificate and key for gRPC.
- `--timeout`: Request timeout in seconds (default: 120; `0` = no timeout).

### Text Generation

```bash
./vexel --stats --model models/qwen-3.5/Qwen3.5-0.8B-Q4_0.gguf generate \
  --prompt "How's it going?" --max-tokens 100 --temperature 0
```

Generate flags:
- `--prompt`: Input prompt (required).
- `--max-tokens`: Maximum tokens to generate (default: 64).
- `--temperature`: Sampling temperature (`0` = greedy, default: 0).
- `--stats`: Print load, prefill, and decode tok/s report (also accepted as a global flag).
- `--speculative`: Enable zero-extra-model lossless n-gram speculative decoding.
- `--show-tokens`: Dump generated token IDs and text.

**Speculative decoding examples:**
```bash
# Zero-extra-model n-gram / prompt-lookup speculation (100% lossless greedy output)
./vexel --stats --speculative --model models/qwen-3.5/Qwen3.5-0.8B-Q4_0.gguf generate \
  --prompt "How's it going?" --max-tokens 100 --temperature 0

# External draft model speculation (Qwen 3.5-0.8B and Qwen 4 35B-A3B share an identical 248,320-token vocabulary)
./vexel --stats \
  --model models/Qwen4-35B-GGUF/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf \
  --draft-model models/qwen-3.5/Qwen3.5-0.8B-Q4_0.gguf \
  generate --prompt "Write a Go function to compute the Fibonacci sequence iteratively:" --max-tokens 64

# External draft model speculation (LLaMA family)
./vexel --stats \
  --model models/llama-2-7b-chat.Q4_0.gguf \
  --draft-model models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf \
  generate --prompt "Explain how Metal command buffers work." --max-tokens 64
```

### Interactive Chat

```bash
./vexel --model models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf chat \
  --system-prompt "You are a helpful assistant."
```

### Tokenization

```bash
./vexel --model models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf tokenize \
  --input "Hello world"
# Or pipe from stdin:
echo "Hello world" | ./vexel tokenize --tokenizer path/to/tokenizer.json
```

### Benchmarking

```bash
./vexel bench --batch 128 --seq-len 128 --num-seqs 256
```

## Usage

### Go Client

Vexel provides a Go client library in `client/` for communicating with a running server.

```go
package main

import (
	"context"
	"fmt"
	"vexel/client"
)

func main() {
	c := client.New(client.Config{BaseURL: "http://localhost:8080"})

	// Blocking generation
	text, _ := c.Generate(context.Background(), "What is Go?", nil)
	fmt.Println(text)

	// Streaming generation (token-by-token)
	tokenChan, _ := c.Stream(context.Background(), "Hello, world!", nil)
	for token := range tokenChan {
		fmt.Print(token)
	}
}
```

See [`examples/client/main.go`](examples/client/main.go) for a full example with options.

### Direct Inference

For custom pipelines, you can use the runtime directly without the HTTP layer:

```go
// Load model and run prefill + decode loop
logits, _ := model.DecodeWithGPUKV(promptTokens, 0)  // prefill
nextToken := argmax(logits)

for i := 0; i < maxTokens; i++ {
	logits, _ = model.DecodeWithGPUKV([]int{nextToken}, pos)  // decode
	nextToken = argmax(logits)
	pos++
}
```

See [`examples/generate/main.go`](examples/generate/main.go) for a complete working example.

### Embedding the Server

You can embed Vexel's HTTP server into your own Go application:

```go
sched, _ := scheduler.NewScheduler(model, tok, scheduler.Config{
	MaxBatchSize:  1,
	MaxSequences:  64,
	MaxTokens:     256,
	SamplerConfig: sampler.DefaultConfig(),
})
go sched.Run(ctx)

srv := serve.NewServer(sched)
http.ListenAndServe(":8080", srv)
```

See [`examples/server/main.go`](examples/server/main.go) for a complete working example with model loading and graceful shutdown.

### HTTP API

**Generate (Blocking):**
```bash
curl -X POST http://localhost:8080/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Tell me a joke"}'
```

**Stream (SSE):**
```bash
curl -N -X POST http://localhost:8080/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Tell me a joke"}'
```

## Examples

| Example | Description | Build Tags |
|---------|-------------|------------|
| [`examples/client/`](examples/client/main.go) | HTTP client with Generate and Stream | none |
| [`examples/server/`](examples/server/main.go) | Embed Vexel server in your Go app | `metal` |
| [`examples/generate/`](examples/generate/main.go) | Direct inference loop (no HTTP) | `metal` |

Run examples with:
```bash
# Client (requires a running server)
go run ./examples/client

# Server (Metal required)
go run -tags metal ./examples/server -model path/to/model.gguf

# Direct generation (Metal required)
go run -tags metal ./examples/generate -model path/to/model.gguf -prompt "Hello!"
```

## Architecture

```
client/              Go HTTP client library (no Metal dependency)
inference/
  cmd/vexel/         Unified CLI binary (serve, generate, chat, bench, tokenize)
  cmd/vexel/internal REPL and chat loop implementation
  backend/metal/     Metal GPU backend and kernel dispatch
  runtime/           Model loading, weight management, inference loop
  scheduler/         Continuous batching scheduler with metrics
  serve/             HTTP server (/generate, /stream endpoints)
  pkg/
    gguf/            GGUF model format parser
    tokenizer/       Tokenizer with chat template support
    sampler/         Temperature, top-k, top-p sampling
examples/            Usage examples (client, server, direct generation)
scripts/             Performance harness and benchmarking tools
```

## Performance

### Metal 4 & Speculative Decoding (Apple M3 Pro, 18 GPU cores, 150 GB/s UMA)

Measured warm with greedy decoding (`--temperature 0`) using native Metal 4:

| Workload | Mode | Prefill | Decode | Total |
|----------|------|---------|--------|-------|
| Qwen3.5-0.8B Q4_0 (`"How's it going?"`, 20 tok) | Metal 4 | 19.2 ms (261 tok/s) | 102.8 ms (184.8 tok/s) | 166.6 ms (`load: 44.2 ms`) |
| Qwen3.5-0.8B Q4_0 (`"How's it going?"`, 100 tok) | Metal 4 | 20.3 ms (246 tok/s) | 539.6 ms (183.5 tok/s) | 621.0 ms |
| Qwen3.5-0.8B Q4_0 (`"How's it going?"`, 100 tok) | Metal 4 + `--speculative` | 21.5 ms (233 tok/s) | 399.6 ms (**247.7 tok/s**) | 474.1 ms |
| Qwen3.5-0.8B Q4_0 (structured edit, 120 tok) | Metal 4 | 82.1 ms (852 tok/s) | 693.9 ms (171.5 tok/s) | 831.2 ms |
| Qwen3.5-0.8B Q4_0 (structured edit, 120 tok) | Metal 4 + `--speculative` | 87.5 ms (800 tok/s) | 232–460 ms (**258–512 tok/s**) | 372–613 ms |
| LLaMA 2 7B Q4_0 (64 tok, warm) | Metal 4 | 47.9–379 ms (104–338 tok/s)* | 1941.6 ms (32.4 tok/s, 77% BW) | 2242.5 ms (`load: 97.9 ms`) |
| LLaMA 2 7B Q4_0 (prose, 64 tok) | Metal 4 + `--draft-model` TinyLlama-1.1B | 315.1 ms (41.3 tok/s) | 1433.2 ms (**44.0 tok/s**) | 2266.5 ms |
| Qwen 4 35B-A3B Q4_K (3-shard 30.6 GB, 64 tok, warm) | Metal 4 | 642.6 ms (18.7–27.8 tok/s @ 12–20 tok) | 2091 ms (**28.5–30.7 tok/s**) | 2780 ms (`load: 44–48 ms`) |
| Qwen 4 35B-A3B Q4_K (JSON edit, 96 tok) | Metal 4 | 1221.9 ms (**91.7 tok/s** @ 112 tok) | 3093 ms (**30.7 tok/s**) | 4364 ms |
| Qwen 4 35B-A3B Q4_K (JSON edit, 96 tok) | Metal 4 + `--speculative` | 1396.0 ms (80.2 tok/s @ 112 tok) | 1868 ms (**50.9 tok/s**, 84% acc; 65.7 tok/s on Metal 3) | 3310 ms |
| Qwen 4 35B-A3B Q4_K (JSON edit, 96 tok) | Metal 4 + `--draft-model` Qwen3.5-0.8B | 843.8 ms (**132.7 tok/s** @ 112 tok) | 2235 ms (**42.5 tok/s**, 90% acc) | 3845 ms |

*\*Warm `TestThroughputPrefill` on LLaMA 2 7B Q4_0: 104.3 tok/s @ 5 tok, 311.0 tok/s @ 32 tok, 337.7 tok/s @ 128 tok.*

**Head-to-head vs pre-optimization baselines (same M3 Pro):**
- **Qwen 4 35B-A3B Q4_K (`a9e2314` → optimized Metal 4):** Pure decode `19.8–20.6 → 28.5–30.7 tok/s` (**1.45–1.55×**, ~75% of 150 GB/s UMA roofline on 3.31 GB active weights/tok), prefill `19.2 → 91.7–132.7 tok/s` (**4.8–6.9×** @ 112 tok), 64-tok CLI wall time `4.59 s → 2.78 s` (**1.65×**), and **`42.5–50.9 tok/s`** (**2.1–2.5×** on Metal 4; up to **65.7 tok/s / 3.3×** on Metal 3) with lossless speculative decoding (`--draft-model Qwen3.5-0.8B` or `--speculative`).
- **LLaMA 2 7B Q4_0 (`53db876` → Metal 4):** Model load `~1,030 ms → 97.9 ms` (**10.5× faster**), prefill 5 tok `46.5 → 104.3 tok/s` (**2.24×**), prefill 32 tok `216.5 → 311.0 tok/s` (**1.44×**), decode `32.0 → 32.5 tok/s` with p99 latency `35.97 → 31.73 ms` (`-12%`), CLI 64-token wall time `3.12 s → 2.31 s` (**1.35×**).
- **Qwen 3.5-0.8B Q4_0 (`8c4ff30` → Metal 4):** 20-token wall time `~1.73 s → 0.19 s` (**~9.1× faster**), prefill `123 → 261 tok/s` (**2.12×**), decode `129 → 184.8 tok/s` (**1.43×**; **247.7 tok/s / 1.94×** on 100 tok with `--speculative`).

**Key optimizations:**
- **Zero-copy mmap startup (~44 ms on 0.8B / 35B-A3B, ~98 ms on 7B):** Buffered single-pass GGUF parsing, `newBufferWithBytesNoCopy` with parallel page prefaulting, overlapped Metal + tokenizer initialization, and compact lazy/prewarmed compute pipeline batches.
- **Native Metal 4 execution engine:** Double-buffered `MTL4CommandAllocator` / `MTL4CommandBuffer` slots, `MTL4ArgumentTable` GPU virtual address binding, unified compute+blit `MTL4ComputeCommandEncoder` (eliminating encoder switches and fences), untracked buffers via `MTLResidencySet`, and `MTLSharedEvent` synchronization.
- **Hardware 8×8 MMA & fused kernels:** `simdgroup_matrix` MMA prefill (`Q4_0`, `Q8_0`, `BF16`), vectorized small-`M` (`2 <= M <= 8`) kernels (`Q4_0`, `Q6_K`, `Q8_0`, `BF16`, `F32`), vectorized `Q4_K` sparse MoE expert kernels, fused Hyper-Connection (`HCCombine+GroupedRMSNorm`, `HCUp+SigmoidMean`), fused RMSNorm+QKV+gate, FP16-state Gated DeltaNet decode, and GPU-side argmax.
- **Lossless speculative decoding:** Zero-extra-model n-gram / prompt-lookup drafting (`--speculative`) and external draft-model drafting (`--draft-model`) on an isolated child Metal backend/residency set, with O(1) GPU state checkpoint/rollback for hybrid DeltaNet and Qwen 4 PLE layers.

### Competitive Benchmarks (Apple M3 Max, 128 GB, 400 GB/s UMA — LLaMA 2 7B)

**Q4_0 (3.56 GB):**

| Metric | Vexel | llama.cpp | MLX | Gap (vs llama.cpp) |
|--------|-------|-----------|-----|--------------------|
| Decode throughput | 64.8 tok/s | 76.3 tok/s | 83.5 tok/s | -15.1% |
| Decode ctx degradation (16→512) | ~-10% | -2.7% | -2.5% | — |
| Prefill (128 tokens) | 717 tok/s | 803 tok/s | 725 tok/s | -10.7% |
| Model load time | ~885 ms | ~1100 ms | — | +20% faster |

**Q4_K_M (4.08 GB) — optimized kernels:**

| Metric | Vexel | vs Q4_0 | Before Optimization |
|--------|-------|---------|---------------------|
| Decode throughput | 53.5 tok/s | 0.84x | 14.2 tok/s (3.8x faster) |
| Prefill (128 tokens) | 220.4 tok/s | 0.58x | 16.6 tok/s (13.3x faster) |
| Context degradation (16→512) | -10.8% | — | — |

Vexel achieves **85% of llama.cpp's decode throughput** and **89% of its prefill throughput** on LLaMA 2 7B Q4_0 (M3 Max), with custom sub-block strided decode and simdgroup tiled prefill kernels for Q4_K_M.

**Flash Attention:** Tiled split-KV decode with online softmax reduced context
scaling degradation from -24.5% to ~-10% (ctx=16 → ctx=512).

See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for detailed analysis,
context-length scaling data, and optimization roadmap.

**Where Vexel differentiates:**
- Native Metal 4 execution with automatic Metal 3 fallback
- Lossless speculative decoding (`--speculative` and `--draft-model`) across both attention and hybrid DeltaNet models
- Go scheduler with continuous batching (multi-client throughput)
- gRPC + HTTP dual protocol for production serving
- Single binary deployment — no Python dependency chain
- Fast cold start via zero-copy mmap (~40 ms on 0.8B models)

Run the benchmark suite:
```bash
# Quick per-run load / prefill / decode report
./vexel --stats --model path/to/model.gguf generate --prompt "Hello!" --max-tokens 64

# Unit-level benchmarks
go test -tags metal -run TestThroughput -v ./inference/runtime/
go test -tags metal -run TestLatency -v ./inference/runtime/

# Competitive benchmarks (vs llama.cpp, MLX, Ollama)
./benchmarks/run_benchmark.sh --model path/to/model.gguf --engines vexel,llama

# Scheduling benchmarks via CLI
./vexel bench --batch 128 --seq-len 128 --num-seqs 256
```

## Performance & Correctness Harness

Use the provided harness to compare Vexel (Metal) against `llama.cpp` on a fixed prompt set.

### Requirements
- Model: default `models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf` (override with `MODEL_PATH`).
- Vexel binary: default `./vexel` (override with `VEXEL_BIN`).
- llama.cpp binary: default `llama-cli` (override with `LLAMA_BIN`).

### Run
```bash
bash scripts/perf_harness.sh
```

The harness uses deterministic sampling (`temp=0`) to make correctness comparisons meaningful.

Environment overrides:
- `MODEL_PATH` – GGUF model path
- `VEXEL_BIN` – path to Vexel binary
- `LLAMA_BIN` – path to llama.cpp binary
- `OUT_DIR` – output directory (default `perf_reports`)
