//go:build metal && darwin && cgo

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"vexel/inference/backend/metal"
	"vexel/inference/cmd/vexel/internal"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/safetensors"
	"vexel/inference/pkg/sampler"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
	"vexel/inference/scheduler"
	"vexel/inference/serve"
	"vexel/inference/tensor"
)

// computeMaxContextLen chooses a safe GPU KV cache window sized from the model's
// configured MaxSeqLen and the requested generation budget (avoiding hardcoded 2048
// overflows while also avoiding multi-GB KV allocations on 128K-context models).
func computeMaxContextLen(cfg runtime.ModelConfig, maxTokens int) int {
	ctxLen := 4096
	if maxTokens+2048 > ctxLen {
		ctxLen = maxTokens + 2048
	}
	if cfg.MaxSeqLen > 0 && ctxLen > cfg.MaxSeqLen {
		ctxLen = cfg.MaxSeqLen
	}
	if ctxLen > 32768 {
		ctxLen = 32768
	}
	if ctxLen < 256 {
		ctxLen = 256
	}
	return ctxLen
}

// computeServeKVBlocks chooses the number of 16-token FP16 paged KV blocks for continuous
// batched serving, balancing concurrency with a safe UMA memory ceiling (~2 GiB KV budget).
func computeServeKVBlocks(cfg runtime.ModelConfig, maxBatchSize, maxTokens, explicitBlocks int) int {
	if explicitBlocks > 0 {
		return explicitBlocks
	}
	const blockSize = 16
	perSeqTokens := maxTokens * 2
	if perSeqTokens < 1024 {
		perSeqTokens = 1024
	}
	wantBlocks := (maxBatchSize*perSeqTokens + blockSize - 1) / blockSize
	if wantBlocks < 64 {
		wantBlocks = 64
	}
	// Compute bytes per physical block across all own-KV layers (FP16 K + V).
	var bytesPerBlock int64
	for il := 0; il < cfg.NumHiddenLayers; il++ {
		if cfg.LayerKVSource(il) != il {
			continue
		}
		bytesPerBlock += int64(2 * blockSize * cfg.LayerNumKVHeads(il) * cfg.LayerHeadDim(il) * 2)
	}
	if bytesPerBlock > 0 {
		const maxKVBytes int64 = 2 << 30 // 2 GiB cap
		capBlocks := int(maxKVBytes / bytesPerBlock)
		if capBlocks < 32 {
			capBlocks = 32
		}
		if wantBlocks > capBlocks {
			wantBlocks = capBlocks
		}
	}
	return wantBlocks
}

// initModel loads the model from a GGUF file and returns the runtime, tokenizer, and backend.
// This is shared setup used by serve, generate, and chat subcommands.
func initModel(modelPath string, tokenizerPath string, maxTokens int, verbose int) (*runtime.ModelRuntime, *tokenizer.Tokenizer, *metal.Backend, error) {
	return initModelWithLogitsRows(modelPath, tokenizerPath, maxTokens, 16, verbose)
}

func initModelWithLogitsRows(modelPath string, tokenizerPath string, maxTokens int, maxLogitsRows int, verbose int) (*runtime.ModelRuntime, *tokenizer.Tokenizer, *metal.Backend, error) {
	if modelPath == "" {
		return nil, nil, nil, fmt.Errorf("--model flag is required")
	}

	// Direct HuggingFace safetensors directory or file path (standard HF models & specialized archs).
	if safetensors.IsSafetensorsPath(modelPath) {
		return initSafetensorsModel(modelPath, tokenizerPath, maxTokens, maxLogitsRows, verbose)
	}

	// Overlap Metal backend initialization with GGUF header parsing & tokenizer loading.
	type metalInitRes struct {
		backend *metal.Backend
		err     error
	}
	metalCh := make(chan metalInitRes, 1)
	go func() {
		b, err := metal.NewBackend(0)
		metalCh <- metalInitRes{backend: b, err: err}
	}()

	gf, err := gguf.Open(modelPath)
	if err != nil {
		res := <-metalCh
		if res.backend != nil {
			res.backend.Close()
		}
		return nil, nil, nil, fmt.Errorf("open GGUF: %w", err)
	}
	modelCfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())

	// Build tokenizer concurrently with Metal init and weight mmap/prefaulting.
	type tokInitRes struct {
		tok *tokenizer.Tokenizer
		err error
		src string
	}
	tokCh := make(chan tokInitRes, 1)
	go func() {
		if tokenizerPath != "" {
			t, e := tokenizer.Load(tokenizerPath)
			tokCh <- tokInitRes{tok: t, err: e, src: tokenizerPath}
			return
		}
		t, e := tokenizer.FromGGUF(gf)
		if e == nil {
			tokCh <- tokInitRes{tok: t, src: modelPath}
			return
		}
		fallbackPath := filepath.Join(filepath.Dir(modelPath), "tokenizer.json")
		t, e = tokenizer.Load(fallbackPath)
		if e == nil {
			tokCh <- tokInitRes{tok: t, src: fallbackPath}
			return
		}
		tokCh <- tokInitRes{err: fmt.Errorf("no tokenizer found in GGUF or %s", fallbackPath)}
	}()

	res := <-metalCh
	if res.err != nil {
		<-tokCh
		gf.Close()
		return nil, nil, nil, fmt.Errorf("metal backend: %w", res.err)
	}
	gpuBackend := res.backend

	// Arena must be sized for the maximum batch size in any forward pass.
	// During prefill, batchSize = prompt length, which can be up to maxContextLen.
	// During decode, batchSize = 1 (or small batch for concurrent requests).
	// Use the KV cache context length as the upper bound for prefill.
	maxContextLen := computeMaxContextLen(modelCfg, maxTokens)
	maxBatchSize := maxContextLen
	if maxTokens > maxBatchSize {
		maxBatchSize = maxTokens
	}

	memCtx := memory.NewInferenceContext(tensor.Metal)
	totalScratch := modelCfg.GPUKVArenaBytesForBatch(maxBatchSize, maxLogitsRows)
	memCtx.AddArenaWithBackend(memory.Scratch, int(totalScratch), gpuBackend.Alloc)

	model, err := runtime.NewModelRuntime(gpuBackend, memCtx, nil, modelCfg)
	if err != nil {
		<-tokCh
		gf.Close()
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("create runtime: %w", err)
	}

	if verbose > 0 {
		log.Printf("Loading weights from %s...", modelPath)
	}
	if err := model.LoadWeightsFromGGUF(gf); err != nil {
		<-tokCh
		gf.Close()
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("load weights: %w", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		<-tokCh
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("copy weights: %w", err)
	}
	model.CreateGPUKVCache(maxContextLen)
	model.SetupRoPEFreqs()
	model.PrewarmBackend()

	// Initialize GPU scratch allocator for decode & short-prompt prefill bump allocation.
	// Architectures that use pooled per-pass allocations skip wiring an unused scratch buffer.
	if os.Getenv("VEXEL_NO_SCRATCH") != "1" && !modelCfg.UsesPooledIntermediates() {
		decodeScratchBytes := modelCfg.BlockScratchBytes(32) + 32*256
		if err := gpuBackend.InitScratch(int(decodeScratchBytes)); err != nil {
			log.Printf("[WARNING] GPU scratch allocator init failed, falling back to pool alloc: %v", err)
		}
	}

	tokRes := <-tokCh
	if tokRes.err != nil {
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("load tokenizer: %w", tokRes.err)
	}
	tok := tokRes.tok
	if tokenizerPath == "" {
		log.Printf("Loaded tokenizer from %s", tokRes.src)
	}
	if verbose > 2 {
		fmt.Print(tok.Dump())
	}

	return model, tok, gpuBackend, nil
}

// initSafetensorsModel loads any HuggingFace safetensors model directory or file
// (standard decoder-only transformers and specialized architectures) with zero-copy Metal mmap.
func initSafetensorsModel(modelPath string, tokenizerPath string, maxTokens int, maxLogitsRows int, verbose int) (*runtime.ModelRuntime, *tokenizer.Tokenizer, *metal.Backend, error) {
	meta, err := runtime.LoadSafetensorsConfig(modelPath)
	if err != nil {
		return nil, nil, nil, err
	}
	modelCfg := meta.Config

	type metalInitRes struct {
		backend *metal.Backend
		err     error
	}
	metalCh := make(chan metalInitRes, 1)
	go func() {
		var b *metal.Backend
		var err error
		if meta.PreferMetal3 && os.Getenv("VEXEL_METAL4") != "1" {
			b, err = metal.NewBackendMetal3(0)
		} else {
			b, err = metal.NewBackend(0)
		}
		metalCh <- metalInitRes{backend: b, err: err}
	}()

	tokSrc := tokenizerPath
	if tokSrc == "" {
		tokSrc = filepath.Join(meta.ModelDir, "tokenizer.json")
	}
	type tokInitRes struct {
		tok *tokenizer.Tokenizer
		err error
	}
	tokCh := make(chan tokInitRes, 1)
	go func() {
		t, e := tokenizer.Load(tokSrc)
		if e == nil {
			if len(meta.EOSTokenIDs) > 0 {
				t.SetStopTokens(meta.EOSTokenIDs)
			} else if meta.EOSTokenID > 0 {
				t.SetEOS(meta.EOSTokenID)
			}
			t.SetAddBOS(meta.AddBOS)
		}
		tokCh <- tokInitRes{tok: t, err: e}
	}()

	res := <-metalCh
	if res.err != nil {
		<-tokCh
		return nil, nil, nil, fmt.Errorf("metal backend: %w", res.err)
	}
	gpuBackend := res.backend

	maxContextLen := computeMaxContextLen(modelCfg, maxTokens)
	maxBatchSize := maxContextLen
	if maxTokens > maxBatchSize {
		maxBatchSize = maxTokens
	}
	memCtx := memory.NewInferenceContext(tensor.Metal)
	totalScratch := modelCfg.GPUKVArenaBytesForBatch(maxBatchSize, maxLogitsRows)
	memCtx.AddArenaWithBackend(memory.Scratch, int(totalScratch), gpuBackend.Alloc)

	model, err := runtime.NewModelRuntime(gpuBackend, memCtx, nil, modelCfg)
	if err != nil {
		<-tokCh
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("create runtime: %w", err)
	}
	if verbose > 0 {
		log.Printf("Loading safetensors (%s) from %s...", modelCfg.Architecture, modelPath)
	}
	if err := model.LoadSafetensors(modelPath); err != nil {
		<-tokCh
		gpuBackend.Close()
		return nil, nil, nil, err
	}
	model.CreateGPUKVCache(maxContextLen)
	model.SetupRoPEFreqs()
	model.PrewarmBackend()

	if os.Getenv("VEXEL_NO_SCRATCH") != "1" && !modelCfg.UsesPooledIntermediates() {
		decodeScratchBytes := modelCfg.BlockScratchBytes(32) + 32*256
		if err := gpuBackend.InitScratch(int(decodeScratchBytes)); err != nil {
			log.Printf("[WARNING] GPU scratch allocator init failed, falling back to pool alloc: %v", err)
		}
	}

	tokRes := <-tokCh
	if tokRes.err != nil {
		gpuBackend.Close()
		return nil, nil, nil, fmt.Errorf("load tokenizer %s: %w", tokSrc, tokRes.err)
	}
	if tokenizerPath == "" {
		log.Printf("Loaded tokenizer from %s", tokSrc)
	}
	if verbose > 2 {
		fmt.Print(tokRes.tok.Dump())
	}
	return model, tokRes.tok, gpuBackend, nil
}

// loadDraftModel loads a separate draft model for speculative decoding on a child
// Metal backend sharing the parent's compiled shaders/pipelines while isolating its
// small (~0.5 GB) MTLResidencySet and command queue from a large target model (~20+ GB).
func loadDraftModel(draftPath string, gpuBackend *metal.Backend, targetMaxSeqLen int, maxTokens int, verbose int) (*runtime.ModelRuntime, *metal.Backend, error) {
	draftBackend, err := gpuBackend.NewChildBackend()
	if err != nil {
		return nil, nil, fmt.Errorf("draft metal backend: %w", err)
	}
	gf, err := gguf.Open(draftPath)
	if err != nil {
		draftBackend.Close()
		return nil, nil, fmt.Errorf("open draft GGUF: %w", err)
	}
	draftCfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())

	maxContextLen := computeMaxContextLen(draftCfg, maxTokens)
	if targetMaxSeqLen > maxContextLen {
		maxContextLen = targetMaxSeqLen
	}
	maxBatchSize := maxContextLen
	if maxTokens > maxBatchSize {
		maxBatchSize = maxTokens
	}

	memCtx := memory.NewInferenceContext(tensor.Metal)
	totalScratch := draftCfg.GPUKVArenaBytes(maxBatchSize)
	memCtx.AddArenaWithBackend(memory.Scratch, int(totalScratch), draftBackend.Alloc)

	draft, err := runtime.NewModelRuntime(draftBackend, memCtx, nil, draftCfg)
	if err != nil {
		gf.Close()
		draftBackend.Close()
		return nil, nil, fmt.Errorf("create draft runtime: %w", err)
	}

	if verbose > 0 {
		log.Printf("Loading draft model from %s...", draftPath)
	}
	if err := draft.LoadWeightsFromGGUF(gf); err != nil {
		gf.Close()
		draftBackend.Close()
		return nil, nil, fmt.Errorf("load draft weights: %w", err)
	}
	if err := draft.CopyWeightsToDevice(); err != nil {
		draftBackend.Close()
		return nil, nil, fmt.Errorf("copy draft weights: %w", err)
	}
	draft.CreateGPUKVCache(maxContextLen)
	draft.SetupRoPEFreqs()
	draft.PrewarmBackend()
	if os.Getenv("VEXEL_NO_SCRATCH") != "1" && !draftCfg.UsesPooledIntermediates() {
		draftScratchBytes := draftCfg.BlockScratchBytes(32) + 32*256
		if err := draftBackend.InitScratch(int(draftScratchBytes)); err != nil {
			log.Printf("[WARNING] Draft GPU scratch allocator init failed: %v", err)
		}
	}

	return draft, draftBackend, nil
}

// configureSpeculator attaches the appropriate speculative decoding strategy
// (external --draft-model, native model-bundled BlockDrafter, or zero-weight
// n-gram prompt lookup) to sched. The returned cleanup func releases any child
// Metal backends/drafters and MUST be deferred before closing the parent gpuBackend.
func configureSpeculator(
	sched *scheduler.Scheduler,
	model *runtime.ModelRuntime,
	gpuBackend *metal.Backend,
	globals GlobalFlags,
	samplerCfg sampler.Config,
	enableSpeculative bool,
	maxTokens int,
) (cleanup func(), err error) {
	noop := func() {}
	if globals.DraftModel != "" {
		targetCtx := 4096
		if c := model.GPUKVCache(); c != nil {
			targetCtx = c.MaxSeqLen()
		}
		draft, draftBackend, err := loadDraftModel(globals.DraftModel, gpuBackend, targetCtx, maxTokens, globals.Verbose)
		if err != nil {
			return noop, fmt.Errorf("load draft model: %w", err)
		}
		specConfig := scheduler.DefaultSpeculativeConfig()
		samp := sampler.New(samplerCfg, time.Now().UnixNano())
		spec, err := scheduler.NewDraftModelSpeculator(model, draft, samp, specConfig)
		if err != nil {
			draft.Close()
			draftBackend.Close()
			return noop, fmt.Errorf("create draft model speculator: %w", err)
		}
		sched.SetSpeculator(spec)
		if globals.Verbose > 0 {
			log.Printf("Using speculative decoding with draft model: %s", globals.DraftModel)
		}
		return func() {
			draft.Close()
			draftBackend.Close()
		}, nil
	}

	if enableSpeculative {
		maxSeqLen := 4096
		if c := model.GPUKVCache(); c != nil && c.MaxSeqLen() > maxSeqLen {
			maxSeqLen = c.MaxSeqLen()
		}
		if maxTokens+1024 > maxSeqLen {
			maxSeqLen = maxTokens + 1024
		}
		drafter, hasNative, err := runtime.LoadNativeDrafter(model, globals.Model, maxSeqLen)
		if err != nil {
			return noop, fmt.Errorf("load native drafter: %w", err)
		}
		if hasNative {
			if cache := model.GPUKVCache(); cache != nil {
				cache.EnableSpeculativeCheckpoints(drafter.BlockSize())
			}
			spec, err := scheduler.NewBlockDrafterSpeculator(drafter)
			if err != nil {
				drafter.Close()
				return noop, fmt.Errorf("create block drafter speculator: %w", err)
			}
			sched.SetSpeculator(spec)
			if globals.Verbose > 0 {
				log.Printf("Using lossless %s speculative decoding (block=%d, gamma=%d)", drafter.Name(), drafter.BlockSize(), drafter.Gamma())
			}
			return drafter.Close, nil
		}

		sched.SetSpeculator(scheduler.NewNGramSpeculator(6))
		if globals.Verbose > 0 {
			log.Printf("Using lossless n-gram / prompt-lookup speculative decoding")
		}
		return noop, nil
	}

	return noop, nil
}

// runServe starts the HTTP inference server.
func runServe(globals GlobalFlags, args []string) error {
	sf, err := parseServeFlags(subcommandArgs(args))
	if err != nil {
		return err
	}

	logitsRows := sf.MaxBatchSize
	if logitsRows < 16 {
		logitsRows = 16
	}
	model, tok, gpuBackend, err := initModelWithLogitsRows(globals.Model, globals.Tokenizer, sf.MaxTokens, logitsRows, globals.Verbose)
	if err != nil {
		return err
	}
	defer model.Close()
	defer gpuBackend.Close()

	// Enable FP16 paged continuous batching when serving concurrent batches on supported models
	// (skip when single-sequence speculative decoding or --max-batch-size=1 is requested).
	hasSpec := globals.Speculative || globals.DraftModel != ""
	batchMode := "single-sequence GPUKVCache"
	if sf.MaxBatchSize > 1 && !hasSpec && model.SupportsPagedBatching() {
		kvBlocks := computeServeKVBlocks(model.Config(), sf.MaxBatchSize, sf.MaxTokens, sf.KVBlocks)
		if pool, perr := model.EnablePagedBatching(16, kvBlocks); perr == nil {
			batchMode = fmt.Sprintf("FP16 paged continuous batching (max_batch=%d, blocks=%d x 16 tok = %d KV slots)",
				sf.MaxBatchSize, pool.MaxBlocks(), pool.MaxBlocks()*pool.BlockSize())
		} else {
			log.Printf("[WARNING] Continuous batching init failed, falling back to GPUKVCache: %v", perr)
		}
	}

	schedConfig := scheduler.Config{
		MaxBatchSize:  sf.MaxBatchSize,
		MaxSequences:  64,
		MaxTokens:     sf.MaxTokens,
		SamplerConfig: sampler.DefaultConfig(),
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sched, err := scheduler.NewScheduler(model, tok, schedConfig)
	if err != nil {
		return fmt.Errorf("create scheduler: %w", err)
	}
	specCleanup, err := configureSpeculator(sched, model, gpuBackend, globals, schedConfig.SamplerConfig, globals.Speculative, sf.MaxTokens)
	if err != nil {
		return err
	}
	defer specCleanup()

	schedDone := make(chan struct{})
	go func() {
		defer close(schedDone)
		if err := sched.Run(ctx); err != nil {
			log.Printf("Scheduler stopped: %v", err)
		}
	}()
	// Ensure scheduler exits cleanly before deferred specCleanup / model.Close / gpuBackend.Close run.
	defer func() {
		cancel()
		<-schedDone
	}()

	srvCfg := serve.Config{
		RequestTimeout: time.Duration(sf.RequestTimeout) * time.Second,
	}
	srv := serve.NewServerWithConfig(sched, srvCfg)
	addr := fmt.Sprintf(":%d", sf.Port)
	httpServer := &http.Server{Addr: addr, Handler: srv}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		log.Println("Shutting down...")
		cancel()
		httpServer.Close()
	}()

	log.Printf("Vexel server listening on http://localhost%s (%s)", addr, batchMode)
	log.Printf("  POST /generate        — blocking text generation")
	log.Printf("  POST /stream          — SSE token streaming")
	log.Printf("  POST /v1/completions  — OpenAI-compatible completions (blocking & stream)")
	log.Printf("  GET  /metrics         — scheduler throughput & KV block stats")
	log.Printf("  GET  /health          — health check")
	if err := httpServer.ListenAndServe(); err != http.ErrServerClosed {
		return fmt.Errorf("server: %w", err)
	}
	return nil
}

// runGenerate runs one-shot text generation, streaming tokens to stdout.
func runGenerate(globals GlobalFlags, args []string) error {
	gf, err := parseGenerateFlags(subcommandArgs(args))
	if err != nil {
		return err
	}
	if gf.Prompt == "" {
		return fmt.Errorf("--prompt is required")
	}

	totalStart := time.Now()
	model, tok, gpuBackend, err := initModel(globals.Model, globals.Tokenizer, gf.MaxTokens, globals.Verbose)
	if err != nil {
		return err
	}
	defer model.Close()
	defer gpuBackend.Close()
	loadDuration := time.Since(totalStart)

	samplerCfg := sampler.DefaultConfig()
	samplerCfg.Temperature = float32(gf.Temperature)

	schedConfig := scheduler.Config{
		MaxBatchSize:  1,
		MaxSequences:  1,
		MaxTokens:     gf.MaxTokens,
		SamplerConfig: samplerCfg,
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sched, err := scheduler.NewScheduler(model, tok, schedConfig)
	if err != nil {
		return fmt.Errorf("create scheduler: %w", err)
	}
	specCleanup, err := configureSpeculator(sched, model, gpuBackend, globals, samplerCfg, globals.Speculative || gf.Speculative, gf.MaxTokens)
	if err != nil {
		return err
	}
	defer specCleanup()

	schedDone := make(chan struct{})
	go func() {
		defer close(schedDone)
		if err := sched.Run(ctx); err != nil && err != context.Canceled {
			log.Printf("Scheduler stopped: %v", err)
		}
	}()
	defer func() {
		cancel()
		<-schedDone
	}()

	genStart := time.Now()
	seqID := scheduler.SequenceID(1)
	seq := scheduler.NewSequence(seqID, gf.Prompt)
	sched.AddSequence(seq)

	var observedTTFT time.Duration
	tokenCount := 0
	for token := range seq.TokenChan() {
		if tokenCount == 0 {
			observedTTFT = time.Since(genStart)
		}
		if gf.ShowTokens {
			fmt.Printf("%d: %q\n", token.ID, token.Text)
		} else {
			fmt.Print(token.Text)
		}
		tokenCount++
	}
	if !gf.ShowTokens {
		fmt.Println()
	}

	if globals.Stats || gf.Stats || globals.Verbose > 0 {
		m := sched.Metrics()
		totalDuration := time.Since(totalStart)
		ttft := resolveTTFT(seq.TTFT(), observedTTFT, m.LastTTFT)
		fmt.Fprintln(os.Stderr, formatStatsLine(loadDuration, ttft, totalDuration, m))
		if sched.HasSpeculator() {
			fmt.Fprintln(os.Stderr, formatSpecStatsLine(sched.SpecMetrics()))
		}
	}

	if os.Getenv("VEXEL_DECODE_TIMING") == "1" {
		runtime.PrintDecodeTiming()
	}

	cancel()
	return nil
}

// runChat starts the interactive chat REPL. Implemented in Phase 2.
func runChat(globals GlobalFlags, args []string) error {
	cf, err := parseChatFlags(subcommandArgs(args))
	if err != nil {
		return err
	}

	model, tok, gpuBackend, err := initModel(globals.Model, globals.Tokenizer, 256, globals.Verbose)
	if err != nil {
		return err
	}
	defer model.Close()
	defer gpuBackend.Close()

	chatSamplerCfg := sampler.DefaultConfig()
	sched, err := scheduler.NewScheduler(model, tok, scheduler.Config{
		MaxBatchSize:  1,
		MaxSequences:  1,
		MaxTokens:     256,
		SamplerConfig: chatSamplerCfg,
	})
	if err != nil {
		return fmt.Errorf("create scheduler: %w", err)
	}
	specCleanup, err := configureSpeculator(sched, model, gpuBackend, globals, chatSamplerCfg, globals.Speculative, 256)
	if err != nil {
		return err
	}
	defer specCleanup()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	schedDone := make(chan struct{})
	go func() {
		defer close(schedDone)
		if err := sched.Run(ctx); err != nil && err != context.Canceled {
			log.Printf("Scheduler stopped: %v", err)
		}
	}()
	defer func() {
		cancel()
		<-schedDone
	}()

	config := internal.REPLConfig{
		ChatMode:     !cf.NoChatTemplate,
		SystemPrompt: cf.SystemPrompt,
	}
	return internal.RunChatLoopWithConfig(os.Stdin, os.Stdout, sched, config)
}

// runBench runs scheduling benchmarks.
func runBench(globals GlobalFlags, args []string) error {
	bf, err := parseBenchFlags(subcommandArgs(args))
	if err != nil {
		return err
	}

	cfg := runtime.Llama3_8B()
	plan := cfg.MemoryPlan(bf.BatchSize, bf.SeqLen, tensor.Q4_0)
	fmt.Printf("Estimated Memory Usage:\n  Weights: %.2f GB\n  KV Cache: %.2f GB\n  Scratch: %.2f GB\n  Total: %.2f GB\n",
		toGB(plan.Weights), toGB(plan.KV), toGB(plan.Scratch), toGB(plan.Total))

	rt := &runtime.ModelRuntime{}
	sched, err := scheduler.NewScheduler(rt, nil, scheduler.Config{
		MaxBatchSize: bf.BatchSize,
		MaxSequences: bf.NumSeqs,
	})
	if err != nil {
		return fmt.Errorf("create scheduler: %w", err)
	}

	start := time.Now()
	for i := 0; i < bf.NumSeqs; i++ {
		sched.AddSequence(scheduler.NewSequence(scheduler.SequenceID(i), "Benchmark Prompt"))
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	log.Println("Running benchmark...")
	if err := sched.Run(ctx); err != nil {
		log.Printf("Scheduler finished with: %v", err)
	}

	duration := time.Since(start)
	metrics := sched.Metrics()
	throughput := float64(metrics.TotalTokens) / duration.Seconds()

	fmt.Printf("\nResults:\n")
	fmt.Printf("  Duration: %v\n", duration)
	fmt.Printf("  Total Tokens: %d\n", metrics.TotalTokens)
	fmt.Printf("  Throughput: %.2f tokens/sec\n", throughput)

	return nil
}

func toGB(bytes int64) float64 {
	return float64(bytes) / 1024 / 1024 / 1024
}

// runTokenize tokenizes input text. Implemented in Phase 3.
func runTokenize(globals GlobalFlags, args []string) error {
	tf, err := parseTokenizeFlags(subcommandArgs(args))
	if err != nil {
		return err
	}

	var tok *tokenizer.Tokenizer
	if globals.Tokenizer != "" {
		tok, err = tokenizer.Load(globals.Tokenizer)
		if err != nil {
			return fmt.Errorf("load tokenizer: %w", err)
		}
	} else if globals.Model != "" {
		gf, err := gguf.Open(globals.Model)
		if err != nil {
			return fmt.Errorf("open GGUF: %w", err)
		}
		tok, err = tokenizer.FromGGUF(gf)
		if err != nil {
			fallbackPath := filepath.Join(filepath.Dir(globals.Model), "tokenizer.json")
			tok, err = tokenizer.Load(fallbackPath)
			if err != nil {
				gf.Close()
				return fmt.Errorf("no tokenizer found in GGUF or %s", fallbackPath)
			}
		}
		gf.Close()
	}

	if tok == nil {
		return fmt.Errorf("--tokenizer flag is required (or --model to infer)")
	}

	if globals.Verbose > 2 {
		fmt.Print(tok.Dump())
	}

	input := tf.Input
	if input == "" {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			return fmt.Errorf("read stdin: %w", err)
		}
		input = string(b)
	}

	ids, err := tok.Encode(input)
	if err != nil {
		return fmt.Errorf("encode: %w", err)
	}

	return json.NewEncoder(os.Stdout).Encode(ids)
}
