//go:build metal && darwin && cgo

package runtime_test

import (
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"

	"vexel/inference/backend/cpu"
	"vexel/inference/backend/metal"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
	"vexel/inference/tensor"
)

const qwen35ModelPath = "../../models/qwen-3.5/Qwen3.5-0.8B-Q4_0.gguf"

func readLogits(b interface {
	ToHost([]byte, tensor.DevicePtr)
	Sync()
}, logits tensor.Tensor, vocabSize int) []float32 {
	raw := make([]byte, vocabSize*4)
	b.Sync()
	b.ToHost(raw, logits.DevicePtr())
	b.Sync()
	out := make([]float32, vocabSize)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

func argmaxF32(v []float32) int {
	bestIdx := 0
	bestVal := v[0]
	for i := 1; i < len(v); i++ {
		if v[i] > bestVal {
			bestVal = v[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func cosineSim(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestQwen35PrefillVsSequentialDecode(t *testing.T) {
	if _, err := os.Stat(qwen35ModelPath); os.IsNotExist(err) {
		t.Skipf("Qwen3.5 model not found at %s", qwen35ModelPath)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend unavailable: %v", err)
	}
	defer b.Close()

	gf, err := gguf.Open(qwen35ModelPath)
	if err != nil {
		t.Fatalf("open GGUF: %v", err)
	}
	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	tok, err := tokenizer.FromGGUF(gf)
	gf.Close()
	if err != nil {
		t.Fatalf("tokenizer FromGGUF: %v", err)
	}

	if cfg.EffectiveHeadDim() != 256 {
		t.Fatalf("EffectiveHeadDim = %d, want 256", cfg.EffectiveHeadDim())
	}
	if !cfg.RoPENeox || cfg.RoPEDim != 64 {
		t.Fatalf("RoPE config: RoPENeox=%v RoPEDim=%d, want true, 64", cfg.RoPENeox, cfg.RoPEDim)
	}
	if !cfg.HasLinearAttn() {
		t.Fatalf("expected HasLinearAttn() == true")
	}

	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.TotalArenaBytes(128)), b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := model.LoadWeights(qwen35ModelPath); err != nil {
		t.Fatalf("LoadWeights: %v", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		t.Fatalf("CopyWeightsToDevice: %v", err)
	}
	cache := model.CreateGPUKVCache(256)
	if err := b.InitScratch(int(cfg.ScratchBytes(1)) + 16*256); err != nil {
		t.Fatalf("InitScratch: %v", err)
	}

	prompt := "<|im_start|>user\nWhat is the capital of Japan? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
	promptTokens, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	// Ensure prompt length exercises M > 16 and non-multiple-of-8 M (boundary tiles in Q4_0 simdgroup GEMM)
	if len(promptTokens) < 20 {
		t.Fatalf("expected >=20 prompt tokens, got %d: %v", len(promptTokens), promptTokens)
	}
	t.Logf("Prompt (%d tokens): %v", len(promptTokens), promptTokens)

	// Pass 1: Batched prefill + 12 greedy decode steps
	logitsPrefillT, err := model.DecodeWithGPUKV(promptTokens, 0)
	if err != nil {
		t.Fatalf("Prefill DecodeWithGPUKV: %v", err)
	}
	logitsPrefill := readLogits(b, logitsPrefillT, cfg.VocabSize)

	const genSteps = 12
	prefillGen := make([]int, genSteps)
	prefillGen[0] = argmaxF32(logitsPrefill)
	for step := 1; step < genSteps; step++ {
		lt, err := model.DecodeWithGPUKV([]int{prefillGen[step-1]}, len(promptTokens)+step-1)
		if err != nil {
			t.Fatalf("Prefill decode step %d: %v", step, err)
		}
		prefillGen[step] = argmaxF32(readLogits(b, lt, cfg.VocabSize))
	}
	prefillText, _ := tok.Decode(prefillGen)
	t.Logf("Prefill continuation: %q (tokens=%v)", prefillText, prefillGen)
	if !strings.Contains(prefillText, "Tokyo") {
		t.Errorf("expected continuation to contain 'Tokyo', got %q", prefillText)
	}

	// Pass 2: Reset cache (KV + all 18 DeltaNet conv/ssm states) and run sequential token-by-token
	cache.Reset()
	var logitsSeqT tensor.Tensor
	for pos, tokID := range promptTokens {
		logitsSeqT, err = model.DecodeWithGPUKV([]int{tokID}, pos)
		if err != nil {
			t.Fatalf("Sequential pos %d: %v", pos, err)
		}
	}
	logitsSeq := readLogits(b, logitsSeqT, cfg.VocabSize)

	seqGen := make([]int, genSteps)
	seqGen[0] = argmaxF32(logitsSeq)
	for step := 1; step < genSteps; step++ {
		lt, err := model.DecodeWithGPUKV([]int{seqGen[step-1]}, len(promptTokens)+step-1)
		if err != nil {
			t.Fatalf("Sequential decode step %d: %v", step, err)
		}
		seqGen[step] = argmaxF32(readLogits(b, lt, cfg.VocabSize))
	}
	seqText, _ := tok.Decode(seqGen)
	t.Logf("Sequential continuation: %q (tokens=%v)", seqText, seqGen)

	cos := cosineSim(logitsPrefill, logitsSeq)
	var maxDiff float32
	for i := range logitsPrefill {
		d := float32(math.Abs(float64(logitsPrefill[i] - logitsSeq[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	t.Logf("Prefill vs Sequential logits: cosine=%.6f maxDiff=%.5f", cos, maxDiff)
	if cos < 0.9999 {
		t.Errorf("cosine similarity too low: %.6f (want >= 0.9999)", cos)
	}
	if maxDiff > 0.25 {
		t.Errorf("max logits diff too high: %.5f (want <= 0.25)", maxDiff)
	}
	for i := 0; i < genSteps; i++ {
		if prefillGen[i] != seqGen[i] {
			t.Errorf("token %d mismatch: prefill=%d sequential=%d", i, prefillGen[i], seqGen[i])
		}
	}
}

func TestQwen35CPUvsMetalParity(t *testing.T) {
	if _, err := os.Stat(qwen35ModelPath); os.IsNotExist(err) {
		t.Skipf("Qwen3.5 model not found at %s", qwen35ModelPath)
	}

	gpuB, err := metal.NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend unavailable: %v", err)
	}
	defer gpuB.Close()
	cpuB := cpu.NewCPUBackend()

	gf, err := gguf.Open(qwen35ModelPath)
	if err != nil {
		t.Fatalf("open GGUF: %v", err)
	}
	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	tok, err := tokenizer.FromGGUF(gf)
	gf.Close()
	if err != nil {
		t.Fatalf("tokenizer FromGGUF: %v", err)
	}

	promptTokens, err := tok.Encode("The capital of France is")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}

	// Metal quantized runtime
	gpuMem := memory.NewInferenceContext(tensor.Metal)
	gpuMem.AddArenaWithBackend(memory.Scratch, int(cfg.TotalArenaBytes(32)), gpuB.Alloc)
	gpuModel, err := runtime.NewModelRuntime(gpuB, gpuMem, nil, cfg)
	if err != nil {
		t.Fatalf("gpu NewModelRuntime: %v", err)
	}
	if err := gpuModel.LoadWeights(qwen35ModelPath); err != nil {
		t.Fatalf("gpu LoadWeights: %v", err)
	}
	if err := gpuModel.CopyWeightsToDevice(); err != nil {
		t.Fatalf("gpu CopyWeightsToDevice: %v", err)
	}
	gpuModel.CreateGPUKVCache(64)
	gpuLogitsT, err := gpuModel.DecodeWithGPUKV(promptTokens, 0)
	if err != nil {
		t.Fatalf("gpu DecodeWithGPUKV: %v", err)
	}
	gpuLogits := readLogits(gpuB, gpuLogitsT, cfg.VocabSize)

	// CPU F32 dequantized reference runtime
	cpuMem := memory.NewInferenceContext(tensor.CPU)
	cpuMem.AddArenaWithBackend(memory.Scratch, int(cfg.TotalArenaBytes(32)), cpuB.Alloc)
	cpuModel, err := runtime.NewModelRuntime(cpuB, cpuMem, nil, cfg)
	if err != nil {
		t.Fatalf("cpu NewModelRuntime: %v", err)
	}
	if err := cpuModel.LoadWeightsF32(qwen35ModelPath); err != nil {
		t.Fatalf("cpu LoadWeightsF32: %v", err)
	}
	cpuModel.CreateGPUKVCache(64)
	cpuLogitsT, err := cpuModel.DecodeWithGPUKV(promptTokens, 0)
	if err != nil {
		t.Fatalf("cpu DecodeWithGPUKV: %v", err)
	}
	cpuLogits := readLogits(cpuB, cpuLogitsT, cfg.VocabSize)

	cos := cosineSim(cpuLogits, gpuLogits)
	cpuTop := argmaxF32(cpuLogits)
	gpuTop := argmaxF32(gpuLogits)
	cpuTopStr, _ := tok.Decode([]int{cpuTop})
	gpuTopStr, _ := tok.Decode([]int{gpuTop})

	t.Logf("CPU top=%d (%q) vs Metal top=%d (%q), cosine=%.6f", cpuTop, cpuTopStr, gpuTop, gpuTopStr, cos)
	if cpuTop != gpuTop {
		t.Errorf("step 0 top-1 token mismatch: CPU=%d (%q) vs Metal=%d (%q)", cpuTop, cpuTopStr, gpuTop, gpuTopStr)
	}
	if !strings.Contains(gpuTopStr, "Paris") {
		t.Errorf("expected top-1 token to contain 'Paris', got %q", gpuTopStr)
	}
	if cos < 0.999 {
		t.Errorf("step 0 CPU vs Metal cosine similarity too low: %.6f (want >= 0.999)", cos)
	}

	// Verify multi-step autoregressive decode parity (exercises convState, ssmState, and FP16 KV cache updates)
	nextTok := gpuTop
	for step := 0; step < 5; step++ {
		pos := len(promptTokens) + step
		gT, err := gpuModel.DecodeWithGPUKV([]int{nextTok}, pos)
		if err != nil {
			t.Fatalf("gpu decode step %d: %v", step, err)
		}
		cT, err := cpuModel.DecodeWithGPUKV([]int{nextTok}, pos)
		if err != nil {
			t.Fatalf("cpu decode step %d: %v", step, err)
		}
		gL := readLogits(gpuB, gT, cfg.VocabSize)
		cL := readLogits(cpuB, cT, cfg.VocabSize)
		stepCos := cosineSim(cL, gL)
		gTok, cTok := argmaxF32(gL), argmaxF32(cL)
		gStr, _ := tok.Decode([]int{gTok})
		t.Logf("Decode step %d (pos=%d): CPU=%d Metal=%d (%q) cosine=%.6f", step+1, pos, cTok, gTok, gStr, stepCos)
		if stepCos < 0.999 {
			t.Errorf("decode step %d cosine similarity too low: %.6f", step+1, stepCos)
		}
		if gTok != cTok {
			t.Errorf("decode step %d top-1 mismatch: CPU=%d Metal=%d", step+1, cTok, gTok)
		}
		nextTok = gTok
	}
}

func TestQwen35SpeculativeVerifyRollbackParity(t *testing.T) {
	if _, err := os.Stat(qwen35ModelPath); os.IsNotExist(err) {
		t.Skipf("Qwen3.5 model not found at %s", qwen35ModelPath)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("NewBackend: %v", err)
	}
	defer b.Close()

	gf, err := gguf.Open(qwen35ModelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()
	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("FromGGUF: %v", err)
	}

	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.TotalArenaBytes(64)), b.Alloc)
	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := model.LoadWeightsFromGGUF(gf); err != nil {
		t.Fatalf("LoadWeightsFromGGUF: %v", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		t.Fatalf("CopyWeightsToDevice: %v", err)
	}
	cache := model.CreateGPUKVCache(256)
	if err := b.InitScratch(int(cfg.ScratchBytes(32)) + 32*256); err != nil {
		t.Fatalf("InitScratch: %v", err)
	}

	prompt := "How's it going?"
	promptToks, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}

	// Reference: prefill + 10 standard M=1 greedy tokens
	firstTok, err := model.DecodeWithGPUKVGreedy(promptToks, 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	ref := make([]int, 10)
	ref[0] = firstTok
	for i := 1; i < len(ref); i++ {
		ref[i], err = model.DecodeWithGPUKVGreedy([]int{ref[i-1]}, len(promptToks)+i-1)
		if err != nil {
			t.Fatalf("ref decode %d: %v", i, err)
		}
	}

	// Speculative path with deliberate partial acceptance (2 right, 2 wrong drafts) -> rollback -> continue!
	cache.Reset()
	firstTok2, err := model.DecodeWithGPUKVGreedy(promptToks, 0)
	if err != nil {
		t.Fatalf("prefill 2: %v", err)
	}
	if firstTok2 != ref[0] {
		t.Fatalf("prefill token mismatch: got %d want %d", firstTok2, ref[0])
	}

	// Propose [ref[1], ref[2], 99999 (wrong), 88888 (wrong)] starting from ref[0] at pos=len(promptToks)
	verifyInput := []int{ref[0], ref[1], ref[2], 99999, 88888}
	gotTargets, err := model.VerifySpeculativeGreedy(verifyInput, len(promptToks))
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy: %v", err)
	}
	// Expect first 2 drafts accepted, 3rd rejected with target == ref[3]
	if gotTargets[0] != ref[1] || gotTargets[1] != ref[2] || gotTargets[2] != ref[3] {
		t.Fatalf("VerifySpeculativeGreedy targets=%v, want prefix [%d %d %d]", gotTargets, ref[1], ref[2], ref[3])
	}
	// Roll back DeltaNet + KV cache to acceptedIdx=2 (kept ref[0], ref[1], ref[2]; next input is ref[3])
	model.CommitSpeculative(2, len(verifyInput), len(promptToks)+3)

	// Continue 6 more M=1 tokens after rollback and verify exact parity with reference!
	cur := ref[3]
	for i := 4; i < len(ref); i++ {
		next, err := model.DecodeWithGPUKVGreedy([]int{cur}, len(promptToks)+i-1)
		if err != nil {
			t.Fatalf("post-rollback decode %d: %v", i, err)
		}
		if next != ref[i] {
			t.Fatalf("post-rollback token %d mismatch: got %d want %d", i, next, ref[i])
		}
		cur = next
	}
	t.Logf("Verified exact DeltaNet+KV speculative rollback parity across all %d tokens (Metal4=%v)", len(ref), b.IsMetal4())
}
