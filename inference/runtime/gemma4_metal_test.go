//go:build metal && darwin && cgo

package runtime

import (
	"math"
	"os"
	"testing"

	"vexel/inference/backend/metal"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/tensor"
)

func loadGemmaTestModel(t *testing.T, modelPath string, maxSeqLen int) (*ModelRuntime, *tokenizer.Tokenizer, *metal.Backend) {
	t.Helper()
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		t.Skipf("model not found: %s", modelPath)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open(%s): %v", modelPath, err)
	}
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		gf.Close()
		t.Fatalf("tokenizer.FromGGUF: %v", err)
	}
	cfg := ModelConfigFromGGUF(gf.GetModelConfig())

	be, err := metal.NewBackend(0)
	if err != nil {
		gf.Close()
		t.Fatalf("metal.NewBackend: %v", err)
	}
	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytes(maxSeqLen)), be.Alloc)

	rt, err := NewModelRuntime(be, memCtx, nil, cfg)
	if err != nil {
		gf.Close()
		be.Close()
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := rt.LoadWeightsFromGGUF(gf); err != nil {
		gf.Close()
		rt.Close()
		be.Close()
		t.Fatalf("LoadWeightsFromGGUF: %v", err)
	}
	if err := rt.CopyWeightsToDevice(); err != nil {
		rt.Close()
		be.Close()
		t.Fatalf("CopyWeightsToDevice: %v", err)
	}
	rt.CreateGPUKVCache(maxSeqLen)
	rt.PrewarmBackend()
	return rt, tok, be
}

func cosineSimF32(a, b []float32) (cos float64, maxDiff float32) {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if na == 0 || nb == 0 {
		return 0, maxDiff
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb)), maxDiff
}

func readLogitsRow(be *metal.Backend, logits tensor.Tensor, vocabSize int) []float32 {
	raw := make([]byte, vocabSize*4)
	be.ToHost(raw, logits.DevicePtr())
	return bytesToFloat32(raw)
}

func argmaxF32(vals []float32) int {
	best := 0
	bestV := float32(-math.MaxFloat32)
	for i, v := range vals {
		if v > bestV {
			bestV = v
			best = i
		}
	}
	return best
}

func TestGemma3FunctionGemmaPrefillVsSequential(t *testing.T) {
	rt, tok, be := loadGemmaTestModel(t, "../../models/gemma-4/functiongemma-270m-it-Q8_0.gguf", 128)
	defer be.Close()
	defer rt.Close()

	prompt := "<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n"
	toks, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	vocab := rt.Config().VocabSize

	// Prefill
	rt.GPUKVCache().Reset()
	lPreT, err := rt.DecodeWithGPUKV(toks, 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	lPre := readLogitsRow(be, lPreT, vocab)
	topPre := argmaxF32(lPre)

	// Token-by-token sequential
	rt.GPUKVCache().Reset()
	var lSeqT tensor.Tensor
	for i, id := range toks {
		lSeqT, err = rt.DecodeWithGPUKV([]int{id}, i)
		if err != nil {
			t.Fatalf("seq step %d: %v", i, err)
		}
	}
	lSeq := readLogitsRow(be, lSeqT, vocab)
	topSeq := argmaxF32(lSeq)

	cos, md := cosineSimF32(lPre, lSeq)
	t.Logf("FunctionGemma 270M prefill vs seq: cosine=%.6f maxDiff=%.4f topPre=%d topSeq=%d", cos, md, topPre, topSeq)
	if cos < 0.9999 {
		t.Fatalf("cosine=%.6f < 0.9999", cos)
	}
	if topPre != topSeq {
		t.Fatalf("top-1 mismatch: prefill=%d sequential=%d", topPre, topSeq)
	}
}

func TestGemma4E2BPrefillVsSequentialAndSpecRollback(t *testing.T) {
	rt, tok, be := loadGemmaTestModel(t, "../../models/gemma-4/gemma-4-E2B_q4_0-it.gguf", 128)
	defer be.Close()
	defer rt.Close()

	prompt := "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n"
	toks, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	vocab := rt.Config().VocabSize

	// 1. Prefill vs sequential logits parity
	rt.GPUKVCache().Reset()
	lPreT, err := rt.DecodeWithGPUKV(toks, 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	lPre := readLogitsRow(be, lPreT, vocab)
	topPre := argmaxF32(lPre)

	rt.GPUKVCache().Reset()
	var lSeqT tensor.Tensor
	for i, id := range toks {
		lSeqT, err = rt.DecodeWithGPUKV([]int{id}, i)
		if err != nil {
			t.Fatalf("seq step %d: %v", i, err)
		}
	}
	lSeq := readLogitsRow(be, lSeqT, vocab)
	topSeq := argmaxF32(lSeq)

	cos, md := cosineSimF32(lPre, lSeq)
	t.Logf("Gemma 4 E2B prefill vs seq: cosine=%.6f maxDiff=%.4f topPre=%d topSeq=%d", cos, md, topPre, topSeq)
	if cos < 0.9999 {
		t.Fatalf("cosine=%.6f < 0.9999", cos)
	}
	if topPre != topSeq {
		t.Fatalf("top-1 mismatch: prefill=%d sequential=%d", topPre, topSeq)
	}

	// 2. Speculative verify + rollback parity against pure greedy decode (8 tokens)
	rt.GPUKVCache().Reset()
	ref := make([]int, 8)
	ref[0], err = rt.DecodeWithGPUKVGreedy(toks, 0)
	if err != nil {
		t.Fatalf("ref prefill: %v", err)
	}
	for i := 1; i < len(ref); i++ {
		ref[i], err = rt.DecodeWithGPUKVGreedy([]int{ref[i-1]}, len(toks)+i-1)
		if err != nil {
			t.Fatalf("ref step %d: %v", i, err)
		}
	}

	// Verify with 2 matching + 2 bogus drafts, commit at idx=2, then continue greedily
	rt.GPUKVCache().Reset()
	ft, err := rt.DecodeWithGPUKVGreedy(toks, 0)
	if err != nil || ft != ref[0] {
		t.Fatalf("spec prefill got=%d want=%d err=%v", ft, ref[0], err)
	}
	verifyIn := []int{ref[0], ref[1], ref[2], 99999, 88888}
	gotTargets, err := rt.VerifySpeculativeGreedy(verifyIn, len(toks))
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy: %v", err)
	}
	if gotTargets[0] != ref[1] || gotTargets[1] != ref[2] || gotTargets[2] != ref[3] {
		t.Fatalf("verify prefix mismatch: got %v want [%d %d %d ...]", gotTargets, ref[1], ref[2], ref[3])
	}
	rt.CommitSpeculative(2, len(verifyIn), len(toks)+3)

	cur := ref[3]
	for i := 4; i < len(ref); i++ {
		nt, err := rt.DecodeWithGPUKVGreedy([]int{cur}, len(toks)+i-1)
		if err != nil {
			t.Fatalf("post-rollback step %d: %v", i, err)
		}
		if nt != ref[i] {
			t.Fatalf("post-rollback token[%d] got=%d want=%d", i, nt, ref[i])
		}
		cur = nt
	}
	t.Logf("Gemma 4 E2B speculative verify + rollback: 8/8 BIT-EXACT MATCH %v", ref)
}

func TestGemma4_26BPrefillVsSequential(t *testing.T) {
	rt, tok, be := loadGemmaTestModel(t, "../../models/gemma-4/gemma-4-26B_q4_0-it.gguf", 64)
	defer be.Close()
	defer rt.Close()

	toks, err := tok.Encode("The capital of France is")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	vocab := rt.Config().VocabSize

	rt.GPUKVCache().Reset()
	lPreT, err := rt.DecodeWithGPUKV(toks, 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	lPre := readLogitsRow(be, lPreT, vocab)
	topPre := argmaxF32(lPre)

	rt.GPUKVCache().Reset()
	var lSeqT tensor.Tensor
	for i, id := range toks {
		lSeqT, err = rt.DecodeWithGPUKV([]int{id}, i)
		if err != nil {
			t.Fatalf("seq step %d: %v", i, err)
		}
	}
	lSeq := readLogitsRow(be, lSeqT, vocab)
	topSeq := argmaxF32(lSeq)

	cos, md := cosineSimF32(lPre, lSeq)
	t.Logf("Gemma 4 26B-A4B prefill vs seq: cosine=%.6f maxDiff=%.4f topPre=%d topSeq=%d", cos, md, topPre, topSeq)
	if cos < 0.9999 {
		t.Fatalf("cosine=%.6f < 0.9999", cos)
	}
	if topPre != topSeq {
		t.Fatalf("top-1 mismatch: prefill=%d sequential=%d", topPre, topSeq)
	}
}

func TestGemma4_31BPrefillVsSequential(t *testing.T) {
	rt, tok, be := loadGemmaTestModel(t, "../../models/gemma-4/gemma-4-31B_q4_0-it.gguf", 64)
	defer be.Close()
	defer rt.Close()

	toks, err := tok.Encode("The capital of France is")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	vocab := rt.Config().VocabSize

	rt.GPUKVCache().Reset()
	lPreT, err := rt.DecodeWithGPUKV(toks, 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	lPre := readLogitsRow(be, lPreT, vocab)
	topPre := argmaxF32(lPre)

	rt.GPUKVCache().Reset()
	var lSeqT tensor.Tensor
	for i, id := range toks {
		lSeqT, err = rt.DecodeWithGPUKV([]int{id}, i)
		if err != nil {
			t.Fatalf("seq step %d: %v", i, err)
		}
	}
	lSeq := readLogitsRow(be, lSeqT, vocab)
	topSeq := argmaxF32(lSeq)

	cos, md := cosineSimF32(lPre, lSeq)
	t.Logf("Gemma 4 31B Dense prefill vs seq: cosine=%.6f maxDiff=%.4f topPre=%d topSeq=%d", cos, md, topPre, topSeq)
	if cos < 0.9999 {
		t.Fatalf("cosine=%.6f < 0.9999", cos)
	}
	if topPre != topSeq {
		t.Fatalf("top-1 mismatch: prefill=%d sequential=%d", topPre, topSeq)
	}
}
