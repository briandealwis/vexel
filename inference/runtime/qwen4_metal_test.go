//go:build metal && darwin && cgo

package runtime_test

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
	"time"

	"vexel/inference/backend/metal"
	"vexel/inference/memory"
	"vexel/inference/pkg/gguf"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
	"vexel/inference/tensor"
)

const qwen4ModelPath = "../../models/Qwen4-35B-GGUF/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"

func TestQwen4LoadMetalMmap(t *testing.T) {
	if _, err := os.Stat(qwen4ModelPath); err != nil {
		t.Skipf("Qwen 4 model not found at %s", qwen4ModelPath)
	}

	t0 := time.Now()
	gf, err := gguf.Open(qwen4ModelPath)
	if err != nil {
		t.Fatalf("gguf.Open failed: %v", err)
	}
	defer gf.Close()
	tOpen := time.Since(t0)

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF failed: %v", err)
	}
	ids, err := tok.Encode("How's it going?")
	if err != nil || len(ids) == 0 {
		t.Fatalf("Encode failed: ids=%v err=%v", ids, err)
	}
	decoded, _ := tok.Decode(ids)
	t.Logf("Tokenizer: %q -> %v -> %q", "How's it going?", ids, decoded)

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend failed: %v", err)
	}
	defer b.Close()

	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	model, err := runtime.NewModelRuntime(b, nil, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime failed: %v", err)
	}

	tLoad0 := time.Now()
	if err := model.LoadWeightsFromGGUF(gf); err != nil {
		t.Fatalf("LoadWeightsFromGGUF failed: %v", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		t.Fatalf("CopyWeightsToDevice failed: %v", err)
	}
	tLoad := time.Since(tLoad0)
	t.Logf("Qwen4-35B-A3B opened in %v, zero-copy mmap loaded in %v", tOpen, tLoad)

	checkMetal := func(name string, ts tensor.Tensor) {
		t.Helper()
		if ts.DevicePtr().IsNil() {
			t.Errorf("%s is nil", name)
			return
		}
		if ts.DevicePtr().Location() != tensor.Metal {
			t.Errorf("%s location=%v, want Metal", name, ts.DevicePtr().Location())
		}
	}

	checkMetal("Embedding", model.Embedding)
	checkMetal("OutputHead", model.OutputHead)
	checkMetal("OutputHCNorm", model.OutputHCNorm)
	checkMetal("OutputHCDown", model.OutputHCDown)
	checkMetal("OutputHCUp", model.OutputHCUp)

	// Layer 0: DeltaNet + MoE + HC
	l0 := model.Layer(0)
	if !l0.IsLinearAttn {
		t.Errorf("layer 0 IsLinearAttn=false, want true")
	}
	checkMetal("l0.HCAttnNorm", l0.HCAttnNorm)
	checkMetal("l0.HCAttnDownInject", l0.HCAttnDownInject)
	checkMetal("l0.HCAttnUp", l0.HCAttnUp)
	checkMetal("l0.WqkvGate", l0.WqkvGate)
	checkMetal("l0.SSMBetaAlpha", l0.SSMBetaAlpha)
	checkMetal("l0.SSMConv1d", l0.SSMConv1d)
	checkMetal("l0.SSMA", l0.SSMA)
	checkMetal("l0.SSMDtBias", l0.SSMDtBias)
	checkMetal("l0.SSMNorm", l0.SSMNorm)
	checkMetal("l0.Wo", l0.Wo)
	checkMetal("l0.HCFFNNorm", l0.HCFFNNorm)
	checkMetal("l0.HCFFNDownInject", l0.HCFFNDownInject)
	checkMetal("l0.HCFFNUp", l0.HCFFNUp)
	checkMetal("l0.FFNGateInp", l0.FFNGateInp)
	checkMetal("l0.FFNGateExps", l0.FFNGateExps)
	checkMetal("l0.FFNUpExps", l0.FFNUpExps)
	checkMetal("l0.FFNDownExps", l0.FFNDownExps)
	checkMetal("l0.FFNGateInpShexp", l0.FFNGateInpShexp)
	checkMetal("l0.FFNGateShexp", l0.FFNGateShexp)
	checkMetal("l0.FFNUpShexp", l0.FFNUpShexp)
	checkMetal("l0.FFNDownShexp", l0.FFNDownShexp)

	// Layer 1: PLE + DeltaNet
	l1 := model.Layer(1)
	if !l1.IsPLE {
		t.Errorf("layer 1 IsPLE=false, want true")
	}
	checkMetal("l1.PLEKey", l1.PLEKey)
	checkMetal("l1.PLEValue", l1.PLEValue)
	checkMetal("l1.PLENormKey", l1.PLENormKey)
	checkMetal("l1.PLENormQuery", l1.PLENormQuery)
	checkMetal("l1.PLENormConv", l1.PLENormConv)
	checkMetal("l1.PLEConv1d", l1.PLEConv1d)

	// Layer 3: Full Attention + QSA Indexer
	l3 := model.Layer(3)
	if l3.IsLinearAttn {
		t.Errorf("layer 3 IsLinearAttn=true, want false")
	}
	checkMetal("l3.Wq", l3.Wq)
	checkMetal("l3.Wk", l3.Wk)
	checkMetal("l3.Wv", l3.Wv)
	checkMetal("l3.Wo", l3.Wo)
	checkMetal("l3.QNorm", l3.QNorm)
	checkMetal("l3.KNorm", l3.KNorm)
	checkMetal("l3.IndexerQProj", l3.IndexerQProj)
	checkMetal("l3.IndexerKProj", l3.IndexerKProj)
	checkMetal("l3.IndexerQNorm", l3.IndexerQNorm)
	checkMetal("l3.IndexerKNorm", l3.IndexerKNorm)
}

func TestQwen4PrefillVsSequentialAndGenerate(t *testing.T) {
	if _, err := os.Stat(qwen4ModelPath); err != nil {
		t.Skipf("Qwen 4 model not found at %s", qwen4ModelPath)
	}

	gf, err := gguf.Open(qwen4ModelPath)
	if err != nil {
		t.Fatalf("gguf.Open failed: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF failed: %v", err)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend failed: %v", err)
	}
	defer b.Close()

	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	memCtx := memory.NewInferenceContext(tensor.Metal)
	// Arena only holds token IDs + [1, vocabSize] logits for Qwen 4 (~4 MB)
	memCtx.AddArenaWithBackend(memory.Scratch, cfg.VocabSize*4*2, b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime failed: %v", err)
	}
	if err := model.LoadWeightsFromGGUF(gf); err != nil {
		t.Fatalf("LoadWeightsFromGGUF failed: %v", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		t.Fatalf("CopyWeightsToDevice failed: %v", err)
	}
	cache := model.CreateGPUKVCache(512)
	defer cache.Free()

	prompt := "How's it going?"
	promptTokens, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	t.Logf("Prompt %q -> %v", prompt, promptTokens)

	readLogits := func(lt tensor.Tensor) []float32 {
		raw := make([]byte, cfg.VocabSize*4)
		b.Sync()
		b.ToHost(raw, lt.DevicePtr())
		out := make([]float32, cfg.VocabSize)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out
	}

	// 1. Single-shot prefill
	tPrefill0 := time.Now()
	prefillTensor, err := model.DecodeWithGPUKV(promptTokens, 0)
	if err != nil {
		t.Fatalf("Prefill failed: %v", err)
	}
	tPrefill := time.Since(tPrefill0)
	prefillLogits := readLogits(prefillTensor)

	// Check for NaN / Inf
	for i, v := range prefillLogits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("Prefill logit[%d] is non-finite: %v", i, v)
		}
	}

	// Generate 24 greedy tokens right after prefill to verify coherent English!
	genTokens := make([]int, 0, 24)
	nextTok := argmax(prefillLogits)
	genTokens = append(genTokens, nextTok)
	pos := len(promptTokens)
	tDec0 := time.Now()
	for step := 1; step < 24; step++ {
		nt, err := model.DecodeWithGPUKVGreedy([]int{nextTok}, pos)
		if err != nil {
			t.Fatalf("Decode step %d failed: %v", step, err)
		}
		genTokens = append(genTokens, nt)
		nextTok = nt
		pos++
	}
	tDec := time.Since(tDec0)
	genText, _ := tok.Decode(genTokens)
	t.Logf("Prefill (%d tok): %v (%.1f tok/s)", len(promptTokens), tPrefill, float64(len(promptTokens))/tPrefill.Seconds())
	t.Logf("Decode (23 tok):  %v (%.1f tok/s)", tDec, 23.0/tDec.Seconds())
	t.Logf("Generated tokens: %v", genTokens)
	t.Logf("Generated text:   %q", genText)

	// 2. Reset and run sequential 1-by-1 decode over the exact same promptTokens
	cache.Reset()
	var seqTensor tensor.Tensor
	for i, tid := range promptTokens {
		seqTensor, err = model.DecodeWithGPUKV([]int{tid}, i)
		if err != nil {
			t.Fatalf("Sequential step %d failed: %v", i, err)
		}
	}
	seqLogits := readLogits(seqTensor)

	// Compare prefillLogits vs seqLogits (cosine similarity & top-1 token match!)
	var dot, nA, nB float64
	for i := range prefillLogits {
		a, c := float64(prefillLogits[i]), float64(seqLogits[i])
		dot += a * c
		nA += a * a
		nB += c * c
	}
	cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
	prefillTop1 := argmax(prefillLogits)
	seqTop1 := argmax(seqLogits)
	t.Logf("Prefill vs Sequential: cosine=%.6f, prefillTop1=%d, seqTop1=%d", cos, prefillTop1, seqTop1)
	if cos < 0.999 {
		t.Errorf("Prefill vs Sequential cosine=%.6f < 0.999", cos)
	}
	if prefillTop1 != seqTop1 {
		t.Errorf("Prefill vs Sequential top-1 mismatch: %d vs %d", prefillTop1, seqTop1)
	}
}

func TestQwen4SpeculativeVerifyRollbackParity(t *testing.T) {
	if _, err := os.Stat(qwen4ModelPath); err != nil {
		t.Skipf("Qwen 4 model not found at %s", qwen4ModelPath)
	}

	gf, err := gguf.Open(qwen4ModelPath)
	if err != nil {
		t.Fatalf("gguf.Open failed: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF failed: %v", err)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend failed: %v", err)
	}
	defer b.Close()

	cfg := runtime.ModelConfigFromGGUF(gf.GetModelConfig())
	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, cfg.VocabSize*4*2, b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime failed: %v", err)
	}
	if err := model.LoadWeightsFromGGUF(gf); err != nil {
		t.Fatalf("LoadWeightsFromGGUF failed: %v", err)
	}
	if err := model.CopyWeightsToDevice(); err != nil {
		t.Fatalf("CopyWeightsToDevice failed: %v", err)
	}
	cache := model.CreateGPUKVCache(512)
	defer cache.Free()
	b.PrewarmHyperConnMoEPipelines()

	promptTokens, err := tok.Encode("How's it going?")
	if err != nil {
		t.Fatalf("Encode failed: %v", err)
	}
	pLen := len(promptTokens)

	// 1. Reference single-token greedy decode for 12 tokens after prefill.
	ref := make([]int, 12)
	ref[0], err = model.DecodeWithGPUKVGreedy(promptTokens, 0)
	if err != nil {
		t.Fatalf("ref prefill failed: %v", err)
	}
	for i := 1; i < len(ref); i++ {
		ref[i], err = model.DecodeWithGPUKVGreedy([]int{ref[i-1]}, pLen+i-1)
		if err != nil {
			t.Fatalf("ref step %d failed: %v", i, err)
		}
	}
	t.Logf("Reference greedy tokens: %v", ref)

	// 2. Reset and verify partial rejection + zero accept + full accept + post-rollback decode.
	cache.Reset()
	first, err := model.DecodeWithGPUKVGreedy(promptTokens, 0)
	if err != nil {
		t.Fatalf("spec prefill failed: %v", err)
	}
	if first != ref[0] {
		t.Fatalf("prefill token mismatch: got %d, want %d", first, ref[0])
	}

	// Step A: Partial rejection (2 valid drafts + 2 bogus drafts) -> rollback PLE + 30 DeltaNet + 10 KV
	verifyA := []int{ref[0], ref[1], ref[2], 12345, 54321}
	gotA, err := model.VerifySpeculativeGreedy(verifyA, pLen)
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy A failed: %v", err)
	}
	if len(gotA) != len(verifyA) {
		t.Fatalf("VerifySpeculativeGreedy A len=%d, want %d", len(gotA), len(verifyA))
	}
	if gotA[0] != ref[1] || gotA[1] != ref[2] || gotA[2] != ref[3] {
		t.Fatalf("Step A mismatch: got[:3]=%v, want %v", gotA[:3], ref[1:4])
	}
	model.CommitSpeculative(2, len(verifyA), pLen+3)

	// Step B: Immediate rejection (0 accepted of 3 bogus drafts) -> rollback to slot 0
	verifyB := []int{ref[3], 22222, 33333, 44444}
	gotB, err := model.VerifySpeculativeGreedy(verifyB, pLen+3)
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy B failed: %v", err)
	}
	if gotB[0] != ref[4] {
		t.Fatalf("Step B mismatch after Step A rollback: got[0]=%d, want %d", gotB[0], ref[4])
	}
	model.CommitSpeculative(0, len(verifyB), pLen+4)

	// Step C: Full acceptance (all 3 drafts valid + bonus token, zero rollback copy)
	verifyC := []int{ref[4], ref[5], ref[6], ref[7]}
	gotC, err := model.VerifySpeculativeGreedy(verifyC, pLen+4)
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy C failed: %v", err)
	}
	for j := 0; j < 4; j++ {
		if gotC[j] != ref[5+j] {
			t.Fatalf("Step C[%d] mismatch after Step B rollback: got=%v, want=%v", j, gotC, ref[5:9])
		}
	}
	model.CommitSpeculative(3, len(verifyC), pLen+8)

	// Step D: Post-rollback single-token decode must stay 100% identical to reference
	cur := ref[8]
	for i := 9; i < len(ref); i++ {
		nt, err := model.DecodeWithGPUKVGreedy([]int{cur}, pLen+i-1)
		if err != nil {
			t.Fatalf("Step D decode %d failed: %v", i, err)
		}
		if nt != ref[i] {
			t.Fatalf("Step D token %d mismatch: got %d, want %d", i, nt, ref[i])
		}
		cur = nt
	}
	t.Logf("PASS: Qwen 4 speculative verify + PLE/DeltaNet/KV rollback matched 12/12 tokens identically!")
}
