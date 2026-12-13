//go:build metal && darwin && cgo

package runtime_test

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"vexel/inference/backend/metal"
	"vexel/inference/memory"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
	"vexel/inference/tensor"
)

func TestInkling2PrefillVsSequentialAndGenerate(t *testing.T) {
	modelDir := "../../models/Inkling-2-Mini"
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skipf("Inkling-2-Mini model not found at %s: %v", modelDir, err)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer b.Close()

	cfg, err := runtime.LoadLoopAttnResConfig(modelDir)
	if err != nil {
		t.Fatalf("LoadLoopAttnResConfig: %v", err)
	}

	tok, err := tokenizer.Load(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	tok.SetEOS(cfg.LoopAttnRes.EOSTokenID)
	tok.SetAddBOS(false)

	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytes(512)), b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	tLoad := time.Now()
	if err := model.LoadLoopAttnResSafetensors(modelDir); err != nil {
		t.Fatalf("LoadLoopAttnResSafetensors: %v", err)
	}
	t.Logf("Loaded Inkling-2-Mini safetensors zero-copy in %v", time.Since(tLoad))

	cache := model.CreateGPUKVCache(512)
	b.PrewarmAttnResPipelines()

	prompt := "How's it going?"
	promptTokens, err := tok.Encode(prompt)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	t.Logf("Prompt %q -> %v", prompt, promptTokens)

	// 1. Batched prefill
	tPrefill := time.Now()
	prefillLogitsT, err := model.DecodeWithGPUKV(promptTokens, 0)
	if err != nil {
		t.Fatalf("Prefill failed: %v", err)
	}
	prefillDur := time.Since(tPrefill)

	vocab := cfg.VocabSize
	prefillLogits := make([]float32, vocab)
	b.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&prefillLogits[0])), vocab*4), prefillLogitsT.DevicePtr())

	prefillTop1 := 0
	for i, v := range prefillLogits {
		if v > prefillLogits[prefillTop1] {
			prefillTop1 = i
		}
	}

	// Generate 24 tokens greedily after prefill
	genTokens := []int{prefillTop1}
	nextTok := prefillTop1
	pos := len(promptTokens)
	tDec := time.Now()
	for i := 0; i < 23; i++ {
		nextTok, err = model.DecodeWithGPUKVGreedy([]int{nextTok}, pos)
		if err != nil {
			t.Fatalf("Decode step %d failed: %v", i, err)
		}
		genTokens = append(genTokens, nextTok)
		pos++
	}
	decDur := time.Since(tDec)
	genText, _ := tok.Decode(genTokens)
	t.Logf("Prefill (%d tok): %v (%.1f tok/s)", len(promptTokens), prefillDur, float64(len(promptTokens))/prefillDur.Seconds())
	t.Logf("Decode (23 tok):  %v (%.1f tok/s)", decDur, 23.0/decDur.Seconds())
	t.Logf("Generated tokens: %v", genTokens)
	t.Logf("Generated text:   %q", genText)

	// 2. Reset and run token-by-token sequential decode of the exact same prompt
	cache.Reset()
	var seqLogitsT tensor.Tensor
	for i, tid := range promptTokens {
		seqLogitsT, err = model.DecodeWithGPUKV([]int{tid}, i)
		if err != nil {
			t.Fatalf("Sequential step %d failed: %v", i, err)
		}
	}
	seqLogits := make([]float32, vocab)
	b.ToHost(unsafe.Slice((*byte)(unsafe.Pointer(&seqLogits[0])), vocab*4), seqLogitsT.DevicePtr())

	seqTop1 := 0
	var dot, nA, nB float64
	for i := 0; i < vocab; i++ {
		if seqLogits[i] > seqLogits[seqTop1] {
			seqTop1 = i
		}
		dot += float64(prefillLogits[i]) * float64(seqLogits[i])
		nA += float64(prefillLogits[i]) * float64(prefillLogits[i])
		nB += float64(seqLogits[i]) * float64(seqLogits[i])
	}
	cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
	t.Logf("Prefill vs Sequential: cosine=%.6f, prefillTop1=%d, seqTop1=%d", cos, prefillTop1, seqTop1)
	if cos < 0.9999 {
		t.Fatalf("Prefill vs Sequential cosine too low: %.6f", cos)
	}
	if prefillTop1 != seqTop1 {
		t.Fatalf("Prefill top1 (%d) != Sequential top1 (%d)", prefillTop1, seqTop1)
	}
}

func TestInkling2WarmTiming(t *testing.T) {
	modelDir := "../../models/Inkling-2-Mini"
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skipf("Inkling-2-Mini model not found at %s: %v", modelDir, err)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer b.Close()

	cfg, err := runtime.LoadLoopAttnResConfig(modelDir)
	if err != nil {
		t.Fatalf("LoadLoopAttnResConfig: %v", err)
	}
	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytes(512)), b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := model.LoadLoopAttnResSafetensors(modelDir); err != nil {
		t.Fatalf("LoadLoopAttnResSafetensors: %v", err)
	}
	cache := model.CreateGPUKVCache(512)
	b.PrewarmAttnResPipelines()

	// Warmup (wires residency set and ramps GPU clocks)
	prompt := []int{1592, 6, 82, 149921, 151228, 30, 68014, 371}
	for w := 0; w < 2; w++ {
		cache.Reset()
		if _, err := model.DecodeWithGPUKVGreedy(prompt, 0); err != nil {
			t.Fatalf("warmup M=8: %v", err)
		}
		for i := 0; i < 4; i++ {
			if _, err := model.DecodeWithGPUKVGreedy([]int{68014}, 8+i); err != nil {
				t.Fatalf("warmup M=1: %v", err)
			}
		}
	}

	// Measure warm M=1 decode (20 tokens)
	cache.Reset()
	nextTok, _ := model.DecodeWithGPUKVGreedy(prompt, 0)
	t0 := time.Now()
	for i := 0; i < 20; i++ {
		nextTok, err = model.DecodeWithGPUKVGreedy([]int{nextTok}, 8+i)
		if err != nil {
			t.Fatalf("M=1 step %d: %v", i, err)
		}
	}
	d1 := time.Since(t0)
	t.Logf("WARM M=1 decode (20 tok):  %.2f ms/tok (%.1f tok/s)", float64(d1.Microseconds())/20000.0, 20.0/d1.Seconds())

	// Measure warm M=8 verify (4 calls of 8 tokens at pos=8..32)
	block := []int{68014, 371, 220, 42980, 155634, 149882, 220, 33546}
	t0 = time.Now()
	for i := 0; i < 4; i++ {
		if _, err := model.DecodeWithGPUKVGreedy(block, 28+i*8); err != nil {
			t.Fatalf("M=8 step %d: %v", i, err)
		}
	}
	d8 := time.Since(t0)
	t.Logf("WARM M=8 verify (4x8 tok): %.2f ms/block (%.1f raw tok/s; @5 acc=28.3 -> %.1f tok/s)",
		float64(d8.Microseconds())/4000.0, 32.0/d8.Seconds(), 5.0/(d8.Seconds()/4.0))
}

func TestInkling2SpeculativeVerifyRollbackParity(t *testing.T) {
	modelDir := "../../models/Inkling-2-Mini"
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skipf("Inkling-2-Mini model not found at %s: %v", modelDir, err)
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer b.Close()

	cfg, err := runtime.LoadLoopAttnResConfig(modelDir)
	if err != nil {
		t.Fatalf("LoadLoopAttnResConfig: %v", err)
	}
	memCtx := memory.NewInferenceContext(tensor.Metal)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytes(512)), b.Alloc)

	model, err := runtime.NewModelRuntime(b, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := model.LoadLoopAttnResSafetensors(modelDir); err != nil {
		t.Fatalf("LoadLoopAttnResSafetensors: %v", err)
	}
	cache := model.CreateGPUKVCache(512)
	b.PrewarmAttnResPipelines()

	prompt := []int{1592, 6, 82, 149921, 151228, 30}

	// 1. Reference: pure greedy decode of 12 tokens
	firstTok, err := model.DecodeWithGPUKVGreedy(prompt, 0)
	if err != nil {
		t.Fatalf("ref prefill: %v", err)
	}
	ref := []int{firstTok}
	for i := 0; i < 11; i++ {
		nt, err := model.DecodeWithGPUKVGreedy([]int{ref[len(ref)-1]}, len(prompt)+i)
		if err != nil {
			t.Fatalf("ref step %d: %v", i, err)
		}
		ref = append(ref, nt)
	}
	t.Logf("Reference 12 tokens: %v", ref)

	// 2. Speculative verify with deliberate partial acceptance:
	//    verify [ref[0], ref[1], ref[2], WRONG1, WRONG2, WRONG3, WRONG4, WRONG5] -> accept 2 (emit ref[1], ref[2], bonus=ref[3]),
	//    rollback conv states + KV cache to pos = len(prompt) + 3, then continue generating ref[4..11]!
	cache.Reset()
	ft2, err := model.DecodeWithGPUKVGreedy(prompt, 0)
	if err != nil || ft2 != ref[0] {
		t.Fatalf("spec prefill: got %d (err=%v), want %d", ft2, err, ref[0])
	}
	verifyIn := []int{ref[0], ref[1], ref[2], 999, 1000, 1001, 1002, 1003}
	gotTargets, err := model.VerifySpeculativeGreedy(verifyIn, len(prompt))
	if err != nil {
		t.Fatalf("VerifySpeculativeGreedy: %v", err)
	}
	if len(gotTargets) != 8 || gotTargets[0] != ref[1] || gotTargets[1] != ref[2] || gotTargets[2] != ref[3] {
		t.Fatalf("VerifySpeculativeGreedy prefix mismatch: got %v, want [%d %d %d ...]", gotTargets, ref[1], ref[2], ref[3])
	}
	// Commit acceptedIdx=2 (anchor + 2 drafts -> 3 tokens at len(prompt)..len(prompt)+2)
	model.CommitSpeculative(2, len(verifyIn), len(prompt)+3)

	// Continue decoding from bonus token ref[3] at pos = len(prompt)+3
	specOut := []int{ref[0], ref[1], ref[2], gotTargets[2]}
	for len(specOut) < len(ref) {
		nt, err := model.DecodeWithGPUKVGreedy([]int{specOut[len(specOut)-1]}, len(prompt)+len(specOut)-1)
		if err != nil {
			t.Fatalf("post-rollback decode step %d: %v", len(specOut), err)
		}
		specOut = append(specOut, nt)
	}
	for i := range ref {
		if specOut[i] != ref[i] {
			t.Fatalf("post-rollback divergence at token %d: got %v, want %v", i, specOut, ref)
		}
	}
	t.Logf("Speculative verify + rollback + continuation: 12/12 BIT-EXACT MATCH! %v", specOut)
}

func TestInkling2MTPDraftAndGenerateParity(t *testing.T) {
	modelDir := "../../models/Inkling-2-Mini"
	if _, err := os.Stat(modelDir + "/config.json"); err != nil {
		t.Skip("models/Inkling-2-Mini not present")
	}

	b, err := metal.NewBackend(0)
	if err != nil {
		t.Fatalf("metal.NewBackend: %v", err)
	}
	defer b.Close()

	cfg, err := runtime.LoadLoopAttnResConfig(modelDir)
	if err != nil {
		t.Fatalf("LoadLoopAttnResConfig: %v", err)
	}

	const maxSeq = 512
	ctx := memory.NewInferenceContext(tensor.Metal)
	ctx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytes(maxSeq)), b.Alloc)

	model, err := runtime.NewModelRuntime(b, ctx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	if err := model.LoadLoopAttnResSafetensors(modelDir); err != nil {
		t.Fatalf("LoadLoopAttnResSafetensors: %v", err)
	}

	cache := model.CreateGPUKVCache(maxSeq)
	defer cache.Free()
	cache.EnableSpeculativeCheckpoints(cfg.LoopAttnRes.MTP.BlockSize)
	b.PrewarmAttnResPipelines()

	mtp, err := runtime.LoadDSparkDrafter(model, modelDir, maxSeq)
	if err != nil {
		t.Fatalf("LoadDSparkDrafter: %v", err)
	}
	defer mtp.Close()

	tok, err := tokenizer.Load(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	tok.SetEOS(cfg.LoopAttnRes.EOSTokenID)
	tok.SetAddBOS(false)

	// Test two realistic prompts (chat + Go code) to measure real acceptance rate & verify 100% lossless parity!
	prompts := []struct {
		name string
		text string
		genN int
	}{
		{
			name: "go_code",
			text: "Write a concise iterative Go function fib(n int) int:\n```go\n",
			genN: 48,
		},
		{
			name: "chat_thinking",
			text: "<|begin_of_text|><|message_user|><|content_text|>Explain in two clear sentences why Apple Silicon unified memory helps LLM inference.<|end_message|><|message_model|><|content_thinking|>",
			genN: 48,
		},
	}

	for _, tc := range prompts {
		t.Run(tc.name, func(t *testing.T) {
			prompt, err := tok.Encode(tc.text)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}

			// 1. Reference pure greedy decode
			cache.Reset()
			tRefStart := time.Now()
			ft, err := model.DecodeWithGPUKVGreedy(prompt, 0)
			if err != nil {
				t.Fatalf("ref prefill: %v", err)
			}
			ref := make([]int, 0, tc.genN)
			ref = append(ref, ft)
			tRefDec := time.Now()
			for len(ref) < tc.genN {
				nt, err := model.DecodeWithGPUKVGreedy([]int{ref[len(ref)-1]}, len(prompt)+len(ref)-1)
				if err != nil {
					t.Fatalf("ref decode %d: %v", len(ref), err)
				}
				ref = append(ref, nt)
			}
			refDecDur := time.Since(tRefDec)
			refTotalDur := time.Since(tRefStart)

			// 2. Native DSpark MTP speculative decode
			cache.Reset()
			mtp.Reset()
			tSpecStart := time.Now()
			_, ftSpec, err := model.DecodeLoopAttnResWithAux(prompt, 0, true, mtp.AuxBuffer(len(prompt)))
			if err != nil {
				t.Fatalf("spec prefill: %v", err)
			}
			if ftSpec != ref[0] {
				t.Fatalf("prefill first token mismatch: got %d, want %d", ftSpec, ref[0])
			}

			spec := make([]int, 0, tc.genN+mtp.BlockSize())
			spec = append(spec, ftSpec)

			auxSeqLen := len(prompt)
			commitLen := len(prompt)
			commitStartPos := 0
			anchor := ftSpec
			pos := len(prompt)

			var totalDrafts, totalAccepted, steps int
			var sumDraftDur, sumVerifyDur time.Duration
			tSpecDec := time.Now()

			for len(spec) < tc.genN {
				tD := time.Now()
				drafts, err := mtp.IngestAndPropose(auxSeqLen, 0, commitLen, commitStartPos, anchor, pos)
				if err != nil {
					t.Fatalf("step %d IngestAndPropose: %v", steps, err)
				}
				draftDur := time.Since(tD)
				sumDraftDur += draftDur

				verifyIn := make([]int, 1+len(drafts))
				verifyIn[0] = anchor
				copy(verifyIn[1:], drafts)

				tV := time.Now()
				targets, err := model.VerifyLoopAttnResSpeculativeGreedy(verifyIn, pos, mtp.AuxBuffer(len(verifyIn)))
				if err != nil {
					t.Fatalf("step %d VerifyLoopAttnResSpeculativeGreedy: %v", steps, err)
				}
				verifyDur := time.Since(tV)
				sumVerifyDur += verifyDur

				accepted := 0
				for accepted < len(drafts) && targets[accepted] == drafts[accepted] {
					accepted++
				}
				bonus := targets[accepted]

				model.CommitSpeculative(accepted, len(verifyIn), pos+accepted+1)

				for k := 0; k < accepted; k++ {
					spec = append(spec, drafts[k])
				}
				spec = append(spec, bonus)

				totalDrafts += len(drafts)
				totalAccepted += accepted
				steps++

				auxSeqLen = len(verifyIn)
				commitLen = accepted + 1
				commitStartPos = pos
				anchor = bonus
				pos += accepted + 1
			}
			specDecDur := time.Since(tSpecDec)
			specTotalDur := time.Since(tSpecStart)

			// Verify 100% BIT-EXACT token parity on first tc.genN tokens
			for i := 0; i < tc.genN; i++ {
				if spec[i] != ref[i] {
					t.Fatalf("LOSSY DIVERGENCE at token %d: spec=%v vs ref=%v", i, spec[:tc.genN], ref)
				}
			}

			pureTokPerSec := float64(tc.genN-1) / refDecDur.Seconds()
			specTokPerSec := float64(len(spec)-1) / specDecDur.Seconds()
			accRate := 100.0 * float64(totalAccepted) / float64(totalDrafts)
			avgEmit := float64(len(spec)-1) / float64(steps)
			avgDraftMs := float64(sumDraftDur.Microseconds()) / float64(steps) / 1000.0
			avgVerifyMs := float64(sumVerifyDur.Microseconds()) / float64(steps) / 1000.0

			decoded, _ := tok.Decode(ref)
			t.Logf("[%s] %d/%d BIT-EXACT PARITY!", tc.name, tc.genN, tc.genN)
			t.Logf("[%s] Pure decode:  %.2f tok/s (total %v)", tc.name, pureTokPerSec, refTotalDur.Round(time.Millisecond))
			t.Logf("[%s] DSpark MTP:   %.2f tok/s (total %v) -> %.2fx decode speedup!", tc.name, specTokPerSec, specTotalDur.Round(time.Millisecond), specTokPerSec/pureTokPerSec)
			t.Logf("[%s] Acceptance:   %d/%d (%.1f%%), avg %.2f tok/step over %d steps (draft=%.2fms, verify=%.2fms)",
				tc.name, totalAccepted, totalDrafts, accRate, avgEmit, steps, avgDraftMs, avgVerifyMs)
			t.Logf("[%s] Output: %q", tc.name, decoded)
		})
	}
}
