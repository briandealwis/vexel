//go:build metal && darwin && cgo

package runtime

import (
	"fmt"
	"testing"
	"time"
)

func TestContinuousBatchingParityAndThroughput(t *testing.T) {
	models := []struct {
		name      string
		path      string
		prompts   []string
		genTokens int
	}{
		{
			name: "FunctionGemma270M_BlockRuntime",
			path: "../../models/gemma-4/functiongemma-270m-it-Q8_0.gguf",
			prompts: []string{
				"<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n",
				"<start_of_turn>user\nCount from 1 to 5.<end_of_turn>\n<start_of_turn>model\n",
				"<start_of_turn>user\nName three colors.<end_of_turn>\n<start_of_turn>model\n",
				"<start_of_turn>user\nWhat is 2 + 2?<end_of_turn>\n<start_of_turn>model\n",
			},
			genTokens: 12,
		},
		{
			name: "Gemma4E2B_DualAttnExecutor",
			path: "../../models/gemma-4/gemma-4-E2B_q4_0-it.gguf",
			prompts: []string{
				"<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n<|thought>\n<thought|>",
				"<|turn>user\nCount from 1 to 5.<turn|>\n<|turn>model\n<|thought>\n<thought|>",
				"<|turn>user\nName three primary colors.<turn|>\n<|turn>model\n<|thought>\n<thought|>",
				"<|turn>user\nWhat is 7 times 6?<turn|>\n<|turn>model\n<|thought>\n<thought|>",
			},
			genTokens: 12,
		},
	}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			rt, tok, be := loadGemmaTestModel(t, tc.path, 256)
			defer be.Close()
			defer rt.Close()

			if !rt.SupportsPagedBatching() {
				t.Fatalf("%s should support paged batching", tc.name)
			}
			vocab := rt.Config().VocabSize

			// 1. Compute reference greedy tokens for each prompt individually via single-seq GPUKVCache
			promptToks := make([][]int, len(tc.prompts))
			refGen := make([][]int, len(tc.prompts))
			for i, p := range tc.prompts {
				toks, err := tok.Encode(p)
				if err != nil {
					t.Fatalf("Encode(%d): %v", i, err)
				}
				promptToks[i] = toks
				rt.GPUKVCache().Reset()
				gen := make([]int, tc.genTokens)
				first, err := rt.DecodeWithGPUKVGreedy(toks, 0)
				if err != nil {
					t.Fatalf("ref prefill %d: %v", i, err)
				}
				gen[0] = first
				for step := 1; step < tc.genTokens; step++ {
					nt, err := rt.DecodeWithGPUKVGreedy([]int{gen[step-1]}, len(toks)+step-1)
					if err != nil {
						t.Fatalf("ref decode %d step %d: %v", i, step, err)
					}
					gen[step] = nt
				}
				refGen[i] = gen
			}

			// 2. Enable FP16 GPUBlockPool and run continuous batching with staggered arrivals!
			// Sequences 0 & 1 arrive at step 0; sequences 2 & 3 join mid-flight at step 3!
			pool, err := rt.EnablePagedBatching(16, 128)
			if err != nil {
				t.Fatalf("EnablePagedBatching: %v", err)
			}
			defer pool.Close()

			type activeSeq struct {
				id       int64
				idx      int
				nextTok  int
				nextPos  int
				gen      []int
			}
			active := make([]*activeSeq, 0, len(tc.prompts))
			gotGen := make([][]int, len(tc.prompts))

			admit := func(idx int) {
				seqID := int64(idx + 100)
				pool.CreateSequence(seqID)
				logits, err := rt.PrefillPagedF16(promptToks[idx], seqID, 0)
				if err != nil {
					t.Fatalf("PrefillPagedF16 seq %d: %v", idx, err)
				}
				row := readLogitsRow(be, logits, vocab)
				first := argmaxF32(row)
				s := &activeSeq{
					id:      seqID,
					idx:     idx,
					nextTok: first,
					nextPos: len(promptToks[idx]),
					gen:     []int{first},
				}
				active = append(active, s)
			}

			admit(0)
			admit(1)
			staggerJoined := false
			decodeSteps := 0
			totalDecoded := 0
			tDecodeStart := time.Now()

			for len(active) > 0 {
				if !staggerJoined && decodeSteps == 3 {
					admit(2)
					admit(3)
					staggerJoined = true
				}
				B := len(active)
				toks := make([]int, B)
				poss := make([]int, B)
				ids := make([]int64, B)
				for b, s := range active {
					toks[b] = s.nextTok
					poss[b] = s.nextPos
					ids[b] = s.id
				}
				logits, err := rt.DecodeBatchPagedF16(toks, poss, ids)
				if err != nil {
					t.Fatalf("DecodeBatchPagedF16 step %d (B=%d): %v", decodeSteps, B, err)
				}
				raw := make([]byte, B*vocab*4)
				be.ToHost(raw, logits.DevicePtr())
				allLogits := bytesToFloat32(raw)

				nextActive := active[:0]
				for b, s := range active {
					row := allLogits[b*vocab : (b+1)*vocab]
					nt := argmaxF32(row)
					s.gen = append(s.gen, nt)
					s.nextTok = nt
					s.nextPos++
					totalDecoded++
					if len(s.gen) >= tc.genTokens {
						gotGen[s.idx] = s.gen
						pool.DeleteSequence(s.id)
					} else {
						nextActive = append(nextActive, s)
					}
				}
				active = nextActive
				decodeSteps++
			}
			elapsed := time.Since(tDecodeStart)

			// Verify ALL 4 sequences match single-seq GPUKVCache bit-for-bit!
			for i := range tc.prompts {
				if len(gotGen[i]) != len(refGen[i]) {
					t.Fatalf("seq %d len mismatch: got %d want %d", i, len(gotGen[i]), len(refGen[i]))
				}
				for j := range refGen[i] {
					if gotGen[i][j] != refGen[i][j] {
						t.Fatalf("seq %d token[%d] mismatch: batched=%d ref=%d\n  batched=%v\n  ref=%v",
							i, j, gotGen[i][j], refGen[i][j], gotGen[i], refGen[i])
					}
				}
			}
			if pool.FreeBlocks() != pool.MaxBlocks() {
				t.Fatalf("block leak: free=%d want=%d", pool.FreeBlocks(), pool.MaxBlocks())
			}

			// 3. Quick B=1 vs B=8 aggregate throughput benchmark on the same model!
			benchBatch := func(B, steps int) float64 {
				ids := make([]int64, B)
				toks := make([]int, B)
				poss := make([]int, B)
				for b := 0; b < B; b++ {
					ids[b] = int64(1000 + b)
					pool.CreateSequence(ids[b])
					if _, err := rt.PrefillPagedF16(promptToks[b%len(promptToks)], ids[b], 0); err != nil {
						t.Fatalf("bench prefill: %v", err)
					}
					toks[b] = refGen[b%len(refGen)][0]
					poss[b] = len(promptToks[b%len(promptToks)])
				}
				// Warmup 2 steps
				for w := 0; w < 2; w++ {
					if _, err := rt.DecodeBatchPagedF16(toks, poss, ids); err != nil {
						t.Fatalf("bench warmup: %v", err)
					}
					for b := range poss {
						poss[b]++
					}
				}
				t0 := time.Now()
				for s := 0; s < steps; s++ {
					if _, err := rt.DecodeBatchPagedF16(toks, poss, ids); err != nil {
						t.Fatalf("bench step: %v", err)
					}
					for b := range poss {
						poss[b]++
					}
				}
				dt := time.Since(t0)
				for _, id := range ids {
					pool.DeleteSequence(id)
				}
				return float64(B*steps) / dt.Seconds()
			}

			tps1 := benchBatch(1, 16)
			tps4 := benchBatch(4, 16)
			tps8 := benchBatch(8, 16)
			t.Logf("%s: 4/4 BIT-EXACT CONTINUOUS BATCH PARITY (staggered join, %d toks in %v)", tc.name, totalDecoded, elapsed.Round(time.Millisecond))
			t.Logf("%s throughput: B=1: %.1f tok/s | B=4: %.1f tok/s (%.2fx) | B=8: %.1f tok/s (%.2fx)",
				tc.name, tps1, tps4, tps4/tps1, tps8, tps8/tps1)
			fmt.Printf("[BATCH BENCH] %s: B=1 %.1f tok/s | B=4 %.1f tok/s (%.2fx) | B=8 %.1f tok/s (%.2fx)\n",
				tc.name, tps1, tps4, tps4/tps1, tps8, tps8/tps1)
		})
	}
}
