package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"vexel/inference/backend/cpu"
	"vexel/inference/memory"
	"vexel/inference/pkg/sampler"
	"vexel/inference/runtime"
	"vexel/inference/scheduler"
	"vexel/inference/tensor"
)

func buildTinyPagedRuntime(t *testing.T) *runtime.ModelRuntime {
	t.Helper()
	be := cpu.NewCPUBackend()
	cfg := runtime.ModelConfig{
		Architecture:      "llama",
		VocabSize:         32,
		HiddenSize:        16,
		IntermediateSize:  32,
		NumHiddenLayers:   2,
		NumAttentionHeads: 2,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		MaxSeqLen:         64,
		RoPETheta:         10000.0,
		RMSNormEPS:        1e-5,
		NormType:          runtime.NormRMSNorm,
		MLPType:           runtime.MLPSwiGLU,
		DType:             tensor.Float32,
	}
	memCtx := memory.NewInferenceContext(tensor.CPU)
	memCtx.AddArenaWithBackend(memory.Scratch, int(cfg.GPUKVArenaBytesForBatch(64, 16)), be.Alloc)
	rt, err := runtime.NewModelRuntime(be, memCtx, nil, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime: %v", err)
	}
	allocF32 := func(dims ...int) tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		ptr := be.Alloc(n * 4)
		return tensor.NewTensor(tensor.NewShape(dims...), tensor.Float32, ptr)
	}
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	rt.Embedding = allocF32(V, H)
	rt.FinalNorm = allocF32(H)
	rt.OutputHead = allocF32(V, H)
	for il := 0; il < cfg.NumHiddenLayers; il++ {
		blk := rt.Layer(il)
		blk.AttnNorm = allocF32(H)
		blk.Wq = allocF32(qDim, H)
		blk.Wk = allocF32(kvDim, H)
		blk.Wv = allocF32(kvDim, H)
		blk.Wo = allocF32(H, qDim)
		blk.FFNNorm = allocF32(H)
		blk.W1 = allocF32(I, H)
		blk.W2 = allocF32(H, I)
		blk.W3 = allocF32(I, H)
	}
	if _, err := rt.EnablePagedBatching(8, 32); err != nil {
		t.Fatalf("EnablePagedBatching: %v", err)
	}
	return rt
}

func TestServer_ConcurrentBatchCompletionsAndMetrics(t *testing.T) {
	rt := buildTinyPagedRuntime(t)
	defer rt.Close()

	sched, err := scheduler.NewScheduler(rt, nil, scheduler.Config{
		MaxBatchSize:  8,
		MaxSequences:  32,
		MaxTokens:     6,
		SamplerConfig: sampler.Config{Temperature: 0},
	})
	if err != nil {
		t.Fatalf("NewScheduler: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = sched.Run(ctx)
	}()
	defer func() {
		cancel()
		<-done
	}()

	srv := NewServer(sched)
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Fire 8 concurrent requests (mix of /generate, /v1/completions blocking, /v1/completions streaming)
	const N = 8
	var wg sync.WaitGroup
	errs := make(chan error, N)
	for i := 0; i < N; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			temp := 0.0
			if idx%3 == 0 {
				body, _ := json.Marshal(map[string]any{
					"prompt":      "hello",
					"max_tokens":  4,
					"temperature": temp,
				})
				resp, err := http.Post(ts.URL+"/generate", "application/json", bytes.NewReader(body))
				if err != nil {
					errs <- err
					return
				}
				defer resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					errs <- io.ErrUnexpectedEOF
					return
				}
				var out map[string]string
				if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
					errs <- err
					return
				}
				if out["text"] == "" {
					errs <- io.ErrUnexpectedEOF
				}
			} else if idx%3 == 1 {
				body, _ := json.Marshal(map[string]any{
					"model":       "tiny",
					"prompt":      "world",
					"max_tokens":  5,
					"temperature": temp,
					"stream":      false,
				})
				resp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewReader(body))
				if err != nil {
					errs <- err
					return
				}
				defer resp.Body.Close()
				var out struct {
					Choices []struct {
						Text string `json:"text"`
					} `json:"choices"`
					Usage struct {
						CompletionTokens int `json:"completion_tokens"`
					} `json:"usage"`
				}
				if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
					errs <- err
					return
				}
				if len(out.Choices) != 1 || out.Usage.CompletionTokens != 5 {
					errs <- io.ErrUnexpectedEOF
				}
			} else {
				body, _ := json.Marshal(map[string]any{
					"prompt":     "stream",
					"max_tokens": 3,
					"stream":     true,
				})
				resp, err := http.Post(ts.URL+"/v1/completions", "application/json", bytes.NewReader(body))
				if err != nil {
					errs <- err
					return
				}
				defer resp.Body.Close()
				raw, err := io.ReadAll(resp.Body)
				if err != nil {
					errs <- err
					return
				}
				if !strings.Contains(string(raw), "data: [DONE]") {
					errs <- io.ErrUnexpectedEOF
				}
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent request failed: %v", err)
	}

	// Verify /metrics reports completed sequences and zero leaked KV blocks
	resp, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	defer resp.Body.Close()
	var m map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&m); err != nil {
		t.Fatalf("decode /metrics: %v", err)
	}
	totalBlk := int(m["kv_blocks_total"].(float64))
	freeBlk := int(m["kv_blocks_free"].(float64))
	if totalBlk == 0 {
		t.Fatalf("expected non-zero kv_blocks_total, got %v", m)
	}
	// Wait briefly for any queued pendingFreeKV drain
	deadline := time.Now().Add(200 * time.Millisecond)
	for freeBlk < totalBlk && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
		r2, _ := http.Get(ts.URL + "/metrics")
		_ = json.NewDecoder(r2.Body).Decode(&m)
		r2.Body.Close()
		freeBlk = int(m["kv_blocks_free"].(float64))
	}
	if freeBlk != totalBlk {
		t.Fatalf("KV block leak after 8 concurrent requests: free=%d total=%d", freeBlk, totalBlk)
	}
}
