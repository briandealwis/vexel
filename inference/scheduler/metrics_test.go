package scheduler_test

import (
	"context"
	"testing"
	"time"
	"vexel/inference/backend/cpu"
	"vexel/inference/kv"
	"vexel/inference/memory"
	"vexel/inference/runtime"
	"vexel/inference/scheduler"
	"vexel/inference/tensor"
)

func newTestCPURuntime(t *testing.T) *runtime.ModelRuntime {
	t.Helper()
	cfg := runtime.Llama3_8B()
	cfg.NumHiddenLayers = 1
	cfg.HiddenSize = 64
	cfg.NumAttentionHeads = 4
	cfg.NumKeyValueHeads = 2
	cfg.IntermediateSize = 128
	cfg.VocabSize = 64

	b := cpu.NewCPUBackend()
	memCtx := memory.NewInferenceContext(tensor.CPU)
	memCtx.AddArena(memory.Scratch, 4*1024*1024)
	cache := &kv.KVCache{}

	rt, err := runtime.NewModelRuntime(b, memCtx, cache, cfg)
	if err != nil {
		t.Fatalf("NewModelRuntime failed: %v", err)
	}
	return rt
}

// MockRuntime is a stub for benchmarking that simulates delay
type MockRuntime struct {
	*runtime.ModelRuntime
}

// DecodeStep overrides the default to simulate work
// func (m *MockRuntime) DecodeStep(inputs runtime.BatchRuntimeInputs) (tensor.Tensor, error) {
// 	time.Sleep(10 * time.Millisecond) // Simulates 10ms processing time
// 	return tensor.Tensor{}, nil
// }
// Note: Overriding methods of embedded structs in Go requires defining the interface or using a struct that HAS the method.
// Since ModelRuntime is a struct, we can't easily override its methods dynamically unless we subclass or interface it.
// For benchmarks, we measure the *Scheduler's* overhead + the actual runtime cost.
// If runtime is fast (stubbed), we measure scheduler overhead.

func BenchmarkSchedulerCycle(b *testing.B) {
	// Setup
	cfg := scheduler.Config{MaxBatchSize: 128, MaxSequences: 128}
	rt := &runtime.ModelRuntime{} // Stub returns immediately (error or nil)
	sched, _ := scheduler.NewScheduler(rt, nil, cfg)

	// Add sequences
	for i := 0; i < 100; i++ {
		sched.AddSequence(scheduler.NewSequence(scheduler.SequenceID(i), "Prompt"))
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		// Manually call step to avoid ticker wait
		// We need to expose Step for testing or use Run with immediate cancellation?
		// Run loops with ticker.
		// Let's assume we can call an internal step or we modify Scheduler to allow manual stepping.
		// For now, let's just check if we can measure "Collect + Batch" time via public API if available.
		// Since we don't have public Step, we might skip this or move to internal test.
	}
}

// Actual test for metrics collection
func TestPerformanceMetrics(t *testing.T) {
	cfg := scheduler.Config{MaxBatchSize: 8, MaxSequences: 16}
	rt := newTestCPURuntime(t)
	sched, err := scheduler.NewScheduler(rt, nil, cfg)
	if err != nil {
		t.Fatalf("NewScheduler failed: %v", err)
	}

	seq := scheduler.NewSequence(1, "Test")
	sched.AddSequence(seq)

	// Run scheduler loop until first token is emitted
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = sched.Run(ctx)
	}()

	select {
	case <-seq.TokenChan():
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for first token")
	}

	firstTTFT := seq.TTFT()
	if firstTTFT <= 0 {
		t.Errorf("expected positive sequence TTFT, got %v", firstTTFT)
	}
	if !seq.HasFirstToken() {
		t.Error("expected seq.HasFirstToken() == true after first token")
	}

	// Wait for at least one more token to verify TTFT is immutable after first token
	select {
	case <-seq.TokenChan():
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for second token")
	}

	cancel()
	<-done

	if seq.TTFT() != firstTTFT {
		t.Errorf("TTFT changed after subsequent token: got %v, want %v", seq.TTFT(), firstTTFT)
	}

	metrics := sched.Metrics()
	if metrics.ActiveSequences != 1 {
		t.Errorf("Expected 1 active sequence, got %d", metrics.ActiveSequences)
	}
	if metrics.TTFTCount != 1 {
		t.Errorf("Expected TTFTCount=1, got %d", metrics.TTFTCount)
	}
	if metrics.LastTTFT != firstTTFT {
		t.Errorf("Expected LastTTFT=%v, got %v", firstTTFT, metrics.LastTTFT)
	}
	if metrics.AverageTTFT() != firstTTFT {
		t.Errorf("Expected AverageTTFT=%v, got %v", firstTTFT, metrics.AverageTTFT())
	}
}

func TestSequenceTTFT(t *testing.T) {
	t.Run("zero_before_submit_and_first_token", func(t *testing.T) {
		seq := scheduler.NewSequence(1, "hi")
		if seq.TTFT() != 0 {
			t.Errorf("expected 0 TTFT, got %v", seq.TTFT())
		}
		if seq.HasFirstToken() {
			t.Error("expected HasFirstToken=false")
		}
		if !seq.SubmitTime().IsZero() || !seq.FirstTokenTime().IsZero() {
			t.Error("expected zero timestamps on new sequence")
		}
	})

	t.Run("record_without_submit_returns_false", func(t *testing.T) {
		seq := scheduler.NewSequence(2, "hi")
		ttft, ok := seq.RecordFirstToken(time.Now())
		if ok || ttft != 0 {
			t.Errorf("expected (0, false) without submit time, got (%v, %v)", ttft, ok)
		}
		if seq.TTFT() != 0 {
			t.Errorf("expected TTFT=0 without submit time, got %v", seq.TTFT())
		}
	})

	t.Run("idempotent_submit_and_first_token", func(t *testing.T) {
		seq := scheduler.NewSequence(3, "hi")
		t0 := time.Now()
		seq.MarkSubmitted(t0)
		seq.MarkSubmitted(t0.Add(10 * time.Millisecond)) // must be ignored

		if !seq.SubmitTime().Equal(t0) {
			t.Errorf("SubmitTime overwritten: got %v, want %v", seq.SubmitTime(), t0)
		}

		t1 := t0.Add(25 * time.Millisecond)
		ttft, ok := seq.RecordFirstToken(t1)
		if !ok {
			t.Fatal("expected RecordFirstToken to succeed on first call")
		}
		if ttft != 25*time.Millisecond {
			t.Errorf("got ttft=%v, want 25ms", ttft)
		}

		// Second call must be ignored
		ttft2, ok2 := seq.RecordFirstToken(t0.Add(100 * time.Millisecond))
		if ok2 || ttft2 != 0 {
			t.Errorf("expected second RecordFirstToken=(0, false), got (%v, %v)", ttft2, ok2)
		}
		if seq.TTFT() != 25*time.Millisecond {
			t.Errorf("got seq.TTFT()=%v, want 25ms", seq.TTFT())
		}
	})

	t.Run("negative_delta_clamped_to_zero", func(t *testing.T) {
		seq := scheduler.NewSequence(4, "hi")
		t0 := time.Now()
		seq.MarkSubmitted(t0)
		ttft, ok := seq.RecordFirstToken(t0.Add(-5 * time.Millisecond))
		if !ok {
			t.Fatal("expected ok=true")
		}
		if ttft != 0 || seq.TTFT() != 0 {
			t.Errorf("expected clamped 0 TTFT, got ttft=%v seq.TTFT()=%v", ttft, seq.TTFT())
		}
	})
}

func TestSchedulerMetricsAverageTTFT(t *testing.T) {
	var zero scheduler.SchedulerMetrics
	if zero.AverageTTFT() != 0 {
		t.Errorf("expected 0 for zero TTFTCount, got %v", zero.AverageTTFT())
	}

	m := scheduler.SchedulerMetrics{
		TotalTTFT: 60 * time.Millisecond,
		TTFTCount: 3,
		LastTTFT:  15 * time.Millisecond,
	}
	if got := m.AverageTTFT(); got != 20*time.Millisecond {
		t.Errorf("got AverageTTFT=%v, want 20ms", got)
	}
}

func TestMultiSequenceTTFTMetrics(t *testing.T) {
	cfg := scheduler.Config{MaxBatchSize: 8, MaxSequences: 16}
	rt := newTestCPURuntime(t)
	sched, err := scheduler.NewScheduler(rt, nil, cfg)
	if err != nil {
		t.Fatalf("NewScheduler failed: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = sched.Run(ctx)
	}()

	seq1 := scheduler.NewSequence(1, "First")
	sched.AddSequence(seq1)
	select {
	case <-seq1.TokenChan():
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for seq1 first token")
	}

	seq2 := scheduler.NewSequence(2, "Second")
	sched.AddSequence(seq2)
	select {
	case <-seq2.TokenChan():
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for seq2 first token")
	}

	cancel()
	<-done

	if seq1.TTFT() <= 0 || seq2.TTFT() <= 0 {
		t.Fatalf("expected positive TTFTs, got seq1=%v seq2=%v", seq1.TTFT(), seq2.TTFT())
	}
	m := sched.Metrics()
	if m.TTFTCount != 2 {
		t.Errorf("expected TTFTCount=2, got %d", m.TTFTCount)
	}
	wantTotal := seq1.TTFT() + seq2.TTFT()
	if m.TotalTTFT != wantTotal {
		t.Errorf("expected TotalTTFT=%v, got %v", wantTotal, m.TotalTTFT)
	}
	if m.LastTTFT != seq2.TTFT() {
		t.Errorf("expected LastTTFT=%v, got %v", seq2.TTFT(), m.LastTTFT)
	}
	if m.AverageTTFT() != wantTotal/2 {
		t.Errorf("expected AverageTTFT=%v, got %v", wantTotal/2, m.AverageTTFT())
	}
}

func TestSpeculativeSchedulersRecordTTFT(t *testing.T) {
	t.Run("SpeculativeScheduler", func(t *testing.T) {
		cfg := scheduler.Config{MaxBatchSize: 1, MaxSequences: 1}
		target := newTestCPURuntime(t)
		draft := newTestCPURuntime(t)
		ss, err := scheduler.NewSpeculativeScheduler(target, draft, nil, cfg, scheduler.DefaultSpeculativeConfig())
		if err != nil {
			t.Fatalf("NewSpeculativeScheduler failed: %v", err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		done := make(chan struct{})
		go func() {
			defer close(done)
			_ = ss.Run(ctx)
		}()

		seq := scheduler.NewSequence(1, "Spec test")
		ss.AddSequence(seq)

		select {
		case <-seq.TokenChan():
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for speculative scheduler first token")
		}

		cancel()
		<-done

		if seq.TTFT() <= 0 {
			t.Errorf("expected positive TTFT on SpeculativeScheduler, got %v", seq.TTFT())
		}
		m := ss.Metrics()
		if m.TTFTCount != 1 || m.LastTTFT != seq.TTFT() {
			t.Errorf("unexpected metrics: TTFTCount=%d LastTTFT=%v want (1, %v)", m.TTFTCount, m.LastTTFT, seq.TTFT())
		}
	})

	t.Run("NGramSpeculativeScheduler", func(t *testing.T) {
		cfg := scheduler.Config{MaxBatchSize: 1, MaxSequences: 1}
		target := newTestCPURuntime(t)
		ns, err := scheduler.NewNGramSpeculativeScheduler(target, nil, cfg, 6)
		if err != nil {
			t.Fatalf("NewNGramSpeculativeScheduler failed: %v", err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		done := make(chan struct{})
		go func() {
			defer close(done)
			_ = ns.Run(ctx)
		}()

		seq := scheduler.NewSequence(1, "NGram test")
		ns.AddSequence(seq)

		select {
		case <-seq.TokenChan():
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for n-gram speculative scheduler first token")
		}

		cancel()
		<-done

		if seq.TTFT() <= 0 {
			t.Errorf("expected positive TTFT on NGramSpeculativeScheduler, got %v", seq.TTFT())
		}
		m := ns.Metrics()
		if m.TTFTCount != 1 || m.LastTTFT != seq.TTFT() {
			t.Errorf("unexpected metrics: TTFTCount=%d LastTTFT=%v want (1, %v)", m.TTFTCount, m.LastTTFT, seq.TTFT())
		}
	})
}
