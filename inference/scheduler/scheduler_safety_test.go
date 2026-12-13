package scheduler_test

import (
	"context"
	"testing"
	"time"

	"vexel/inference/scheduler"
)

func TestSchedulerSafetyAndSerialization(t *testing.T) {
	t.Run("oversized_prompt_fails_cleanly_without_killing_scheduler", func(t *testing.T) {
		rt := newTestCPURuntime(t)
		rt.CreateGPUKVCache(8) // maxSeqLen = 8

		sched, err := scheduler.NewScheduler(rt, nil, scheduler.Config{
			MaxBatchSize: 4,
			MaxSequences: 4,
			MaxTokens:    2,
		})
		if err != nil {
			t.Fatalf("NewScheduler: %v", err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		errCh := make(chan error, 1)
		go func() { errCh <- sched.Run(ctx) }()

		// Sequence 1 has 12 tokens > maxSeqLen(8): must fail cleanly & close its channel
		bad := scheduler.NewSequence(1, "too long")
		bad.SetPromptTokens([]int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
		sched.AddSequence(bad)

		for range bad.TokenChan() {
		}
		if bad.State() != scheduler.StateFinished {
			t.Fatalf("expected oversized sequence to be StateFinished, got %v", bad.State())
		}

		// Scheduler must still be alive (errCh empty) and SequenceCount() == 0 (no busy-spin)
		select {
		case err := <-errCh:
			t.Fatalf("scheduler Run exited unexpectedly on single sequence error: %v", err)
		default:
		}
		if got := sched.SequenceCount(); got != 0 {
			t.Fatalf("SequenceCount() = %d after sequence finished, want 0", got)
		}
		cancel()
	})
}
