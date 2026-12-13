package internal_test

import (
	"bytes"
	"strings"
	"sync"
	"testing"
	"time"
	"vexel/inference/cmd/vexel/internal"
	"vexel/inference/scheduler"
)

type mockChatScheduler struct {
	mu          sync.Mutex
	metrics     scheduler.SchedulerMetrics
	recordSeqTTFT bool
	ttftDelay   time.Duration
	tokens      []string
}

func (m *mockChatScheduler) AddSequence(seq *scheduler.Sequence) {
	if m.recordSeqTTFT {
		seq.MarkSubmitted(time.Now())
	}
	go func() {
		if m.ttftDelay > 0 {
			time.Sleep(m.ttftDelay)
		}
		var ttft time.Duration
		if m.recordSeqTTFT {
			ttft, _ = seq.RecordFirstToken(time.Now())
		}
		for i, tok := range m.tokens {
			seq.PushToken(i+1, tok)
		}
		m.mu.Lock()
		m.metrics.PrefillTokens += 10
		m.metrics.PrefillTime += 10 * time.Millisecond
		m.metrics.DecodeTokens += len(m.tokens)
		m.metrics.DecodeTime += 20 * time.Millisecond
		if ttft > 0 {
			m.metrics.TotalTTFT += ttft
			m.metrics.TTFTCount++
			m.metrics.LastTTFT = ttft
		}
		m.mu.Unlock()
		seq.Close()
	}()
}

func (m *mockChatScheduler) Metrics() scheduler.SchedulerMetrics {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.metrics
}

func TestChatLoop(t *testing.T) {
	// Mock Stdin with two inputs
	input := "Hello\nExit\n"
	r := strings.NewReader(input)
	var w bytes.Buffer

	err := internal.RunChatLoop(r, &w, nil) // nil scheduler

	output := w.String()
	if !strings.Contains(output, ">>") {
		t.Error("Expected prompt '>>' in output")
	}

	if err == nil {
		t.Error("Expected error for nil scheduler")
	}
}

func TestChatLoopReportsTTFT(t *testing.T) {
	sched := &mockChatScheduler{
		recordSeqTTFT: true,
		ttftDelay:     5 * time.Millisecond,
		tokens:        []string{"Hello", " world"},
	}

	input := "Hi\nSecond turn\nexit\n"
	var w bytes.Buffer

	err := internal.RunChatLoopWithConfig(strings.NewReader(input), &w, sched, internal.REPLConfig{
		ChatMode: false,
	})
	if err != nil {
		t.Fatalf("RunChatLoopWithConfig failed: %v", err)
	}

	out := w.String()
	if count := strings.Count(out, "Hello world"); count != 2 {
		t.Errorf("expected 2 responses, got %d in output:\n%s", count, out)
	}
	if count := strings.Count(out, "ttft: "); count != 2 {
		t.Errorf("expected 2 ttft stats lines, got %d in output:\n%s", count, out)
	}
	if strings.Contains(out, "ttft: 0.0 ms") {
		t.Errorf("expected non-zero ttft after 5ms delay, got output:\n%s", out)
	}
}

func TestChatLoopObservedTTFTFallback(t *testing.T) {
	sched := &mockChatScheduler{
		recordSeqTTFT: false, // simulate scheduler not setting seq.TTFT()
		ttftDelay:     5 * time.Millisecond,
		tokens:        []string{"OK"},
	}

	var w bytes.Buffer
	err := internal.RunChatLoopWithConfig(strings.NewReader("Ping\nexit\n"), &w, sched, internal.REPLConfig{
		ChatMode: false,
	})
	if err != nil {
		t.Fatalf("RunChatLoopWithConfig failed: %v", err)
	}

	out := w.String()
	if !strings.Contains(out, "ttft: ") {
		t.Errorf("expected ttft in output:\n%s", out)
	}
	if strings.Contains(out, "ttft: 0.0 ms") {
		t.Errorf("expected non-zero observed ttft fallback, got output:\n%s", out)
	}
}
