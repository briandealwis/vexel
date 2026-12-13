package scheduler_test

import (
	"context"
	"testing"
	"time"

	"vexel/inference/pkg/sampler"
	"vexel/inference/runtime"
	"vexel/inference/scheduler"
)

type mockBlockDrafter struct {
	blockSize  int
	prefillTok int
	draftSeq   []int
	targetSeq  []int
	resets     int
	proposeN   int
	verifyN    int
}

func (m *mockBlockDrafter) Name() string   { return "mock-block-drafter" }
func (m *mockBlockDrafter) BlockSize() int { return m.blockSize }
func (m *mockBlockDrafter) Gamma() int     { return m.blockSize - 1 }
func (m *mockBlockDrafter) Reset()         { m.resets++ }
func (m *mockBlockDrafter) Close()         {}

func (m *mockBlockDrafter) PrefillWithAux(_ *runtime.ModelRuntime, _ []int) (int, error) {
	return m.prefillTok, nil
}

func (m *mockBlockDrafter) ProposeN(_, _, _, _, _, _, maxDrafts int) ([]int, error) {
	m.proposeN++
	n := maxDrafts
	if n > len(m.draftSeq) {
		n = len(m.draftSeq)
	}
	out := make([]int, n)
	copy(out, m.draftSeq[:n])
	return out, nil
}

func (m *mockBlockDrafter) VerifyWithAux(_ *runtime.ModelRuntime, tokens []int, _ int) ([]int, error) {
	m.verifyN++
	out := make([]int, len(tokens))
	for i := range tokens {
		if i < len(m.targetSeq) {
			out[i] = m.targetSeq[i]
		} else {
			out[i] = 99
		}
	}
	return out, nil
}

func TestBlockSpeculativeSchedulerMockDrafter(t *testing.T) {
	rt := newTestCPURuntime(t)
	rt.CreateGPUKVCache(64)

	// Prefill produces token 10.
	// Step 1 proposes [11, 12, 13, 14] while target expects [11, 12, 20, 21]
	// -> 2 drafts accepted (11, 12) + bonus token 20 -> total 4 tokens [10, 11, 12, 20]!
	drafter := &mockBlockDrafter{
		blockSize:  5, // gamma = 4
		prefillTok: 10,
		draftSeq:   []int{11, 12, 13, 14},
		targetSeq:  []int{11, 12, 20, 21, 22},
	}

	sc := sampler.DefaultConfig()
	sc.Temperature = 0
	cfg := scheduler.Config{
		MaxBatchSize:  1,
		MaxSequences:  1,
		MaxTokens:     4,
		SamplerConfig: sc,
	}

	bs, err := scheduler.NewBlockSpeculativeScheduler(rt, drafter, nil, cfg)
	if err != nil {
		t.Fatalf("NewBlockSpeculativeScheduler: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	go func() { _ = bs.Run(ctx) }()

	seq := scheduler.NewSequence(1, "hello")
	seq.SetPromptTokens([]int{1, 2, 3})
	bs.AddSequence(seq)

	var got []int
	for tok := range seq.TokenChan() {
		got = append(got, tok.ID)
	}
	cancel()

	// MaxTokens=4 must generate AND stream all 4 tokens [10, 11, 12, 20] with no off-by-one drop.
	wantGen := []int{10, 11, 12, 20}
	if len(seq.GeneratedTokens()) != len(wantGen) {
		t.Fatalf("generated tokens = %v, want %v", seq.GeneratedTokens(), wantGen)
	}
	if len(got) != len(wantGen) {
		t.Fatalf("streamed tokens = %v, want %v", got, wantGen)
	}
	for i, w := range wantGen {
		if seq.GeneratedTokens()[i] != w || got[i] != w {
			t.Fatalf("token[%d] generated=%d streamed=%d, want %d", i, seq.GeneratedTokens()[i], got[i], w)
		}
	}
	if !seq.HasFirstToken() {
		t.Fatalf("expected HasFirstToken() == true (TTFT recorded)")
	}
	sm := bs.SpecMetrics()
	if sm.VerificationSteps != 1 || sm.DraftTokensAccepted != 2 {
		t.Fatalf("unexpected spec metrics: %+v", sm)
	}
	if drafter.resets != 1 || drafter.proposeN != 1 || drafter.verifyN != 1 {
		t.Fatalf("unexpected drafter counts: resets=%d propose=%d verify=%d", drafter.resets, drafter.proposeN, drafter.verifyN)
	}
}

func TestSchedulerSetSpeculatorDirect(t *testing.T) {
	rt := newTestCPURuntime(t)
	rt.CreateGPUKVCache(64)

	drafter := &mockBlockDrafter{
		blockSize:  4,
		prefillTok: 10,
		draftSeq:   []int{11, 12, 13},
		targetSeq:  []int{11, 12, 13, 14},
	}

	sc := sampler.DefaultConfig()
	sc.Temperature = 0
	sched, err := scheduler.NewScheduler(rt, nil, scheduler.Config{
		MaxBatchSize:  1,
		MaxSequences:  1,
		MaxTokens:     5,
		SamplerConfig: sc,
	})
	if err != nil {
		t.Fatalf("NewScheduler: %v", err)
	}
	spec, err := scheduler.NewBlockDrafterSpeculator(drafter)
	if err != nil {
		t.Fatalf("NewBlockDrafterSpeculator: %v", err)
	}
	sched.SetSpeculator(spec)
	if !sched.HasSpeculator() {
		t.Fatal("expected HasSpeculator() == true")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	go func() { _ = sched.Run(ctx) }()

	seq := scheduler.NewSequence(1, "hello")
	seq.SetPromptTokens([]int{1, 2})
	sched.AddSequence(seq)

	var got []int
	for tok := range seq.TokenChan() {
		got = append(got, tok.ID)
	}
	cancel()

	want := []int{10, 11, 12, 13, 14}
	if len(got) != len(want) {
		t.Fatalf("streamed = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got[%d]=%d, want %d", i, got[i], want[i])
		}
	}
	sm := sched.SpecMetrics()
	if sm.VerificationSteps != 1 || sm.DraftTokensAccepted != 3 {
		t.Fatalf("unexpected spec metrics: %+v", sm)
	}
}
