package scheduler

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"time"

	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
)

type blockSpecSeqState struct {
	auxSeqLen      int
	commitLen      int
	commitStartPos int
	verifyK        int
	emaAccept      float64
	initialized    bool
}

// BlockDrafterSpeculator implements Speculator for any native target-coupled
// BlockDrafter (such as DSpark/DFlare MTP, EAGLE, or multi-token prediction heads).
// For greedy decoding (Temperature == 0) it runs single-batch GPU drafting +
// multi-token target verification with O(1) GPU KV/recurrent rollback and
// adaptive verification width.
type BlockDrafterSpeculator struct {
	mu       sync.Mutex
	drafter  runtime.BlockDrafter
	metrics  SpeculativeMetrics
	seqState map[SequenceID]*blockSpecSeqState
	fixedK   int // optional VEXEL_BLOCK_SPEC_K / VEXEL_MTP_K override (0 = adaptive)
}

var _ Speculator = (*BlockDrafterSpeculator)(nil)

// NewBlockDrafterSpeculator creates a Speculator backed by drafter.
func NewBlockDrafterSpeculator(drafter runtime.BlockDrafter) (*BlockDrafterSpeculator, error) {
	if drafter == nil {
		return nil, fmt.Errorf("block_speculative: drafter is nil")
	}
	fixedK := 0
	envK := os.Getenv("VEXEL_BLOCK_SPEC_K")
	if envK == "" {
		envK = os.Getenv("VEXEL_MTP_K")
	}
	if envK != "" {
		if v, err := strconv.Atoi(envK); err == nil && v >= 1 {
			if v > drafter.Gamma() {
				v = drafter.Gamma()
			}
			fixedK = v
		}
	}
	return &BlockDrafterSpeculator{
		drafter:  drafter,
		seqState: make(map[SequenceID]*blockSpecSeqState),
		fixedK:   fixedK,
	}, nil
}

func (bs *BlockDrafterSpeculator) Name() string { return bs.drafter.Name() }

func (bs *BlockDrafterSpeculator) CanHandle(s *Scheduler) bool {
	return s.config.SamplerConfig.Temperature == 0
}

func (bs *BlockDrafterSpeculator) Prefill(s *Scheduler, seq *Sequence) (bool, error) {
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		seq.SetState(StateDecoding)
		return true, nil
	}

	if cache := s.runtime.GPUKVCache(); cache != nil {
		if len(promptTokens) > cache.MaxSeqLen() {
			return true, fmt.Errorf("prompt length %d exceeds GPU KV cache capacity %d", len(promptTokens), cache.MaxSeqLen())
		}
		cache.Reset()
		cache.EnableSpeculativeCheckpoints(bs.drafter.BlockSize())
	}
	bs.drafter.Reset()

	startTime := time.Now()
	tokenID, err := bs.drafter.PrefillWithAux(s.runtime, promptTokens)
	if err != nil {
		return true, fmt.Errorf("block speculative prefill failed: %w", err)
	}
	prefillTime := time.Since(startTime)

	seq.SetPrefillComplete(len(promptTokens))

	initK := bs.fixedK
	if initK <= 0 {
		initK = 5
		if initK > bs.drafter.Gamma() {
			initK = bs.drafter.Gamma()
		}
	}
	bs.mu.Lock()
	bs.seqState[seq.ID()] = &blockSpecSeqState{
		auxSeqLen:      len(promptTokens),
		commitLen:      len(promptTokens),
		commitStartPos: 0,
		verifyK:        initK,
		emaAccept:      3.0,
		initialized:    true,
	}
	bs.mu.Unlock()

	s.mu.Lock()
	s.metrics.TotalTokens += len(promptTokens)
	s.metrics.PrefillTokens += len(promptTokens)
	s.metrics.PrefillTime += prefillTime
	s.mu.Unlock()

	if s.emitGeneratedToken(seq, tokenID) {
		bs.mu.Lock()
		delete(bs.seqState, seq.ID())
		bs.mu.Unlock()
		return true, nil
	}
	seq.SetState(StateDecoding)
	return true, nil
}

func (bs *BlockDrafterSpeculator) Step(s *Scheduler, seq *Sequence) (bool, error) {
	bs.mu.Lock()
	st := bs.seqState[seq.ID()]
	bs.mu.Unlock()
	if st == nil || !st.initialized {
		return false, nil
	}

	anchorToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		return false, nil
	}

	// Choose verifyK respecting remaining max-tokens budget
	k := st.verifyK
	if bs.fixedK > 0 {
		k = bs.fixedK
	}
	if k <= 0 || k > bs.drafter.Gamma() {
		k = bs.drafter.Gamma()
	}
	if s.config.MaxTokens > 0 {
		remBudget := s.config.MaxTokens - len(seq.GeneratedTokens()) - 1
		if remBudget <= 0 {
			bs.mu.Lock()
			delete(bs.seqState, seq.ID())
			bs.mu.Unlock()
			return false, nil
		}
		if k > remBudget {
			k = remBudget
		}
	}

	// 1. Ingest committed target aux rows & propose k draft tokens in ONE GPU batch
	draftStart := time.Now()
	draftTokens, err := bs.drafter.ProposeN(
		st.auxSeqLen, 0, st.commitLen, st.commitStartPos,
		anchorToken, pos, k,
	)
	draftDur := time.Since(draftStart)
	if err != nil || len(draftTokens) == 0 {
		bs.mu.Lock()
		delete(bs.seqState, seq.ID())
		bs.mu.Unlock()
		return false, nil
	}

	// 2. Verify [anchor, drafts[0..k-1]] in ONE GPU batch while capturing next-step target aux rows
	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = anchorToken
	copy(verifyTokens[1:], draftTokens)

	verifyStart := time.Now()
	targetTokens, err := bs.drafter.VerifyWithAux(s.runtime, verifyTokens, pos)
	verifyDur := time.Since(verifyStart)
	if err != nil {
		bs.mu.Lock()
		delete(bs.seqState, seq.ID())
		bs.mu.Unlock()
		return false, nil
	}

	// 3. Greedy lossless acceptance + bonus token
	numAccepted := 0
	for numAccepted < len(draftTokens) && numAccepted < len(targetTokens) && targetTokens[numAccepted] == draftTokens[numAccepted] {
		numAccepted++
	}
	bonusToken := targetTokens[numAccepted]

	bs.mu.Lock()
	bs.metrics.VerificationSteps++
	bs.metrics.DraftTokensGenerated += len(draftTokens)
	bs.metrics.DraftTokensAccepted += numAccepted
	bs.metrics.DraftTime += draftDur
	bs.metrics.VerifyTime += verifyDur
	bs.mu.Unlock()

	// 4. O(1) GPU commit/rollback of target KV cache + recurrent checkpoints
	newLen := pos + 1 + numAccepted
	s.runtime.CommitSpeculative(numAccepted, len(verifyTokens), newLen)

	// Update drafter commit window & adaptive verifyK for next iteration
	st.auxSeqLen = len(verifyTokens)
	st.commitLen = numAccepted + 1
	st.commitStartPos = pos
	if bs.fixedK == 0 {
		gamma := bs.drafter.Gamma()
		st.emaAccept = 0.65*st.emaAccept + 0.35*float64(numAccepted)
		if numAccepted == k && k < gamma {
			nextK := k + 2
			if nextK > gamma {
				nextK = gamma
			}
			st.verifyK = nextK
		} else if st.emaAccept >= 3.8 {
			st.verifyK = gamma
		} else if st.emaAccept >= 2.6 {
			st.verifyK = min(gamma, 5)
		} else if st.emaAccept >= 1.6 {
			st.verifyK = min(gamma, 4)
		} else {
			st.verifyK = min(gamma, 3)
		}
	}

	// 5. Emit accepted tokens + bonus token via Scheduler's unified helper
	acceptedTokens := make([]int, 0, numAccepted+1)
	acceptedTokens = append(acceptedTokens, draftTokens[:numAccepted]...)
	acceptedTokens = append(acceptedTokens, bonusToken)

	if _, finished := s.emitSpeculativeTokens(seq, acceptedTokens, draftDur+verifyDur); finished {
		bs.mu.Lock()
		delete(bs.seqState, seq.ID())
		bs.mu.Unlock()
	}

	return true, nil
}

func (bs *BlockDrafterSpeculator) Metrics() SpeculativeMetrics {
	bs.mu.Lock()
	defer bs.mu.Unlock()
	return bs.metrics
}

// BlockSpeculativeScheduler is a convenience wrapper around Scheduler configured with
// a BlockDrafterSpeculator. It inherits Scheduler.Run() directly.
type BlockSpeculativeScheduler struct {
	*Scheduler
}

// NewBlockSpeculativeScheduler creates a lossless block-drafter speculative scheduler.
func NewBlockSpeculativeScheduler(
	target *runtime.ModelRuntime,
	drafter runtime.BlockDrafter,
	tok *tokenizer.Tokenizer,
	config Config,
) (*BlockSpeculativeScheduler, error) {
	spec, err := NewBlockDrafterSpeculator(drafter)
	if err != nil {
		return nil, err
	}
	base, err := NewScheduler(target, tok, config)
	if err != nil {
		return nil, err
	}
	base.SetSpeculator(spec)
	return &BlockSpeculativeScheduler{Scheduler: base}, nil
}
