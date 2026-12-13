package scheduler

import (
	"context"
	"fmt"
	"os"
	"strconv"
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

// BlockSpeculativeScheduler executes lossless speculative decoding with any native
// target-coupled BlockDrafter (such as DSpark/DFlare MTP, EAGLE, or multi-token
// prediction heads). For greedy decoding (Temperature == 0) it runs single-batch
// GPU drafting + multi-token target verification with O(1) GPU KV/recurrent rollback
// and adaptive verification width.
type BlockSpeculativeScheduler struct {
	*Scheduler

	drafter     runtime.BlockDrafter
	specMetrics SpeculativeMetrics
	seqState    map[SequenceID]*blockSpecSeqState
	fixedK      int // optional VEXEL_MTP_K / VEXEL_BLOCK_SPEC_K override (0 = adaptive)
}

// NewBlockSpeculativeScheduler creates a lossless block-drafter speculative scheduler.
func NewBlockSpeculativeScheduler(
	target *runtime.ModelRuntime,
	drafter runtime.BlockDrafter,
	tok *tokenizer.Tokenizer,
	config Config,
) (*BlockSpeculativeScheduler, error) {
	if drafter == nil {
		return nil, fmt.Errorf("block_speculative: drafter is nil")
	}
	base, err := NewScheduler(target, tok, config)
	if err != nil {
		return nil, err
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
	return &BlockSpeculativeScheduler{
		Scheduler: base,
		drafter:   drafter,
		seqState:  make(map[SequenceID]*blockSpecSeqState),
		fixedK:    fixedK,
	}, nil
}

// Run starts the block speculative scheduler loop.
func (bs *BlockSpeculativeScheduler) Run(ctx context.Context) error {
	ticker := time.NewTicker(1 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-bs.signal:
			if err := bs.step(ctx); err != nil {
				return err
			}
			if bs.SequenceCount() > 0 {
				bs.wakeUp()
			}
		case <-ticker.C:
			if bs.SequenceCount() > 0 {
				if err := bs.step(ctx); err != nil {
					return err
				}
			}
		}
	}
}

func (bs *BlockSpeculativeScheduler) step(ctx context.Context) error {
	ready := bs.collectReady()

	bs.mu.Lock()
	bs.metrics.ActiveSequences = len(bs.sequences)
	bs.mu.Unlock()

	batch := bs.formBatches(ready)
	if len(batch) == 0 {
		return nil
	}

	// Native block-drafter greedy fast path (100% lossless bit-exact parity)
	if len(batch) == 1 && bs.runtime.GPUKVCache() != nil && bs.config.SamplerConfig.Temperature == 0 {
		return bs.runBlockDecodeStep(ctx, batch)
	}
	return bs.runDecodeStep(ctx, batch)
}

func (bs *BlockSpeculativeScheduler) runBlockPrefill(seq *Sequence) error {
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		seq.SetState(StateDecoding)
		return nil
	}

	if cache := bs.runtime.GPUKVCache(); cache != nil {
		if len(promptTokens) > cache.MaxSeqLen() {
			return fmt.Errorf("prompt length %d exceeds GPU KV cache capacity %d", len(promptTokens), cache.MaxSeqLen())
		}
		cache.Reset()
		cache.EnableSpeculativeCheckpoints(bs.drafter.BlockSize())
	}
	bs.drafter.Reset()

	startTime := time.Now()
	tokenID, err := bs.drafter.PrefillWithAux(bs.runtime, promptTokens)
	if err != nil {
		return fmt.Errorf("block speculative prefill failed: %w", err)
	}
	prefillTime := time.Since(startTime)

	seq.SetPrefillComplete(len(promptTokens))
	seq.AddGeneratedToken(tokenID)

	initK := bs.fixedK
	if initK <= 0 {
		initK = 5
		if initK > bs.drafter.Gamma() {
			initK = bs.drafter.Gamma()
		}
	}
	bs.seqState[seq.ID()] = &blockSpecSeqState{
		auxSeqLen:      len(promptTokens),
		commitLen:      len(promptTokens),
		commitStartPos: 0,
		verifyK:        initK,
		emaAccept:      3.0,
		initialized:    true,
	}

	bs.mu.Lock()
	bs.metrics.TotalTokens += len(promptTokens)
	bs.metrics.PrefillTokens += len(promptTokens)
	bs.metrics.PrefillTime += prefillTime
	bs.mu.Unlock()

	eosToken := 2
	if bs.tokenizer != nil {
		eosToken = bs.tokenizer.EOS()
	}
	if tokenID == eosToken {
		bs.recordFirstToken(seq)
		seq.SetState(StateFinished)
		seq.Close()
		delete(bs.seqState, seq.ID())
		return nil
	}

	var text string
	if bs.tokenizer != nil {
		text, _ = bs.tokenizer.Decode([]int{tokenID})
	} else {
		text = fmt.Sprintf(" %d", tokenID)
	}
	bs.recordFirstToken(seq)
	seq.PushToken(tokenID, text)
	seq.SetState(StateDecoding)
	return nil
}

func (bs *BlockSpeculativeScheduler) runBlockDecodeStep(ctx context.Context, batch []*Sequence) error {
	seq := batch[0]

	if seq.State() == StatePending && len(seq.PromptTokens()) > 0 && !seq.IsPrefillComplete() {
		return bs.runBlockPrefill(seq)
	}
	if seq.State() != StateDecoding && !(seq.State() == StatePending && seq.IsPrefillComplete()) {
		return nil
	}

	st := bs.seqState[seq.ID()]
	if st == nil || !st.initialized {
		return bs.runDecodeStep(ctx, batch)
	}

	anchorToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		return bs.runDecodeStep(ctx, batch)
	}

	// Choose verifyK respecting remaining max-tokens budget
	k := st.verifyK
	if bs.fixedK > 0 {
		k = bs.fixedK
	}
	if k <= 0 || k > bs.drafter.Gamma() {
		k = bs.drafter.Gamma()
	}
	if bs.config.MaxTokens > 0 {
		remBudget := bs.config.MaxTokens - len(seq.GeneratedTokens()) - 1
		if remBudget <= 0 {
			delete(bs.seqState, seq.ID())
			return bs.runDecodeStep(ctx, batch)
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
		delete(bs.seqState, seq.ID())
		return bs.runDecodeStep(ctx, batch)
	}

	// 2. Verify [anchor, drafts[0..k-1]] in ONE GPU batch while capturing next-step target aux rows
	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = anchorToken
	copy(verifyTokens[1:], draftTokens)

	verifyStart := time.Now()
	targetTokens, err := bs.drafter.VerifyWithAux(bs.runtime, verifyTokens, pos)
	verifyDur := time.Since(verifyStart)
	if err != nil {
		delete(bs.seqState, seq.ID())
		return bs.runDecodeStep(ctx, batch)
	}

	bs.specMetrics.VerificationSteps++
	bs.specMetrics.DraftTokensGenerated += len(draftTokens)
	bs.specMetrics.DraftTime += draftDur
	bs.specMetrics.VerifyTime += verifyDur

	// 3. Greedy lossless acceptance + bonus token
	numAccepted := 0
	for numAccepted < len(draftTokens) && numAccepted < len(targetTokens) && targetTokens[numAccepted] == draftTokens[numAccepted] {
		numAccepted++
	}
	bonusToken := targetTokens[numAccepted]
	bs.specMetrics.DraftTokensAccepted += numAccepted

	// 4. O(1) GPU commit/rollback of target KV cache + recurrent checkpoints
	newLen := pos + 1 + numAccepted
	bs.runtime.CommitSpeculative(numAccepted, len(verifyTokens), newLen)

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

	// 5. Emit accepted tokens + bonus token matching Scheduler's exact EOS / MaxTokens semantics
	acceptedTokens := make([]int, 0, numAccepted+1)
	acceptedTokens = append(acceptedTokens, draftTokens[:numAccepted]...)
	acceptedTokens = append(acceptedTokens, bonusToken)

	eosToken := 2
	if bs.tokenizer != nil {
		eosToken = bs.tokenizer.EOS()
	}

	emitted := 0
	finished := false
	for _, tokenID := range acceptedTokens {
		seq.AdvancePosition()
		if seq.State() == StatePending {
			seq.SetState(StateDecoding)
		}
		seq.AddGeneratedToken(tokenID)
		emitted++

		if tokenID == eosToken {
			bs.recordFirstToken(seq)
			seq.SetState(StateFinished)
			seq.Close()
			finished = true
			break
		}

		if bs.config.MaxTokens > 0 && len(seq.GeneratedTokens()) >= bs.config.MaxTokens {
			bs.recordFirstToken(seq)
			seq.SetState(StateFinished)
			seq.Close()
			finished = true
			break
		}

		var text string
		if bs.tokenizer != nil {
			text, _ = bs.tokenizer.Decode([]int{tokenID})
		} else {
			text = fmt.Sprintf(" %d", tokenID)
		}
		bs.recordFirstToken(seq)
		seq.PushToken(tokenID, text)
	}
	if finished {
		delete(bs.seqState, seq.ID())
	}

	bs.mu.Lock()
	bs.metrics.TotalTokens += emitted
	bs.metrics.DecodeTokens += emitted
	bs.metrics.DecodeTime += draftDur + verifyDur
	bs.mu.Unlock()

	return nil
}

// SpecMetrics returns the current block speculative decoding metrics.
func (bs *BlockSpeculativeScheduler) SpecMetrics() SpeculativeMetrics {
	return bs.specMetrics
}
