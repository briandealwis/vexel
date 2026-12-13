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

type inkling2MTPSeqState struct {
	auxSeqLen      int
	commitLen      int
	commitStartPos int
	verifyK        int
	emaAccept      float64
	initialized    bool
}

// Inkling2MTPScheduler executes lossless speculative decoding for Inkling 2 / Inkling 2 Loop
// models using their bundled DSpark / DFlare Multi-Token Prediction drafter (mtp.safetensors).
// For greedy decoding (Temperature == 0) it runs full GPU-resident drafting + single-batch
// multi-token target verification with O(1) GPU short-conv + KV rollback and adaptive verify width.
type Inkling2MTPScheduler struct {
	*Scheduler

	mtp         *runtime.Inkling2MTPDrafter
	specMetrics SpeculativeMetrics
	seqState    map[SequenceID]*inkling2MTPSeqState
	fixedK      int // optional VEXEL_MTP_K override (0 = adaptive)
}

// NewInkling2MTPScheduler creates a lossless native DSpark MTP speculative scheduler.
func NewInkling2MTPScheduler(
	target *runtime.ModelRuntime,
	mtp *runtime.Inkling2MTPDrafter,
	tok *tokenizer.Tokenizer,
	config Config,
) (*Inkling2MTPScheduler, error) {
	if mtp == nil {
		return nil, fmt.Errorf("inkling2_mtp_scheduler: mtp drafter is nil")
	}
	base, err := NewScheduler(target, tok, config)
	if err != nil {
		return nil, err
	}
	fixedK := 0
	if s := os.Getenv("VEXEL_MTP_K"); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v >= 1 {
			if v > mtp.Gamma() {
				v = mtp.Gamma()
			}
			fixedK = v
		}
	}
	return &Inkling2MTPScheduler{
		Scheduler: base,
		mtp:       mtp,
		seqState:  make(map[SequenceID]*inkling2MTPSeqState),
		fixedK:    fixedK,
	}, nil
}

// Run starts the Inkling 2 DSpark MTP speculative scheduler loop.
func (ms *Inkling2MTPScheduler) Run(ctx context.Context) error {
	ticker := time.NewTicker(1 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ms.signal:
			if err := ms.step(ctx); err != nil {
				return err
			}
			if ms.SequenceCount() > 0 {
				ms.wakeUp()
			}
		case <-ticker.C:
			if ms.SequenceCount() > 0 {
				if err := ms.step(ctx); err != nil {
					return err
				}
			}
		}
	}
}

func (ms *Inkling2MTPScheduler) step(ctx context.Context) error {
	ready := ms.collectReady()

	ms.mu.Lock()
	ms.metrics.ActiveSequences = len(ms.sequences)
	ms.mu.Unlock()

	batch := ms.formBatches(ready)
	if len(batch) == 0 {
		return nil
	}

	// Native DSpark MTP greedy fast path (100% lossless bit-exact parity)
	if len(batch) == 1 && ms.runtime.GPUKVCache() != nil && ms.config.SamplerConfig.Temperature == 0 {
		return ms.runMTPDecodeStep(ctx, batch)
	}
	return ms.runDecodeStep(ctx, batch)
}

func (ms *Inkling2MTPScheduler) runMTPPrefill(seq *Sequence) error {
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		seq.SetState(StateDecoding)
		return nil
	}

	if cache := ms.runtime.GPUKVCache(); cache != nil {
		cache.Reset()
		cache.EnableSpeculativeCheckpoints(ms.mtp.BlockSize())
	}
	ms.mtp.Reset()

	startTime := time.Now()
	_, tokenID, err := ms.runtime.DecodeInkling2WithAux(promptTokens, 0, true, ms.mtp.AuxBuffer(len(promptTokens)))
	if err != nil {
		return fmt.Errorf("Inkling 2 MTP prefill failed: %w", err)
	}
	prefillTime := time.Since(startTime)

	seq.SetPrefillComplete(len(promptTokens))
	seq.AddGeneratedToken(tokenID)

	initK := ms.fixedK
	if initK <= 0 {
		initK = 5
		if initK > ms.mtp.Gamma() {
			initK = ms.mtp.Gamma()
		}
	}
	ms.seqState[seq.ID()] = &inkling2MTPSeqState{
		auxSeqLen:      len(promptTokens),
		commitLen:      len(promptTokens),
		commitStartPos: 0,
		verifyK:        initK,
		emaAccept:      3.0,
		initialized:    true,
	}

	ms.mu.Lock()
	ms.metrics.TotalTokens += len(promptTokens)
	ms.metrics.PrefillTokens += len(promptTokens)
	ms.metrics.PrefillTime += prefillTime
	ms.mu.Unlock()

	eosToken := 2
	if ms.tokenizer != nil {
		eosToken = ms.tokenizer.EOS()
	}
	if tokenID == eosToken {
		seq.SetState(StateFinished)
		seq.Close()
		delete(ms.seqState, seq.ID())
		return nil
	}

	var text string
	if ms.tokenizer != nil {
		text, _ = ms.tokenizer.Decode([]int{tokenID})
	} else {
		text = fmt.Sprintf(" %d", tokenID)
	}
	seq.PushToken(tokenID, text)
	seq.SetState(StateDecoding)
	return nil
}

func (ms *Inkling2MTPScheduler) runMTPDecodeStep(ctx context.Context, batch []*Sequence) error {
	seq := batch[0]

	if seq.State() == StatePending && len(seq.PromptTokens()) > 0 && !seq.IsPrefillComplete() {
		return ms.runMTPPrefill(seq)
	}
	if seq.State() != StateDecoding && !(seq.State() == StatePending && seq.IsPrefillComplete()) {
		return nil
	}

	st := ms.seqState[seq.ID()]
	if st == nil || !st.initialized {
		return ms.runDecodeStep(ctx, batch)
	}

	anchorToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		return ms.runDecodeStep(ctx, batch)
	}

	// Choose verifyK respecting remaining max-tokens budget
	k := st.verifyK
	if ms.fixedK > 0 {
		k = ms.fixedK
	}
	if k <= 0 || k > ms.mtp.Gamma() {
		k = ms.mtp.Gamma()
	}
	if ms.config.MaxTokens > 0 {
		remBudget := ms.config.MaxTokens - len(seq.GeneratedTokens()) - 1
		if remBudget <= 0 {
			delete(ms.seqState, seq.ID())
			return ms.runDecodeStep(ctx, batch)
		}
		if k > remBudget {
			k = remBudget
		}
	}

	// 1. Ingest committed target aux rows into 3-layer draft KV & propose k tokens in ONE GPU batch
	draftStart := time.Now()
	draftTokens, err := ms.mtp.IngestAndProposeN(
		st.auxSeqLen, 0, st.commitLen, st.commitStartPos,
		anchorToken, pos, k,
	)
	draftDur := time.Since(draftStart)
	if err != nil || len(draftTokens) == 0 {
		delete(ms.seqState, seq.ID())
		return ms.runDecodeStep(ctx, batch)
	}

	// 2. Verify [anchor, drafts[0..k-1]] in ONE GPU batch while capturing next-step target aux rows
	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = anchorToken
	copy(verifyTokens[1:], draftTokens)

	verifyStart := time.Now()
	targetTokens, err := ms.runtime.VerifyInkling2SpeculativeGreedy(
		verifyTokens, pos, ms.mtp.AuxBuffer(len(verifyTokens)),
	)
	verifyDur := time.Since(verifyStart)
	if err != nil {
		delete(ms.seqState, seq.ID())
		return ms.runDecodeStep(ctx, batch)
	}

	ms.specMetrics.VerificationSteps++
	ms.specMetrics.DraftTokensGenerated += len(draftTokens)
	ms.specMetrics.DraftTime += draftDur
	ms.specMetrics.VerifyTime += verifyDur

	// 3. Greedy lossless acceptance + bonus token
	numAccepted := 0
	for numAccepted < len(draftTokens) && numAccepted < len(targetTokens) && targetTokens[numAccepted] == draftTokens[numAccepted] {
		numAccepted++
	}
	bonusToken := targetTokens[numAccepted]
	ms.specMetrics.DraftTokensAccepted += numAccepted

	// 4. O(1) GPU commit/rollback of target KV cache + 48-layer short-conv checkpoints
	newLen := pos + 1 + numAccepted
	ms.runtime.CommitSpeculative(numAccepted, len(verifyTokens), newLen)

	// Update drafter commit window & adaptive verifyK for next iteration
	st.auxSeqLen = len(verifyTokens)
	st.commitLen = numAccepted + 1
	st.commitStartPos = pos
	if ms.fixedK == 0 {
		gamma := ms.mtp.Gamma()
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
	if ms.tokenizer != nil {
		eosToken = ms.tokenizer.EOS()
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
			seq.SetState(StateFinished)
			seq.Close()
			finished = true
			break
		}

		if ms.config.MaxTokens > 0 && len(seq.GeneratedTokens()) >= ms.config.MaxTokens {
			seq.SetState(StateFinished)
			seq.Close()
			finished = true
			break
		}

		var text string
		if ms.tokenizer != nil {
			text, _ = ms.tokenizer.Decode([]int{tokenID})
		} else {
			text = fmt.Sprintf(" %d", tokenID)
		}
		seq.PushToken(tokenID, text)
	}
	if finished {
		delete(ms.seqState, seq.ID())
	}

	ms.mu.Lock()
	ms.metrics.TotalTokens += emitted
	ms.metrics.DecodeTokens += emitted
	ms.metrics.DecodeTime += draftDur + verifyDur
	ms.mu.Unlock()

	return nil
}

// SpecMetrics returns the current Inkling 2 DSpark MTP speculative decoding metrics.
func (ms *Inkling2MTPScheduler) SpecMetrics() SpeculativeMetrics {
	return ms.specMetrics
}
