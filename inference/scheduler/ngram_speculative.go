package scheduler

import (
	"context"
	"fmt"
	"time"

	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
)

// NGramDrafter proposes speculative continuation tokens by matching the longest
// recent suffix (n-gram) in the token history (prompt + generated tokens so far).
// Zero extra model weights, sub-microsecond CPU lookup, and 100% lossless when
// verified by the target model.
type NGramDrafter struct {
	minN     int // minimum suffix length to match (default 2)
	maxN     int // maximum suffix length to try first (default 4)
	maxDraft int // max draft tokens per step (default 6, capped at 7 so M<=8)
}

// NewNGramDrafter creates a prompt-lookup / rolling-context n-gram drafter.
func NewNGramDrafter(minN, maxN, maxDraft int) *NGramDrafter {
	if minN < 1 {
		minN = 2
	}
	if maxN < minN {
		maxN = minN
	}
	if maxDraft < 1 {
		maxDraft = 4
	}
	if maxDraft > 7 {
		maxDraft = 7 // keep M = 1 + maxDraft <= 8 for hardware 8x8 MMA tiles
	}
	return &NGramDrafter{
		minN:     minN,
		maxN:     maxN,
		maxDraft: maxDraft,
	}
}

// Draft searches `history` (all tokens up to and including the current input token)
// for the longest, most-recent matching suffix of length [maxN .. minN] and returns
// up to `limit` continuation tokens (or nil if no match exists).
func (d *NGramDrafter) Draft(history []int, limit int) []int {
	if limit <= 0 || len(history) < d.minN+1 {
		return nil
	}
	if limit > d.maxDraft {
		limit = d.maxDraft
	}

	total := len(history)
	maxN := d.maxN
	if maxN > total-1 {
		maxN = total - 1
	}

	for n := maxN; n >= d.minN; n-- {
		suffix := history[total-n:]
		// Search backwards so the most recent matching context wins.
		// Match ends at pos+n <= total-1 so at least 1 continuation token exists.
		lastStart := total - n - 1
		for start := lastStart; start >= 0; start-- {
			match := true
			for k := 0; k < n; k++ {
				if history[start+k] != suffix[k] {
					match = false
					break
				}
			}
			if match {
				contStart := start + n
				avail := total - contStart
				if avail > limit {
					avail = limit
				}
				if avail <= 0 {
					continue
				}
				out := make([]int, avail)
				copy(out, history[contStart:contStart+avail])
				return out
			}
		}
	}
	return nil
}

// NGramSpeculativeScheduler wraps Scheduler with zero-extra-model prompt-lookup
// and rolling n-gram speculative decoding. When no n-gram match exists, it falls
// back directly to standard M=1 decode with zero overhead.
type NGramSpeculativeScheduler struct {
	*Scheduler

	drafter     *NGramDrafter
	specMetrics SpeculativeMetrics
}

// NewNGramSpeculativeScheduler creates a lossless n-gram speculative scheduler.
func NewNGramSpeculativeScheduler(
	target *runtime.ModelRuntime,
	tok *tokenizer.Tokenizer,
	config Config,
	maxDraft int,
) (*NGramSpeculativeScheduler, error) {
	base, err := NewScheduler(target, tok, config)
	if err != nil {
		return nil, err
	}
	if maxDraft <= 0 {
		maxDraft = 6
	}
	return &NGramSpeculativeScheduler{
		Scheduler: base,
		drafter:   NewNGramDrafter(2, 4, maxDraft),
	}, nil
}

// Run starts the n-gram speculative scheduler loop.
func (ns *NGramSpeculativeScheduler) Run(ctx context.Context) error {
	ticker := time.NewTicker(1 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ns.signal:
			if err := ns.step(ctx); err != nil {
				return err
			}
			if ns.SequenceCount() > 0 {
				ns.wakeUp()
			}
		case <-ticker.C:
			if ns.SequenceCount() > 0 {
				if err := ns.step(ctx); err != nil {
					return err
				}
			}
		}
	}
}

func (ns *NGramSpeculativeScheduler) step(ctx context.Context) error {
	ready := ns.collectReady()

	ns.mu.Lock()
	ns.metrics.ActiveSequences = len(ns.sequences)
	ns.mu.Unlock()

	batch := ns.formBatches(ready)
	if len(batch) == 0 {
		return nil
	}

	// Use n-gram speculative decode for single-sequence greedy GPU KV cache path
	if len(batch) == 1 && ns.runtime.GPUKVCache() != nil && ns.config.SamplerConfig.Temperature == 0 {
		return ns.runNGramDecodeStep(ctx, batch)
	}
	return ns.runDecodeStep(ctx, batch)
}

func (ns *NGramSpeculativeScheduler) runNGramDecodeStep(ctx context.Context, batch []*Sequence) error {
	seq := batch[0]

	// Prefill first
	if seq.State() == StatePending && len(seq.PromptTokens()) > 0 && !seq.IsPrefillComplete() {
		return ns.runGPUPrefill(seq)
	}
	if seq.State() != StateDecoding && !(seq.State() == StatePending && seq.IsPrefillComplete()) {
		return nil
	}

	inputToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		return ns.runDecodeStep(ctx, batch)
	}

	// Respect remaining max-tokens budget
	remaining := ns.drafter.maxDraft
	if ns.config.MaxTokens > 0 {
		remBudget := ns.config.MaxTokens - len(seq.GeneratedTokens()) - 1
		if remBudget <= 0 {
			return ns.runDecodeStep(ctx, batch)
		}
		if remaining > remBudget {
			remaining = remBudget
		}
	}

	// Build history = prompt + generated tokens (last element is inputToken)
	promptToks := seq.PromptTokens()
	genToks := seq.GeneratedTokens()
	history := make([]int, 0, len(promptToks)+len(genToks))
	history = append(history, promptToks...)
	history = append(history, genToks...)

	draftStart := time.Now()
	draftTokens := ns.drafter.Draft(history, remaining)
	ns.specMetrics.DraftTime += time.Since(draftStart)

	if len(draftTokens) == 0 {
		// No n-gram match: fall back to standard M=1 decode (zero wasted verify cost)
		return ns.runDecodeStep(ctx, batch)
	}

	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = inputToken
	copy(verifyTokens[1:], draftTokens)

	startTime := time.Now()
	targetTokens, err := ns.runtime.VerifySpeculativeGreedy(verifyTokens, pos)
	if err != nil {
		return ns.runDecodeStep(ctx, batch)
	}
	verifyDur := time.Since(startTime)

	ns.specMetrics.VerificationSteps++
	ns.specMetrics.DraftTokensGenerated += len(draftTokens)
	ns.specMetrics.VerifyTime += verifyDur

	numAccepted := 0
	var finalToken int
	matchedAll := true
	for i, dt := range draftTokens {
		if i >= len(targetTokens) {
			matchedAll = false
			break
		}
		if dt == targetTokens[i] {
			numAccepted++
		} else {
			finalToken = targetTokens[i]
			matchedAll = false
			break
		}
	}
	if matchedAll && len(draftTokens) < len(targetTokens) {
		finalToken = targetTokens[len(draftTokens)]
	}
	ns.specMetrics.DraftTokensAccepted += numAccepted

	// Commit KV cache + DeltaNet recurrent checkpoints cleanly in O(1) GPU copy
	newLen := pos + 1 + numAccepted
	ns.runtime.CommitSpeculative(numAccepted, len(verifyTokens), newLen)

	acceptedTokens := make([]int, 0, numAccepted+1)
	acceptedTokens = append(acceptedTokens, draftTokens[:numAccepted]...)
	acceptedTokens = append(acceptedTokens, finalToken)

	eosToken := 2
	if ns.tokenizer != nil {
		eosToken = ns.tokenizer.EOS()
	}

	emitted := 0
	for _, tokenID := range acceptedTokens {
		seq.AdvancePosition()
		if seq.State() == StatePending {
			seq.SetState(StateDecoding)
		}
		seq.AddGeneratedToken(tokenID)
		emitted++

		if tokenID == eosToken {
			ns.recordFirstToken(seq)
			seq.SetState(StateFinished)
			seq.Close()
			break
		}

		if ns.config.MaxTokens > 0 && len(seq.GeneratedTokens()) >= ns.config.MaxTokens {
			ns.recordFirstToken(seq)
			seq.SetState(StateFinished)
			seq.Close()
			break
		}

		var text string
		if ns.tokenizer != nil {
			text, _ = ns.tokenizer.Decode([]int{tokenID})
		} else {
			text = fmt.Sprintf(" %d", tokenID)
		}
		ns.recordFirstToken(seq)
		seq.PushToken(tokenID, text)
	}

	ns.mu.Lock()
	ns.metrics.TotalTokens += emitted
	ns.metrics.DecodeTokens += emitted
	ns.metrics.DecodeTime += verifyDur
	ns.mu.Unlock()

	return nil
}

// SpecMetrics returns the current n-gram speculative decoding metrics.
func (ns *NGramSpeculativeScheduler) SpecMetrics() SpeculativeMetrics {
	return ns.specMetrics
}
