package scheduler

import (
	"sync"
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

// NGramSpeculator implements Speculator using zero-extra-model prompt-lookup
// and rolling n-gram matching. When no n-gram match exists, it returns
// handled=false so Scheduler falls back to standard M=1 decode with zero overhead.
type NGramSpeculator struct {
	mu      sync.Mutex
	drafter *NGramDrafter
	metrics SpeculativeMetrics
}

var _ Speculator = (*NGramSpeculator)(nil)

// NewNGramSpeculator creates a lossless n-gram prompt-lookup Speculator.
func NewNGramSpeculator(maxDraft int) *NGramSpeculator {
	if maxDraft <= 0 {
		maxDraft = 6
	}
	return &NGramSpeculator{
		drafter: NewNGramDrafter(2, 4, maxDraft),
	}
}

func (ns *NGramSpeculator) Name() string { return "ngram_lookup" }

func (ns *NGramSpeculator) CanHandle(s *Scheduler) bool {
	return s.config.SamplerConfig.Temperature == 0
}

func (ns *NGramSpeculator) Prefill(*Scheduler, *Sequence) (bool, error) {
	// Standard GPU prefill handles everything; no auxiliary state needed.
	return false, nil
}

func (ns *NGramSpeculator) Step(s *Scheduler, seq *Sequence) (bool, error) {
	inputToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		return false, nil
	}

	// Respect remaining max-tokens budget
	remaining := ns.drafter.maxDraft
	if s.config.MaxTokens > 0 {
		remBudget := s.config.MaxTokens - len(seq.GeneratedTokens()) - 1
		if remBudget <= 0 {
			return false, nil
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
	draftDur := time.Since(draftStart)

	ns.mu.Lock()
	ns.metrics.DraftTime += draftDur
	ns.mu.Unlock()

	if len(draftTokens) == 0 {
		// No n-gram match: fall back to standard M=1 decode (zero wasted verify cost)
		return false, nil
	}

	verifyTokens := make([]int, 1+len(draftTokens))
	verifyTokens[0] = inputToken
	copy(verifyTokens[1:], draftTokens)

	startTime := time.Now()
	targetTokens, err := s.runtime.VerifySpeculativeGreedy(verifyTokens, pos)
	if err != nil {
		return false, nil
	}
	verifyDur := time.Since(startTime)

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

	ns.mu.Lock()
	ns.metrics.VerificationSteps++
	ns.metrics.DraftTokensGenerated += len(draftTokens)
	ns.metrics.DraftTokensAccepted += numAccepted
	ns.metrics.VerifyTime += verifyDur
	ns.mu.Unlock()

	// Commit KV cache + recurrent checkpoints cleanly in O(1) GPU copy
	newLen := pos + 1 + numAccepted
	s.runtime.CommitSpeculative(numAccepted, len(verifyTokens), newLen)

	acceptedTokens := make([]int, 0, numAccepted+1)
	acceptedTokens = append(acceptedTokens, draftTokens[:numAccepted]...)
	acceptedTokens = append(acceptedTokens, finalToken)

	s.emitSpeculativeTokens(seq, acceptedTokens, verifyDur)
	return true, nil
}

func (ns *NGramSpeculator) Metrics() SpeculativeMetrics {
	ns.mu.Lock()
	defer ns.mu.Unlock()
	return ns.metrics
}

// NGramSpeculativeScheduler is a convenience wrapper around Scheduler configured with
// an NGramSpeculator. It inherits Scheduler.Run() directly.
type NGramSpeculativeScheduler struct {
	*Scheduler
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
	base.SetSpeculator(NewNGramSpeculator(maxDraft))
	return &NGramSpeculativeScheduler{Scheduler: base}, nil
}
