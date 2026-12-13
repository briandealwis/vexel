package scheduler

import (
	"fmt"
	"sync"
	"time"

	"vexel/inference/pkg/sampler"
	"vexel/inference/pkg/tokenizer"
	"vexel/inference/runtime"
)

// DraftModelSpeculator implements Speculator using a separate, smaller draft model
// with adaptive draft length and lossless greedy/stochastic verification.
type DraftModelSpeculator struct {
	mu           sync.Mutex
	draftRuntime *runtime.ModelRuntime
	decoder      *SpeculativeDecoder
	specConfig   SpeculativeConfig
	adaptive     *AdaptiveDraftLength
}

var _ Speculator = (*DraftModelSpeculator)(nil)

// NewDraftModelSpeculator creates a Speculator using draft to speculate for target.
func NewDraftModelSpeculator(
	target *runtime.ModelRuntime,
	draft *runtime.ModelRuntime,
	samp *sampler.Sampler,
	specConfig SpeculativeConfig,
) (*DraftModelSpeculator, error) {
	if target == nil {
		return nil, fmt.Errorf("draft_speculative: target runtime is nil")
	}
	if draft == nil {
		return nil, fmt.Errorf("draft_speculative: draft runtime is nil")
	}
	if samp == nil {
		samp = sampler.New(sampler.DefaultConfig(), time.Now().UnixNano())
	}
	adaptiveCfg := AdaptiveConfig{
		InitialDraftTokens: specConfig.NumDraftTokens,
		MinDraftTokens:     1,
		MaxDraftTokens:     7, // keeps M = 1+K <= 8 inside hardware 8x8 MMA tile
		WindowSize:         10,
		IncreaseThreshold:  0.80,
		DecreaseThreshold:  0.40,
	}
	return &DraftModelSpeculator{
		draftRuntime: draft,
		specConfig:   specConfig,
		decoder:      NewSpeculativeDecoder(target, draft, samp, specConfig),
		adaptive:     NewAdaptiveDraftLength(adaptiveCfg),
	}, nil
}

func (ds *DraftModelSpeculator) Name() string { return "draft_model" }

func (ds *DraftModelSpeculator) CanHandle(*Scheduler) bool { return true }

func (ds *DraftModelSpeculator) Prefill(s *Scheduler, seq *Sequence) (bool, error) {
	if err := s.runGPUPrefill(seq); err != nil {
		return true, err
	}
	promptTokens := seq.PromptTokens()
	if len(promptTokens) == 0 {
		return true, nil
	}
	ds.decoder.ResetDraftPending()
	if cache := ds.draftRuntime.GPUKVCache(); cache != nil {
		cache.Reset()
	}
	if _, err := ds.draftRuntime.DecodeWithGPUKV(promptTokens, 0); err != nil {
		return true, err
	}
	return true, nil
}

func (ds *DraftModelSpeculator) Step(s *Scheduler, seq *Sequence) (bool, error) {
	inputToken, pos, hasMore := seq.NextInputToken()
	if !hasMore {
		inputToken = 1
		pos = 0
	}

	startTime := time.Now()

	// 1. Adapt draft token count based on recent acceptance rate
	ds.decoder.config.NumDraftTokens = ds.adaptive.NumDraftTokens()

	// 2. Generate draft tokens from draft model
	draftTokens, draftProbs, err := ds.decoder.GenerateDraftTokensFrom(inputToken, pos)
	if err != nil || len(draftTokens) == 0 {
		return false, nil
	}

	// 3. Verify draft tokens with target model
	numAccepted, finalToken, _, err := ds.decoder.VerifyDraftTokens(pos, inputToken, draftTokens, draftProbs)
	if err != nil {
		return false, nil
	}

	// 4. Record acceptance for adaptive draft length tuning
	ds.adaptive.RecordStep(numAccepted, len(draftTokens))

	// 5. Commit target KV cache + recurrent checkpoints to keep only accepted tokens
	newLen := pos + 1 + numAccepted
	s.runtime.CommitSpeculative(numAccepted, 1+len(draftTokens), newLen)

	// 6. Commit draft model KV cache + any hybrid recurrent checkpoints to match target
	ds.decoder.CommitDraftState(pos, numAccepted, draftTokens)

	decodeTime := time.Since(startTime)

	// 7. Emit accepted draft tokens + final token via Scheduler's unified helper
	acceptedTokens := make([]int, 0, numAccepted+1)
	acceptedTokens = append(acceptedTokens, draftTokens[:numAccepted]...)
	acceptedTokens = append(acceptedTokens, finalToken)

	s.emitSpeculativeTokens(seq, acceptedTokens, decodeTime)
	return true, nil
}

func (ds *DraftModelSpeculator) Metrics() SpeculativeMetrics {
	ds.mu.Lock()
	defer ds.mu.Unlock()
	if ds.decoder == nil {
		return SpeculativeMetrics{}
	}
	return ds.decoder.Metrics()
}

// SpeculativeScheduler is a convenience wrapper around Scheduler configured with
// a DraftModelSpeculator. It inherits Scheduler.Run() directly.
type SpeculativeScheduler struct {
	*Scheduler

	spec *DraftModelSpeculator
}

// NewSpeculativeScheduler creates a speculative scheduler using a separate draft model.
// The draft model should be smaller/faster than the target model.
func NewSpeculativeScheduler(
	target *runtime.ModelRuntime,
	draft *runtime.ModelRuntime,
	tok *tokenizer.Tokenizer,
	config Config,
	specConfig SpeculativeConfig,
) (*SpeculativeScheduler, error) {
	base, err := NewScheduler(target, tok, config)
	if err != nil {
		return nil, err
	}
	spec, err := NewDraftModelSpeculator(target, draft, base.sampler, specConfig)
	if err != nil {
		return nil, err
	}
	base.SetSpeculator(spec)
	return &SpeculativeScheduler{
		Scheduler: base,
		spec:      spec,
	}, nil
}

// SpecMetrics returns the current speculative decoding metrics (safe on zero-value).
func (ss *SpeculativeScheduler) SpecMetrics() SpeculativeMetrics {
	if ss == nil || ss.Scheduler == nil {
		return SpeculativeMetrics{}
	}
	return ss.Scheduler.SpecMetrics()
}
